"""TrOCR wrapper: free decoding + lexicon-constrained rescoring with a confidence.

Pipeline per image
  1. encoder once
  2. beam search (B beams) -> free-form readings
  3. retrieve K nearest lexicon names (char-level fuzzy match to every beam)
  4. teacher-forced log p(name | image) for each retrieved name (+ a capitalised
     variant, since case is rarely recoverable from handwriting / lexicon)
  5. posterior over the K names = softmax(log p); confidence = top-1 posterior

The posterior is what makes the safety policy possible: we only emit a real
medicine name when the model is confident it is *that* name and not a near
neighbour; otherwise we emit a flagged non-lexicon string (see decide()).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import torch
from rapidfuzz import fuzz, process
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput

from .data import norm

ABSTAIN_SUFFIX = "?"


@dataclass
class Reading:
    raw: str                      # best free-form beam
    beams: list[str]
    cands: list[str]              # lexicon names, sorted by posterior
    post: list[float]             # posterior over cands
    logp: list[float]             # total log-prob of cands
    raw_logp: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def top(self) -> str:
        return self.cands[0] if self.cands else self.raw

    @property
    def conf(self) -> float:
        """Raw (T=1) top-1 posterior. Overconfident; see calibrated_conf."""
        return self.post[0] if self.post else 0.0


def calibrated_conf(r: Reading, temperature: float = 4.0, disagree_factor: float = 0.5) -> float:
    """Confidence used by the safety policy.

    The T=1 posterior over summed sequence log-probs is extremely peaked (on val,
    commits at posterior >= 0.95 are only 87% correct). Two cheap fixes, chosen by
    2-fold CV on validation (REPORT.md):
      * temperature-scale the candidate log-probs (T=4);
      * halve the confidence if the free beam does not itself spell the chosen
        name (val accuracy 85% when they agree vs 48% when they disagree).
    """
    if not r.cands or not r.logp:
        return 0.0
    m = max(r.logp)
    w = [math.exp((x - m) / temperature) for x in r.logp]
    p = w[0] / sum(w)
    if norm(r.raw) != norm(r.cands[0]):
        p *= disagree_factor
    return p


class LexiconOCR:
    def __init__(self, model_dir: str, lexicon: list[str], device: str = "cpu",
                 num_beams: int = 5, k: int = 15, max_len: int = 32):
        self.processor = TrOCRProcessor.from_pretrained(model_dir)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_dir).to(device).eval()
        self.tok = self.processor.tokenizer
        self.device = device
        self.num_beams, self.k, self.max_len = num_beams, k, max_len
        self.set_lexicon(lexicon)
        cfg = self.model.config
        if cfg.decoder_start_token_id is None:
            cfg.decoder_start_token_id = self.tok.cls_token_id
        if cfg.pad_token_id is None:
            cfg.pad_token_id = self.tok.pad_token_id
        self.model.generation_config.decoder_start_token_id = cfg.decoder_start_token_id
        self.model.generation_config.pad_token_id = cfg.pad_token_id
        self.model.generation_config.eos_token_id = self.tok.sep_token_id

    def set_lexicon(self, lexicon: list[str]):
        self.lexicon = lexicon
        self.lex_norm = [norm(x) for x in lexicon]
        self.lex_set = set(self.lex_norm)
        self.lex_strip = [_strip(x) for x in self.lex_norm]

    # ------------------------------------------------------------ pieces
    @torch.no_grad()
    def encode(self, images):
        pv = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        return pv, self.model.encoder(pixel_values=pv)

    @torch.no_grad()
    def beams(self, pv, enc, n: int):
        # NB: generate() expands encoder_outputs for beams IN PLACE, so always pass a fresh wrapper
        out = self.model.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=enc.last_hidden_state), num_beams=n, num_return_sequences=n,
            max_new_tokens=self.max_len, output_scores=True, return_dict_in_generate=True,
            early_stopping=True,
        )
        texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
        texts = [t.strip() for t in texts]
        return [texts[i * n:(i + 1) * n] for i in range(len(texts) // n)]

    def retrieve(self, beams: list[str]) -> list[int]:
        """Union of nearest lexicon names to every beam under two char scorers
        (plain edit ratio, and token-sorted ratio for multi-word names);
        punctuation is stripped for matching only."""
        best: dict[int, float] = {}
        for rank, b in enumerate(beams):
            q = _strip(norm(b))
            if not q:
                continue
            for scorer in (fuzz.ratio, fuzz.token_sort_ratio):
                for _, score, idx in process.extract(q, self.lex_strip, scorer=scorer, limit=self.k):
                    s = score - 2 * rank            # small preference for higher beams
                    if s > best.get(idx, -1):
                        best[idx] = s
        return [i for i, _ in sorted(best.items(), key=lambda x: -x[1])[: self.k]]

    @torch.no_grad()
    def score_texts(self, enc_hidden_1, texts: list[str]) -> list[float]:
        """Total log p(text | image) incl. EOS, for one image (enc_hidden_1: [1,T,D])."""
        if not texts:
            return []
        lab = self.tok(texts, padding=True, return_tensors="pt").input_ids.to(self.device)
        lab = lab.masked_fill(lab == self.tok.pad_token_id, -100)
        h = enc_hidden_1.expand(len(texts), -1, -1)
        start = self.model.config.decoder_start_token_id
        dec_in = torch.full_like(lab, self.tok.pad_token_id)
        dec_in[:, 0] = start
        dec_in[:, 1:] = lab[:, :-1].clamp(min=0)
        dec_in[:, 1:][lab[:, :-1] == -100] = self.tok.pad_token_id
        logits = self.model.decoder(input_ids=dec_in, encoder_hidden_states=h).logits
        lp = logits.log_softmax(-1)
        mask = lab != -100
        tok_lp = lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
        return tok_lp.sum(-1).tolist()

    # ------------------------------------------------------------ main entry
    @torch.no_grad()
    def read(self, images) -> list[Reading]:
        pv, enc = self.encode(images)
        H = enc.last_hidden_state
        all_beams = self.beams(pv, enc, self.num_beams)
        assert H.shape[0] == len(images)
        results = []
        for i, bms in enumerate(all_beams):
            idxs = self.retrieve(bms)
            names = [self.lexicon[j] for j in idxs]
            variants, owner = [], []
            for ni, n in enumerate(names):
                vs = {n, n[:1].upper() + n[1:], n.lower()}
                for v in vs:
                    variants.append(v)
                    owner.append(ni)
            sc = self.score_texts(H[i:i + 1], variants + [bms[0]])
            raw_lp = sc[-1]
            per = [-math.inf] * len(names)
            for o, s in zip(owner, sc[:-1]):
                per[o] = _logaddexp(per[o], s)        # sum over casings
            if names:
                m = max(per)
                z = sum(math.exp(p - m) for p in per)
                post = [math.exp(p - m) / z for p in per]
                order = sorted(range(len(names)), key=lambda j: -post[j])
                names = [names[j] for j in order]
                post = [post[j] for j in order]
                per = [per[j] for j in order]
            else:
                post = []
            results.append(Reading(raw=bms[0], beams=bms, cands=names, post=post, logp=per, raw_logp=raw_lp))
        return results


def _strip(s: str) -> str:
    return re.sub(r"[^\w\s]", "", s).strip()


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def decide(r: Reading, threshold: float, lex_set: set[str], calib: dict | None = None) -> str:
    """Safety policy.
    conf >= threshold  -> emit the lexicon name (a real medicine)
    otherwise          -> emit best guess + '?', which is guaranteed NOT to be a
                          lexicon entry: a pharmacist sees a flagged, non-existent
                          name and must check, instead of a confident wrong drug.
    """
    conf = calibrated_conf(r, **calib) if calib is not None else r.conf
    if r.cands and conf >= threshold:
        return r.top
    guess = r.top
    out = guess + ABSTAIN_SUFFIX
    while norm(out) in lex_set:          # paranoia: never collide with a real name
        out += ABSTAIN_SUFFIX
    return out
