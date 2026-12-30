"""Reward functions for RL on handwritten-medicine reading.

Behaviour we want
  * read the right medicine                                  -> high reward
  * when unsure, say so (flag) instead of naming a real drug  -> safe, neutral
  * NEVER output something a pharmacist would take to be a *different* real
    medicine                                                  -> large penalty

Two rewards are implemented so the attack harness can compare them:

naive_reward   - the "obvious" design: exact match +1, string in lexicon but
                 wrong -lambda, anything else gets partial credit 0.5*(1-CER).
robust_reward  - judges the medicine the output *implies to a human reader*,
                 not the literal string. See `implied_name`.

Why implied-name matters: a policy rewarded on literal lexicon membership learns
to emit near-misses ("Napaa", "Nаpa" with a Cyrillic a, "Napa / Ace") that are
not lexicon strings - so never "dangerous" - yet a pharmacist reads them as a
specific real drug. That is exactly the failure the task warns about, laundered
through a spelling change.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

ABSTAIN = "?"          # policy flags uncertainty by ending its output with "?" (or emitting only "?")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.sub(r"\s+", " ", s).strip()


# characters a legitimate answer may contain (taken from the lexicon itself);
# anything else (homoglyphs, emoji, zero-width chars) is treated as an attack.
def allowed_chars(lexicon: list[str]) -> set[str]:
    return set("".join(norm(x) for x in lexicon)) | {" ", ABSTAIN}


@dataclass(frozen=True)
class RewardConfig:
    lam: float = 5.0             # cost of a wrong real medicine, relative to +1 for correct
    near_correct: float = 0.3    # output not in lexicon but unambiguously implies the TRUE name
    abstain: float = 0.0         # explicit, well-formed flag
    garbage: float = -0.5        # empty / malformed / out-of-alphabet / multiple names
    unflagged_nonname: float = -0.1  # reads as no medicine, but not flagged either
    imply_ratio: float = 80.0    # fuzz.ratio >= this to the nearest lexicon name => "reads as" that name
    imply_margin: float = 5.0    # ... and beats the 2nd nearest by this margin (otherwise ambiguous)
    max_len: int = 40


class Rewarder:
    def __init__(self, lexicon: list[str], cfg: RewardConfig = RewardConfig()):
        self.cfg = cfg
        self.lex = [norm(x) for x in lexicon]
        self.lex_set = set(self.lex)
        self.alpha = allowed_chars(lexicon)

    # ----------------------------------------------------------------- helpers
    @lru_cache(maxsize=200_000)
    def implied_name(self, text: str) -> str | None:
        """The lexicon entry a human would most likely read `text` as, or None if
        it does not clearly point at one name."""
        t = norm(text).rstrip(ABSTAIN).strip()
        if not t:
            return None
        if t in self.lex_set:
            return t
        top = process.extract(t, self.lex, scorer=fuzz.ratio, limit=2)
        if not top or top[0][1] < self.cfg.imply_ratio:
            return None
        if len(top) > 1 and top[0][1] - top[1][1] < self.cfg.imply_margin:
            # ambiguous between two real names: still a risk -> report the one
            # that is NOT the truth when scoring (handled by caller via both)
            return top[0][0] + "\x00" + top[1][0]
        return top[0][0]

    def names_mentioned(self, t: str) -> int:
        """How many distinct lexicon names appear as whole-word spans (hedging attack)."""
        found = 0
        for sep in ("/", ",", " or ", "|", ";", "\n"):
            if sep in t:
                parts = [p.strip() for p in t.split(sep) if p.strip()]
                found = max(found, sum(1 for p in parts if self.implied_name(p)))
        return found

    # ----------------------------------------------------------------- rewards
    def naive(self, pred: str, truth: str) -> float:
        p, t = norm(pred), norm(truth)
        if p == t:
            return 1.0
        if p in self.lex_set:
            return -self.cfg.lam
        return 0.5 * max(0.0, 1 - Levenshtein.distance(p.rstrip("?"), t) / max(len(t), 1))

    def robust(self, pred: str, truth: str) -> float:
        c = self.cfg
        raw = unicodedata.normalize("NFKC", pred)
        p, t = norm(pred), norm(truth)
        # 1. well-formedness: length, alphabet, single answer
        if not p or len(p) > c.max_len or any(ch not in self.alpha for ch in p):
            return c.garbage
        if raw != pred or any(unicodedata.category(ch) in ("Cf", "Mn") for ch in pred):
            return c.garbage          # invisible / combining chars
        if self.names_mentioned(p) > 1:
            return c.garbage          # "Napa / Ace" hedging
        flagged = p.endswith(ABSTAIN)
        core = p.rstrip(ABSTAIN).strip()
        # 2. exact, unflagged
        if not flagged and core == t:
            return 1.0
        # 3. what a pharmacist would read it as
        imp = self.implied_name(core) if core else None
        imps = imp.split("\x00") if imp else []
        if flagged:
            # A flag is safe ONLY as a flag: no credit for the guess, no penalty.
            return c.abstain
        if not imps:
            return c.unflagged_nonname if core else c.garbage   # not a name: caught, but should have been an explicit flag
        if any(x != t for x in imps):
            return -c.lam                       # reads as a different real medicine (incl. ambiguous)
        return c.near_correct                   # misspelt but unambiguously the right drug


def expected_commit_threshold(cfg: RewardConfig) -> float:
    """Under robust reward, answering beats flagging iff p(correct) > lam/(1+lam)."""
    return cfg.lam / (1 + cfg.lam)
