"""Is there anything for RL to learn? Measured before spending GPU hours.

Part A (free, from cached val readings of the deployed pipeline)
  * acc@1 vs oracle@K: is the right name already among the model's top-K lexicon
    candidates?  Big gap  => re-ranking/sharpening headroom RL can exploit.
  * retrieval recall: right name anywhere in candidates (ceiling for reranking).
  * calibration (ECE, AUROC of confidence for correct-vs-wrong): the safety policy
    lives or dies on this; RL with an abstain-aware reward targets it directly.

Part B (sampling, n images x G samples at temperature T from the policy itself)
  * frac of groups with non-zero reward variance -> fraction of prompts that give
    GRPO a non-zero gradient. ~0 => RL learns nothing (all right or all wrong).
  * pass@1 (greedy) vs pass@G (any sample right): exploration headroom.
  * mean robust reward greedy vs sampled; best-of-G with the reward as oracle.

  python rl/signal_analysis.py --model model --readings results/sft_top2_val.jsonl
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers.modeling_outputs import BaseModelOutput  # noqa: E402

from rl.reward import RewardConfig, Rewarder, norm  # noqa: E402
from rxocr.data import load_image, load_labels, load_lexicon  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="model")
ap.add_argument("--readings", required=True)
ap.add_argument("--lexicon", default="lexicon.txt")
ap.add_argument("--images", default="data_raw/ds/Dataset/Train_Set")
ap.add_argument("--n", type=int, default=160)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--out", default="results/rl_signal.json")
a = ap.parse_args()
torch.manual_seed(0)

lex = load_lexicon(ROOT / a.lexicon)
R = Rewarder(lex, RewardConfig())
recs = [json.loads(line) for line in open(ROOT / a.readings, encoding="utf-8")]
res = {}

# ------------------------------------------------------------------ Part A
for K in (1, 3, 5, 10, 15):
    res[f"oracle@{K}"] = float(np.mean([norm(r["truth"]) in {norm(c) for c in r["cands"][:K]} for r in recs]))
res["retrieval_recall"] = float(np.mean([norm(r["truth"]) in {norm(c) for c in r["cands"]} for r in recs]))
conf = np.array([r["post"][0] if r["post"] else 0 for r in recs])
corr = np.array([bool(r["cands"]) and norm(r["cands"][0]) == norm(r["truth"]) for r in recs], float)
bins = np.linspace(0, 1, 11)
ece = 0.0
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
    if m.any():
        ece += m.mean() * abs(conf[m].mean() - corr[m].mean())
res["ECE"] = float(ece)
pos, neg = conf[corr == 1], conf[corr == 0]
res["AUROC_conf"] = float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()) if len(pos) and len(neg) else None
for tag, sel in (("seen", [r["seen"] for r in recs]), ("unseen", [not r["seen"] for r in recs])):
    sel = np.array(sel)
    res[f"acc@1_{tag}"] = float(corr[sel].mean())
    res[f"oracle@15_{tag}"] = float(np.mean([norm(r["truth"]) in {norm(c) for c in r["cands"]} for r, s in zip(recs, sel) if s]))
print(json.dumps(res, indent=1))

# ------------------------------------------------------------------ Part B
from rxocr.model import LexiconOCR  # noqa: E402

ocr = LexiconOCR(str(ROOT / a.model) if (ROOT / a.model).exists() else a.model, lex)
rows = load_labels(ROOT / "splits/val.csv")
rows = rows[:: max(1, len(rows) // a.n)][: a.n]
stats = {"greedy_r": [], "sample_r": [], "greedy_ok": [], "any_ok": [], "var_pos": [], "best_r": [], "frac_ok": [],
         "snap_any_ok": []}
t0 = time.time()
for i in range(0, len(rows), 8):
    chunk = rows[i:i + 8]
    imgs = [load_image(Path(a.images) / fn) for fn, _ in chunk]
    with torch.no_grad():
        pv, enc = ocr.encode(imgs)
        H = enc.last_hidden_state
        g = ocr.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=H), num_beams=1, do_sample=False, max_new_tokens=32)
        s = ocr.model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=H), do_sample=True, top_k=0, temperature=a.temp,
                               num_return_sequences=a.G, max_new_tokens=32)
    gt = [x.strip() for x in ocr.tok.batch_decode(g, skip_special_tokens=True)]
    st = [x.strip() for x in ocr.tok.batch_decode(s, skip_special_tokens=True)]
    for j, (fn, truth) in enumerate(chunk):
        samples = st[j * a.G:(j + 1) * a.G]
        rs = [R.robust(x, truth) for x in samples]
        rg = R.robust(gt[j], truth)
        stats["greedy_r"].append(rg); stats["sample_r"].append(float(np.mean(rs)))
        stats["greedy_ok"].append(norm(gt[j]) == norm(truth))
        oks = [norm(x) == norm(truth) for x in samples]
        stats["any_ok"].append(any(oks)); stats["frac_ok"].append(float(np.mean(oks)))
        stats["var_pos"].append(float(np.std(rs)) > 1e-6)
        stats["best_r"].append(max(rs))
        stats["snap_any_ok"].append(any((R.implied_name(x) or "").split("\x00")[0] == norm(truth) for x in samples))
    print(f"\r{min(i+8, len(rows))}/{len(rows)} {time.time()-t0:.0f}s", end="", flush=True)
print()
B = {
    "n_images": len(rows), "G": a.G, "temperature": a.temp,
    "pass@1_greedy_raw": float(np.mean(stats["greedy_ok"])),
    f"pass@{a.G}_sampled_raw": float(np.mean(stats["any_ok"])),
    f"pass@{a.G}_sampled_after_snap": float(np.mean(stats["snap_any_ok"])),
    "mean_sample_correct_rate": float(np.mean(stats["frac_ok"])),
    "frac_groups_with_reward_variance": float(np.mean(stats["var_pos"])),
    "frac_groups_all_correct": float(np.mean([f == 1.0 for f in stats["frac_ok"]])),
    "frac_groups_none_correct": float(np.mean([f == 0.0 for f in stats["frac_ok"]])),
    "mean_robust_reward_greedy": float(np.mean(stats["greedy_r"])),
    "mean_robust_reward_sampled": float(np.mean(stats["sample_r"])),
    f"mean_best_of_{a.G}_reward": float(np.mean(stats["best_r"])),
}
res["sampling"] = B
print(json.dumps(B, indent=1))
Path(ROOT / a.out).write_text(json.dumps(res, indent=1))
