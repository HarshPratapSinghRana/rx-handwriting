"""Run a model over a labelled split and cache every reading (beams, lexicon
candidates, posteriors) to results/<tag>.jsonl, then print metrics.

  python scripts/eval_model.py --model microsoft/trocr-small-handwritten --tag zs_small --limit 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from rxocr.data import load_image, load_labels, load_lexicon, norm  # noqa: E402
from rxocr.metrics import summarize  # noqa: E402
from rxocr.model import LexiconOCR, decide  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--split", default="splits/val.csv")
ap.add_argument("--images", default="data_raw/ds/Dataset/Train_Set")
ap.add_argument("--lexicon", default="lexicon.txt")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--beams", type=int, default=5)
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)

rows = load_labels(ROOT / a.split)
if a.limit:
    rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]   # evenly spaced, covers all blocks
lex = load_lexicon(ROOT / a.lexicon)
train_names = {norm(t) for _, t in load_labels(ROOT / "splits/train.csv")}
ocr = LexiconOCR(a.model, lex, num_beams=a.beams)

out_path = ROOT / "results" / f"{a.tag}.jsonl"
t0 = time.time()
recs = []
with open(out_path, "w", encoding="utf-8") as f:
    for i in range(0, len(rows), a.bs):
        chunk = rows[i:i + a.bs]
        imgs = [load_image(Path(a.images) / fn) for fn, _ in chunk]
        for (fn, truth), r in zip(chunk, ocr.read(imgs)):
            rec = {"file": fn, "truth": truth, "raw": r.raw, "beams": r.beams, "cands": r.cands,
                   "post": r.post, "logp": r.logp, "raw_logp": r.raw_logp,
                   "seen": norm(truth) in train_names}
            recs.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"\r{len(recs)}/{len(rows)}  {time.time()-t0:.0f}s", end="", flush=True)
print(f"\n{(time.time()-t0)/len(recs):.2f}s/img")

truths = [r["truth"] for r in recs]
seen = [r["seen"] for r in recs]
lex_set = ocr.lex_set
rows_out = {}
rows_out["raw (no lexicon)"] = summarize([r["raw"] for r in recs], truths, lex_set, seen)
from rxocr.model import Reading  # noqa: E402
reads = [Reading(raw=r["raw"], beams=r["beams"], cands=r["cands"], post=r["post"], logp=r["logp"]) for r in recs]
for th in (0.0, 0.5, 0.7, 0.9):
    rows_out[f"lexicon, thr={th}"] = summarize([decide(x, th, lex_set) for x in reads], truths, lex_set, seen)
summary = {"tag": a.tag, "model": a.model, "n": len(recs), "sec_per_img": (time.time() - t0) / len(recs), "rows": rows_out}
(ROOT / "results" / f"{a.tag}.summary.json").write_text(json.dumps(summary, indent=1))
for k, v in rows_out.items():
    print(f"{k:22s} " + "  ".join(f"{m}={v[m]:.3f}" for m in ("acc", "dangerous_rate", "flagged_rate", "cer", "acc_seen", "acc_unseen", "utility_lam5") if m in v))
