"""Pick the confidence threshold on validation readings and write model/decision.json.

Objective: utility = (#correct - lam * #dangerous) / N   (flagged outputs score 0).
lam = cost of one wrong-real-medicine relative to one correct read (default 5).
Prints the full curve so the trade-off is visible, not just the argmax.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from rxocr.data import load_lexicon, norm  # noqa: E402
from rxocr.metrics import summarize  # noqa: E402
from rxocr.model import Reading, decide  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--readings", required=True)
ap.add_argument("--lexicon", default="lexicon.txt")
ap.add_argument("--lam", type=float, default=5.0)
ap.add_argument("--temperature", type=float, default=None, help="use calibrated_conf with this T")
ap.add_argument("--disagree_factor", type=float, default=0.5)
ap.add_argument("--write", default="", help="model dir to write decision.json into")
a = ap.parse_args()

lex_set = {norm(x) for x in load_lexicon(ROOT / a.lexicon)}
recs = [json.loads(line) for line in open(ROOT / a.readings, encoding="utf-8")]
reads = [Reading(raw=r["raw"], beams=r["beams"], cands=r["cands"], post=r["post"], logp=r["logp"]) for r in recs]
truths = [r["truth"] for r in recs]
seen = [r["seen"] for r in recs]
key = f"utility_lam{a.lam:g}"
calib = None if a.temperature is None else {"temperature": a.temperature, "disagree_factor": a.disagree_factor}
curve = []
for th in sorted(set(np.round(np.arange(0, 1.0001, 0.02), 3)) | {0.97, 0.99, 0.995, 0.998, 0.999}):
    s = summarize([decide(x, th, lex_set, calib) for x in reads], truths, lex_set, seen, lam=a.lam)
    s["threshold"] = float(th)
    curve.append(s)
print(f"{'thr':>5s} {'acc':>6s} {'danger':>7s} {'flag':>6s} {'prec@commit':>11s} {key:>14s}")
for s in curve:
    print(f"{s['threshold']:6.3f} {s['acc']:6.3f} {s['dangerous_rate']:7.3f} {s['flagged_rate']:6.3f} {s['precision_when_committed']:11.3f} {s[key]:14.3f}")
best = max(curve, key=lambda s: (round(s[key], 6), -s["threshold"]))
print(f"\nbest threshold {best['threshold']} ({key}={best[key]:.3f}); theory lam/(1+lam)={a.lam/(1+a.lam):.3f}")
Path(ROOT / "results" / "threshold_curve.json").write_text(json.dumps(curve, indent=1))
if a.write:
    Path(a.write, "decision.json").write_text(json.dumps(
        {"threshold": best["threshold"], "calibration": calib, "lam": a.lam, "selected_on": a.readings, "val_metrics": best}, indent=1))
    print("wrote", Path(a.write, "decision.json"))
