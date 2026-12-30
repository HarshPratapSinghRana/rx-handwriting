"""Markdown comparison table of several cached runs on their COMMON image subset.

  python scripts/compare_table.py zs_small_hw zs_base_hw sft_dec_only sft_top2_val
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rxocr.data import load_lexicon, norm  # noqa: E402
from rxocr.metrics import summarize  # noqa: E402
from rxocr.model import Reading, decide  # noqa: E402

tags = sys.argv[1:]
lex = {norm(x) for x in load_lexicon(ROOT / "lexicon.txt")}
dec = json.loads((ROOT / "model" / "decision.json").read_text())
runs = {}
for t in tags:
    p = ROOT / "results" / f"{t}.jsonl"
    if p.exists():
        runs[t] = {json.loads(line)["file"]: json.loads(line) for line in open(p, encoding="utf-8")}
common = sorted(set.intersection(*(set(r) for r in runs.values())))
print(f"common subset: {len(common)} images\n")
print("| model | s/img (CPU) | free decoding acc | + lexicon acc (seen / unseen) | + calibrated policy: acc / dangerous / utility lam=5 |")
print("|---|---|---|---|---|")
for t, recs in runs.items():
    rs = [recs[f] for f in common]
    tr = [r["truth"] for r in rs]
    seen = [r["seen"] for r in rs]
    reads = [Reading(raw=r["raw"], beams=r["beams"], cands=r["cands"], post=r["post"], logp=r["logp"]) for r in rs]
    raw = summarize([r["raw"] for r in rs], tr, lex, seen)
    lx = summarize([decide(x, 0.0, lex) for x in reads], tr, lex, seen)
    cal = summarize([decide(x, dec["threshold"], lex, dec["calibration"]) for x in reads], tr, lex, seen)
    sm = ROOT / "results" / f"{t}.summary.json"
    spi = json.loads(sm.read_text())["sec_per_img"] if sm.exists() else float("nan")
    print(f"| {t} | {spi:.1f} | {raw['acc']:.1%} | {lx['acc']:.1%} ({lx.get('acc_seen', 0):.0%} / {lx.get('acc_unseen', 0):.0%}) "
          f"| {cal['acc']:.1%} / {cal['dangerous_rate']:.1%} / {cal['utility_lam5']:.3f} |")
