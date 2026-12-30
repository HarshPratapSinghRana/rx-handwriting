"""Read handwritten medicine names.

    python predict.py --images <DIR> --lexicon <FILE> --out preds.csv

Writes CSV columns: filename,prediction

Model: TrOCR-small (microsoft/trocr-small-handwritten) fine-tuned on this data,
weights in ./model. Decoding: beam search -> nearest lexicon names -> rescored
by the model's own log p(name | image) -> posterior confidence.

Safety policy (see README): a real medicine name is emitted only when the
posterior of the top name >= --threshold. Otherwise the output is the best guess
followed by "?", which is never a lexicon entry, so a doubtful reading is
flagged for the pharmacist instead of turning into a different real drug.
Use --threshold 0 to always commit to a lexicon name (max exact-match accuracy).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    # Windows without the VC++ redistributable: requirements.txt installs `msvc-runtime`,
    # which drops msvcp140/vcomp140 into the venv root, not on torch's DLL search path.
    import os
    for _d in (sys.prefix, os.path.join(sys.prefix, "Scripts")):
        if os.path.isdir(_d):
            os.add_dll_directory(_d)

import torch  # noqa: E402

from rxocr.data import load_image, load_lexicon  # noqa: E402
from rxocr.model import LexiconOCR, decide  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="directory of image crops")
    ap.add_argument("--lexicon", required=True, help="valid medicine names, one per line (or CSV)")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--model", default=str(ROOT / "model"))
    ap.add_argument("--threshold", type=float, default=None,
                    help="min posterior to emit a lexicon name (default: value in model/decision.json)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--beams", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    ap.add_argument("--debug-json", default=None, help="optional: also dump beams/candidates/posteriors here")
    a = ap.parse_args()

    torch.manual_seed(0)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dj = Path(a.model) / "decision.json"
    decision = json.loads(dj.read_text()) if dj.exists() else {}
    thr = a.threshold if a.threshold is not None else decision.get("threshold", 0.0)
    calib = decision.get("calibration")      # {"temperature": T, "disagree_factor": f} or None

    weights = Path(a.model) / "model.safetensors"
    if weights.exists() and weights.stat().st_size < 1024:
        sys.exit(f"{weights} is a Git LFS pointer, not the weights. Run: git lfs install && git lfs pull")

    lex = load_lexicon(a.lexicon)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f"no images found in {a.images}")
    print(f"{len(files)} images, {len(lex)} lexicon names, threshold={thr}, calibration={calib}, device={device}", file=sys.stderr)

    ocr = LexiconOCR(a.model, lex, device=device, num_beams=a.beams)
    rows, debug, t0 = [], [], time.time()
    for i in range(0, len(files), a.batch_size):
        batch = files[i:i + a.batch_size]
        imgs, ok = [], []
        for p in batch:
            try:
                imgs.append(load_image(p)); ok.append(p)
            except Exception as e:  # unreadable file: flag, never guess a drug
                print(f"warning: cannot read {p.name}: {e}", file=sys.stderr)
                rows.append((p.name, "?"))
        if imgs:
            for p, r in zip(ok, ocr.read(imgs)):
                rows.append((p.name, decide(r, thr, ocr.lex_set, calib)))
                if a.debug_json:
                    debug.append({"file": p.name, "raw": r.raw, "beams": r.beams, "cands": r.cands, "post": r.post})
        print(f"\r{min(i + a.batch_size, len(files))}/{len(files)}  {time.time() - t0:.0f}s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    order = {p.name: k for k, p in enumerate(files)}
    rows.sort(key=lambda x: order[x[0]])
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "prediction"])
        w.writerows(rows)
    if a.debug_json:
        Path(a.debug_json).write_text(json.dumps(debug, ensure_ascii=False, indent=0), encoding="utf-8")
    flagged = sum(r[1].endswith("?") for r in rows)
    print(f"wrote {a.out}: {len(rows)} rows, {flagged} flagged as uncertain", file=sys.stderr)


if __name__ == "__main__":
    main()
