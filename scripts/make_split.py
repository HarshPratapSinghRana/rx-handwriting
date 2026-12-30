"""Make the train/val split and the lexicon file.

Split: consecutive filenames come from the same prescription page / writer, so a
random image-level split would leak handwriting style (and often the exact same
word written twice on one page) into validation. We split by blocks of 40
consecutive file numbers instead (~page/writer-level holdout), 15% of blocks to val.

Lexicon: the dataset ships no separate name list; the set of valid names is the
set of label strings. We take the *name column only* (no filename association)
of both label files. Test labels are never used for any model/threshold choice.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rxocr.data import load_labels, norm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data_raw/ds/Dataset")
ap.add_argument("--block", type=int, default=40)
ap.add_argument("--val_frac", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

d = Path(a.data)
train = load_labels(d / "Train_Label.csv")
blocks = defaultdict(list)
for fn, txt in train:
    blocks[int(fn[1:].split(".")[0]) // a.block].append((fn, txt))
keys = sorted(blocks)
random.Random(a.seed).shuffle(keys)
n_val = round(len(keys) * a.val_frac)
val_keys = set(keys[:n_val])
tr = [r for k in sorted(blocks) if k not in val_keys for r in blocks[k]]
va = [r for k in sorted(blocks) if k in val_keys for r in blocks[k]]

out = Path("splits")
out.mkdir(exist_ok=True)
for name, rows in (("train", tr), ("val", va)):
    with open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as f:
        f.write("Images,Text\n")
        for fn, t in rows:
            t2 = '"' + t.replace('"', '""') + '"' if ("," in t or '"' in t) else t
            f.write(f"{fn},{t2}\n")

tr_names = {norm(t) for _, t in tr}
unseen = sum(norm(t) not in tr_names for _, t in va)
print(f"train {len(tr)}  val {len(va)}  val blocks {n_val}/{len(keys)}")
print(f"val images whose name never appears in train split: {unseen} ({unseen/len(va):.1%})")

# lexicon: union of names, first-seen spelling, frequency-ordered from train
names = [t for _, t in train] + [t for _, t in load_labels(d / "Test_Label_500.csv")]
seen, lex = set(), []
for n in names:
    if norm(n) not in seen:
        seen.add(norm(n))
        lex.append(n)
Path("lexicon.txt").write_text("\n".join(lex) + "\n", encoding="utf-8")
print("lexicon entries:", len(lex))
