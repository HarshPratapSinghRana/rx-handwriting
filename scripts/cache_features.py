"""Cache DeiT encoder activations at layer --split_layer (input of that layer)
for train (several augmented views) and val (clean). Lets us fine-tune only the
top encoder layers + decoder on CPU ~5x faster than full fine-tuning.

  python scripts/cache_features.py --views 3
"""
import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import ImageFilter  # noqa: E402
from torchvision import transforms as T  # noqa: E402
from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # noqa: E402

from rxocr.data import load_image, load_labels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="microsoft/trocr-small-handwritten")
ap.add_argument("--images", default="data_raw/ds/Dataset/Train_Set")
ap.add_argument("--split_layer", type=int, default=10)
ap.add_argument("--views", type=int, default=3, help="view 0 clean, others augmented")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default="cache")
a = ap.parse_args()
torch.set_num_threads(8)

proc = TrOCRProcessor.from_pretrained(a.base)
enc = VisionEncoderDecoderModel.from_pretrained(a.base).encoder.eval()

aug = T.Compose([
    T.RandomApply([T.RandomAffine(degrees=3, shear=(-8, 8, -2, 2), scale=(0.9, 1.05), fill=255)], p=0.8),
    T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.4)], p=0.5),
])


def stroke(img):
    r = random.random()
    if r < 0.2:
        return img.filter(ImageFilter.MinFilter(3))
    if r < 0.3:
        return img.filter(ImageFilter.GaussianBlur(0.8))
    return img


out = ROOT / a.out
out.mkdir(exist_ok=True)


@torch.no_grad()
def run(rows, view, path):
    random.seed(1000 + view); torch.manual_seed(1000 + view)
    n = len(rows)
    mm = None
    t0 = time.time()
    for i in range(0, n, a.bs):
        imgs = [load_image(Path(a.images) / fn) for fn, _ in rows[i:i + a.bs]]
        if view > 0:
            imgs = [stroke(aug(im)) for im in imgs]
        pv = proc(images=imgs, return_tensors="pt").pixel_values
        o = enc(pixel_values=pv, output_hidden_states=True)
        h = o.hidden_states[a.split_layer]
        if i == 0:
            # sanity: top layers + layernorm applied to cached state == encoder output
            y = h
            for L in enc.encoder.layer[a.split_layer:]:
                y = L(y)[0]
            y = enc.layernorm(y)
            assert torch.allclose(y, o.last_hidden_state, atol=1e-4), "split mismatch"
            mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, *h.shape[1:]))
        mm[i:i + len(imgs)] = h.numpy().astype(np.float16)
        print(f"\r{path.name} {i+len(imgs)}/{n} {time.time()-t0:.0f}s", end="", flush=True)
    mm.flush()
    print()


val = load_labels(ROOT / "splits/val.csv")
run(val, 0, out / "val_v0.npy")
train = load_labels(ROOT / "splits/train.csv")
for v in range(a.views):
    run(train, v, out / f"train_v{v}.npy")
