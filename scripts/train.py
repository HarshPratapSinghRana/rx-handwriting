"""Supervised fine-tuning of TrOCR on the train split (cross-entropy, teacher forcing).

  python scripts/train.py --base microsoft/trocr-small-handwritten --out runs/sft_small --epochs 4
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from torchvision import transforms as T  # noqa: E402
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup  # noqa: E402

from rxocr.data import load_image, load_labels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="microsoft/trocr-small-handwritten")
ap.add_argument("--out", default="runs/sft_small")
ap.add_argument("--images", default="data_raw/ds/Dataset/Train_Set")
ap.add_argument("--epochs", type=float, default=4)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_steps", type=int, default=0, help="debug/timing")
ap.add_argument("--val_n", type=int, default=160)
a = ap.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(a.threads)

proc = TrOCRProcessor.from_pretrained(a.base)
tok = proc.tokenizer
model = VisionEncoderDecoderModel.from_pretrained(a.base)
model.config.decoder_start_token_id = tok.cls_token_id if model.config.decoder_start_token_id is None else model.config.decoder_start_token_id
model.config.pad_token_id = tok.pad_token_id
model.config.eos_token_id = tok.sep_token_id

train = load_labels(ROOT / "splits/train.csv")
val = load_labels(ROOT / "splits/val.csv")
val = val[:: max(1, len(val) // a.val_n)][: a.val_n]

# light, label-preserving augmentation: handwriting varies in slant, scale,
# stroke width and scan contrast; no flips (would change letters).
aug = T.Compose([
    T.RandomApply([T.RandomAffine(degrees=3, shear=(-8, 8, -2, 2), scale=(0.9, 1.05), fill=255)], p=0.7),
    T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.4)], p=0.5),
])


def stroke(img):
    r = random.random()
    if r < 0.15:
        return img.filter(ImageFilter.MinFilter(3))   # thicker ink
    if r < 0.25:
        return img.filter(ImageFilter.GaussianBlur(0.8))
    return img


cache = {}


def get(fn):
    if fn not in cache:
        cache[fn] = load_image(Path(a.images) / fn)
    return cache[fn]


def batch(rows, train_mode):
    imgs = [get(fn) for fn, _ in rows]
    if train_mode:
        imgs = [stroke(aug(im)) for im in imgs]
    pv = proc(images=imgs, return_tensors="pt").pixel_values
    lab = tok([t for _, t in rows], padding=True, max_length=32, truncation=True, return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    return pv, lab


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), 16):
        pv, lab = batch(val[i:i + 16], False)
        out = model(pixel_values=pv, labels=lab)
        k = (lab != -100).sum().item()
        tot += out.loss.item() * k; n += k
    model.train()
    return tot / n


steps_per_epoch = math.ceil(len(train) / a.bs)
total = a.max_steps or int(steps_per_epoch * a.epochs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
out_dir = ROOT / a.out
out_dir.mkdir(parents=True, exist_ok=True)
log = open(out_dir / "log.jsonl", "a")

model.train()
step, best, t0 = 0, float("inf"), time.time()
eval_every = steps_per_epoch // 2
print(f"train {len(train)} val(sub) {len(val)} steps {total}", flush=True)
while step < total:
    order = list(range(len(train))); random.shuffle(order)
    for i in range(0, len(order), a.bs):
        rows = [train[j] for j in order[i:i + a.bs]]
        pv, lab = batch(rows, True)
        loss = model(pixel_values=pv, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 10 == 0:
            print(f"step {step}/{total} loss {loss.item():.3f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % eval_every == 0 or step == total:
            vl = val_loss()
            rec = {"step": step, "epoch": step / steps_per_epoch, "train_loss": loss.item(), "val_loss": vl, "elapsed": time.time() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print("EVAL", rec, flush=True)
            if vl < best:
                best = vl
                model.save_pretrained(out_dir / "best", safe_serialization=True)
                proc.save_pretrained(out_dir / "best")
                print("saved best", flush=True)
        if step >= total:
            break
print("done, best val loss", best)
