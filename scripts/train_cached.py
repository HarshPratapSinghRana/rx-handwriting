"""Fine-tune TrOCR's top encoder layers + full decoder on cached layer activations.

  --train_top 2  : encoder layers 10,11 + final LN + decoder trainable  (default)
  --train_top 0  : decoder only (encoder frozen)

Each epoch draws, per training image, one of the cached views (clean / augmented).
Best checkpoint by teacher-forced val loss (full val split) is saved as a
complete HF model directory usable by predict.py.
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
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup  # noqa: E402
from transformers.modeling_outputs import BaseModelOutput  # noqa: E402

from rxocr.data import load_labels  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="microsoft/trocr-small-handwritten")
ap.add_argument("--out", default="runs/top2")
ap.add_argument("--cache", default="cache")
ap.add_argument("--split_layer", type=int, default=10)
ap.add_argument("--train_top", type=int, default=2)
ap.add_argument("--views", type=int, default=3)
ap.add_argument("--epochs", type=float, default=8)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--evals_per_epoch", type=int, default=1)
a = ap.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
torch.set_num_threads(a.threads)

proc = TrOCRProcessor.from_pretrained(a.base)
tok = proc.tokenizer
model = VisionEncoderDecoderModel.from_pretrained(a.base)
cfg = model.config
if cfg.decoder_start_token_id is None:
    cfg.decoder_start_token_id = tok.cls_token_id
cfg.pad_token_id = tok.pad_token_id
cfg.eos_token_id = tok.sep_token_id

enc = model.encoder
top_layers = enc.encoder.layer[a.split_layer:]
for p in model.parameters():
    p.requires_grad = False
trainable = list(model.decoder.parameters())
if getattr(model, "enc_to_dec_proj", None) is not None:
    trainable += list(model.enc_to_dec_proj.parameters())
if a.train_top > 0:
    assert a.train_top == len(top_layers), "train_top must equal 12 - split_layer"
    trainable += list(top_layers.parameters()) + list(enc.layernorm.parameters())
for p in trainable:
    p.requires_grad = True
print("trainable params:", sum(p.numel() for p in trainable))

train = load_labels(ROOT / "splits/train.csv")
val = load_labels(ROOT / "splits/val.csv")
views = [np.load(ROOT / a.cache / f"train_v{v}.npy", mmap_mode="r") for v in range(a.views)]
val_x = np.load(ROOT / a.cache / "val_v0.npy", mmap_mode="r")


PRECOMPUTED = False
if a.train_top == 0:
    # encoder fully frozen: run the top layers once, keep final encoder output in RAM
    @torch.no_grad()
    def _final(arr):
        out = np.empty(arr.shape, dtype=np.float16)
        for i in range(0, len(arr), 32):
            h = torch.from_numpy(np.asarray(arr[i:i + 32], dtype=np.float32))
            for L in top_layers:
                h = L(h)[0]
            out[i:i + 32] = enc.layernorm(h).numpy().astype(np.float16)
        return out
    t = time.time()
    views = [_final(v) for v in views]
    val_x = _final(val_x)
    PRECOMPUTED = True
    print(f"precomputed final encoder outputs in {time.time()-t:.0f}s", flush=True)


def labels(texts):
    lab = tok(texts, padding=True, max_length=32, truncation=True, return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    return lab


def top(h, grad):
    if PRECOMPUTED:
        return h
    with torch.set_grad_enabled(grad and a.train_top > 0):
        for L in top_layers:
            h = L(h)[0]
        return enc.layernorm(h)


def fwd(h, lab, grad):
    y = top(h, grad)
    return model(encoder_outputs=BaseModelOutput(last_hidden_state=y), labels=lab).loss


@torch.no_grad()
def val_loss():
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val), 32):
        h = torch.from_numpy(np.asarray(val_x[i:i + 32], dtype=np.float32))
        lab = labels([t for _, t in val[i:i + 32]])
        k = (lab != -100).sum().item()
        tot += fwd(h, lab, False).item() * k; n += k
    model.train()
    return tot / n


spe = math.ceil(len(train) / a.bs)
total = int(spe * a.epochs)
opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(0.05 * total), total)
out = ROOT / a.out
out.mkdir(parents=True, exist_ok=True)
log = open(out / "log.jsonl", "w")
(out / "args.json").write_text(json.dumps(vars(a), indent=1))

model.train()
step, best, t0 = 0, float("inf"), time.time()
vl0 = val_loss()
print("initial val loss", vl0, flush=True)
log.write(json.dumps({"step": 0, "val_loss": vl0}) + "\n")
eval_every = max(1, spe // a.evals_per_epoch)
while step < total:
    order = list(range(len(train))); random.shuffle(order)
    for i in range(0, len(order), a.bs):
        idx = sorted(order[i:i + a.bs])
        v = random.randrange(a.views)
        h = torch.from_numpy(np.asarray(views[v][idx], dtype=np.float32))
        lab = labels([train[j][1] for j in idx])
        loss = fwd(h, lab, True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 25 == 0:
            print(f"step {step}/{total} loss {loss.item():.3f} {(time.time()-t0)/step:.2f}s/step", flush=True)
        if step % eval_every == 0 or step == total:
            vl = val_loss()
            rec = {"step": step, "epoch": round(step / spe, 2), "train_loss": loss.item(), "val_loss": vl, "elapsed": round(time.time() - t0)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print("EVAL", rec, flush=True)
            if vl < best:
                best = vl
                model.save_pretrained(out / "best", safe_serialization=True)
                proc.save_pretrained(out / "best")
                print("saved best", flush=True)
        if step >= total:
            break
print("done; best val loss", best)
