"""Image preprocessing, label loading, lexicon handling."""
from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


# ---------------------------------------------------------------- text utils
def norm(s: str) -> str:
    """Canonical form used for matching / scoring: NFKC, casefold, collapse spaces."""
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_labels(csv_path: str | Path) -> list[tuple[str, str]]:
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [(r["Images"].strip(), r["Text"].strip()) for r in rows]


def load_lexicon(path: str | Path) -> list[str]:
    """One name per line. A CSV with a header is accepted too (first column, or a
    column called name/Text/medicine). Duplicates (after norm) keep first spelling."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    names: list[str] = []
    if path.suffix.lower() == ".csv" and lines:
        reader = csv.reader(lines)
        header = next(reader)
        cols = [h.strip().lower() for h in header]
        idx = next((cols.index(c) for c in ("name", "text", "medicine", "medicine_name") if c in cols), 0)
        names = [row[idx] for row in reader if row and len(row) > idx]
    else:
        names = lines
    seen, out = set(), []
    for n in names:
        n = n.strip()
        if n and norm(n) not in seen:
            seen.add(norm(n))
            out.append(n)
    return out


# ---------------------------------------------------------------- images
def crop_ink(img: Image.Image, thr: int = 200, margin: int = 12) -> Image.Image:
    """Crop the 512x512 canvas to the bounding box of dark (ink) pixels.

    The crops are mostly white with the word in a horizontal band; TrOCR resizes
    every input to 384x384, so cropping first keeps far more resolution on the
    strokes. Isolated specks are ignored by requiring a few dark pixels per
    row/column.
    """
    g = np.asarray(img.convert("L"))
    ink = g < thr
    rows = np.where(ink.sum(1) >= 2)[0]
    cols = np.where(ink.sum(0) >= 2)[0]
    if len(rows) == 0 or len(cols) == 0:
        return img.convert("RGB")
    y0, y1 = max(rows[0] - margin, 0), min(rows[-1] + margin, g.shape[0])
    x0, x1 = max(cols[0] - margin, 0), min(cols[-1] + margin, g.shape[1])
    return img.convert("RGB").crop((x0, y0, x1, y1))


def pad_to_aspect(img: Image.Image, min_aspect: float = 2.0) -> Image.Image:
    """Pad (white) so width/height >= min_aspect; avoids extreme vertical stretch
    of short words when the processor squashes to 384x384."""
    w, h = img.size
    if w / h >= min_aspect:
        return img
    new_w = int(h * min_aspect)
    pad = new_w - w
    return ImageOps.expand(img, border=(pad // 2, 0, pad - pad // 2, 0), fill=(255, 255, 255))


def load_image(path: str | Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return pad_to_aspect(crop_ink(img))
