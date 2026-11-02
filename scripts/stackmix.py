"""StackMix synthetic lines from word crops of the TRAINING images (StackMix step 2; allowed by Zindi staff).

Each synthetic line re-renders a text with word crops cut from other training lines of the same scan batch:
  - "real":   the text of a real training line, every word replaced by a random crop of the same word;
  - "splice": first part of one real line + last part of another (new but local word n-grams);
  - "random": a random sequence of word crops (the original StackMix recipe, no language prior).
Crops are height-normalised to the height of a real line of the batch, their paper level is matched, and
they are concatenated (the crops already carry half of the inter-word gaps). Only lines of the allowed folds
are used, both as text sources and as crop sources.

Usage: python scripts/stackmix.py <words.csv> <out_dir> <n_lines> <exclude_folds, e.g. "0" or ""> [seed]
Writes <out_dir>/<ID>.jpg and <out_dir>/synth.csv (ID, Target, path, batch, kind).
"""
import os
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image

words_csv, out_dir, n_lines, excl = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 42
DATA_DIR = os.environ.get("DATA_DIR", "data")
IMG_DIR = os.environ.get("IMG_DIR", f"{DATA_DIR}/images")
excl = {int(f) for f in excl.split(",") if f not in ("", "none")}
rng = random.Random(seed)
os.makedirs(out_dir, exist_ok=True)

wd = pd.read_csv(words_csv, keep_default_na=False)
wd = wd[~wd.fold.isin(excl)]
# reliable alignments only: the model reads the line well, the word is aligned, sensible crop width
wd["cw"] = wd.x1 - wd.x0
g = wd.groupby("ID").agg(al=("aligned", "all"), cer=("cer", "first"), nan=("cw", lambda s: s.isna().any()))
wd = wd[wd.ID.isin(g.index[g.al & (g.cer <= 0.10) & ~g.nan])]
L = wd.word.str.len().clip(lower=1)
wd = wd[(wd.cw >= 0.04 * wd.h * L) & (wd.cw <= 0.8 * wd.h * L + 0.6 * wd.h)]
print("usable word crops:", len(wd), "from", wd.ID.nunique(), "lines", flush=True)

folds = pd.read_csv(f"{DATA_DIR}/folds.csv", keep_default_na=False)
folds["Target"] = folds.Target.map(lambda t: " ".join(t.split()))
folds = folds[~folds.fold.isin(excl)]
bank = {b: {w: g[["ID", "x0", "x1"]].values.tolist() for w, g in wd[wd.batch == b].groupby("word")} for b in ("A", "B")}
flat = {b: wd[wd.batch == b][["word", "ID", "x0", "x1"]].values.tolist() for b in ("A", "B")}
texts = {b: folds[folds.batch == b][["ID", "Target"]].values.tolist() for b in ("A", "B")}
p_batch_a = (folds.batch == "A").mean()
_cache = {}


def image(i):
    if i not in _cache:
        if len(_cache) > 3000:
            _cache.clear()
        _cache[i] = Image.open(f"{IMG_DIR}/{i}.jpg").convert("RGB")
    return _cache[i]


def paper(arr):
    """Per-channel paper colour (80th percentile)."""
    return np.percentile(arr.reshape(-1, 3), 80, axis=0) + 1e-3


_core = {}


def core(i):
    """(y centre, height) of the main text band of a line image, from the smoothed row ink profile."""
    if i not in _core:
        g = np.asarray(image(i).convert("L"), dtype=np.float32)
        ink = (g < np.percentile(g, 80) * 0.7).sum(1).astype(np.float32)
        k = max(3, int(len(ink) * 0.05) | 1)
        sm = np.convolve(ink, np.ones(k) / k, mode="same")
        a, b = int(len(sm) * 0.2), max(int(len(sm) * 0.8), int(len(sm) * 0.2) + 1)
        yc = a + int(sm[a:b].argmax())
        lo = hi = yc
        while lo > 0 and sm[lo - 1] > 0.35 * sm[yc]:
            lo -= 1
        while hi < len(sm) - 1 and sm[hi + 1] > 0.35 * sm[yc]:
            hi += 1
        _core[i] = ((lo + hi) / 2, max(4.0, hi - lo + 1.0))
    return _core[i]


def render(crops, tmpl):
    """Paste the crops side by side on a canvas with the geometry (height, text band) of a real line."""
    H = image(tmpl).size[1]
    yc_t, hc_t = core(tmpl)
    col = paper(np.asarray(image(tmpl), dtype=np.float32))
    parts = []
    for i, x0, x1 in crops:
        im = image(i)
        yc_s, hc_s = core(i)
        s = float(np.clip(hc_t / hc_s, 0.5, 2.0))
        x0, x1 = int(round(x0)), int(round(x1))
        c = im.crop((max(0, x0), 0, max(x0 + 2, x1), im.size[1]))
        c = c.resize((max(2, round(c.size[0] * s)), max(2, round(c.size[1] * s))), Image.BICUBIC)
        a = np.asarray(c, dtype=np.float32)
        a = np.clip(a * (col / paper(a)), 0, 255)
        canvas = np.tile(col, (H, a.shape[1], 1))
        off = int(round(yc_t - yc_s * s))              # align the text bands
        top, bot = max(0, off), min(H, off + a.shape[0])
        if bot > top:
            canvas[top:bot] = a[top - off: bot - off]
        jit = rng.randint(-2, 2)                       # small spacing jitter at the seams
        if jit < 0 and canvas.shape[1] > 8:
            canvas = canvas[:, -jit:]
        elif jit > 0:
            canvas = np.concatenate([np.tile(col, (H, jit, 1)), canvas], axis=1)
        parts.append(canvas)
    return Image.fromarray(np.concatenate(parts, axis=1).astype(np.uint8))


def pick(b, w, avoid=None):
    cands = bank[b].get(w)
    if not cands:
        return None
    alt = [c for c in cands if c[0] != avoid]
    return rng.choice(alt or cands)


rows, n, tries = [], 0, 0
while n < n_lines and tries < n_lines * 20:
    tries += 1
    b = "A" if rng.random() < p_batch_a else "B"
    kind = rng.choices(["real", "splice", "random"], weights=[0.5, 0.3, 0.2])[0]
    if kind == "random":
        k = rng.randint(6, 14)
        sel = [rng.choice(flat[b]) for _ in range(k)]
        words = [s[0] for s in sel]
        crops = [(s[1], s[2], s[3]) for s in sel]
    else:
        src_id, t = rng.choice(texts[b])
        t = t.split(" ")
        if kind == "splice":
            u = rng.choice(texts[b])[1].split(" ")
            t = t[: rng.randint(2, max(2, len(t) - 1))] + u[rng.randint(1, max(1, len(u) - 2)):]
        crops = [pick(b, w, avoid=src_id) for w in t]
        if any(c is None for c in crops):
            continue
        words = t
    text = " ".join(words)
    if not (20 <= len(text) <= 140):
        continue
    img = render(crops, src_id if kind != "random" else rng.choice(texts[b])[0])
    sid = f"syn{seed}_{n:06d}"
    path = os.path.abspath(f"{out_dir}/{sid}.jpg")
    img.save(path, quality=92)
    rows.append((sid, text, path, b, kind))
    n += 1
    if n % 1000 == 0:
        print(n, "lines", flush=True)
pd.DataFrame(rows, columns=["ID", "Target", "path", "batch", "kind"]).to_csv(f"{out_dir}/synth.csv", index=False)
print("done", n, "synthetic lines ->", out_dir, flush=True)
