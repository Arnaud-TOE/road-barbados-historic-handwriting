"""Word boundaries of the training lines by CTC forced alignment under the fine-tuned PP-OCRv6 (StackMix step 1).

For every training line: one forward pass of the kraken model, Viterbi forced alignment of the ground-truth
transcription on the CTC output, then each word's x-span in the original image. Word crops run from the
middle of the gap before the word to the middle of the gap after it, so concatenated crops keep natural spacing.
Writes <out>.csv with one row per word: ID, batch, fold, k (word index), n_words, word, x0, x1, w, h, cer, conf.

Usage: python scripts/word_align.py <model.safetensors> <out.csv> [device]   (from the package root)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

from kraken.lib.dataset import ImageInputTransforms
from kraken.models.loaders import load_safetensors

model_path, out_path = sys.argv[1], sys.argv[2]
DATA_DIR = os.environ.get("DATA_DIR", "data")
IMG_DIR = os.environ.get("IMG_DIR", f"{DATA_DIR}/images")
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
torch.set_num_threads(8)
m = load_safetensors(model_path)[0]
m.eval().to(device)
_, c, h, w = m.input
PAD = 16
tf = ImageInputTransforms(1, h, w, c, (PAD, 0), True, dtype=torch.float32)
c2l = m.codec.c2l
l2c = {tuple(v): k for k, v in c2l.items()}
NEG = -1e30


def encode(text):
    """Label sequence of the text and, for each label, the index of the character it comes from."""
    lab, src = [], []
    for j, ch in enumerate(text):
        for x in c2l.get(ch, []):
            lab.append(x)
            src.append(j)
    return np.array(lab, dtype=np.int64), np.array(src, dtype=np.int64)


def greedy(lp):
    best = lp.argmax(1)
    out, prev = [], 0
    for b in best:
        if b != prev and b != 0:
            out.append(l2c.get((int(b),), ""))
        prev = b
    return "".join(out)


def forced_align(lp, lab):
    """Viterbi CTC alignment: for each frame, the index of the label it emits (-1 = blank)."""
    T, L = lp.shape[0], len(lab)
    S = 2 * L + 1
    ext = np.zeros(S, dtype=np.int64)
    ext[1::2] = lab
    emit = lp[:, ext]
    skip_ok = np.zeros(S, dtype=bool)
    skip_ok[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
    dp = np.full(S, NEG)
    dp[0] = emit[0, 0]
    dp[1] = emit[0, 1]
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        step = np.concatenate(([NEG], dp[:-1]))
        skip = np.where(skip_ok, np.concatenate(([NEG, NEG], dp[:-2])), NEG)
        cand = np.stack([dp, step, skip])
        best = cand.argmax(0)
        dp = cand[best, np.arange(S)] + emit[t]
        bp[t] = best
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    if dp[s] < NEG / 2:
        return None, None
    score = float(dp[s])
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(bp[t, s])
    return np.where(path % 2 == 1, (path - 1) // 2, -1), score


folds = pd.read_csv(f"{DATA_DIR}/folds.csv", keep_default_na=False)
folds["Target"] = folds.Target.map(lambda t: " ".join(t.split()))
if os.environ.get("LIMIT"):                  # smoke tests
    folds = folds.sample(int(os.environ["LIMIT"]), random_state=0)
rows, t0, n_fail = [], time.time(), 0
for n, r in enumerate(folds.itertuples()):
    im = Image.open(f"{IMG_DIR}/{r.ID}.jpg")
    W0, H0 = im.size
    x = tf(im).unsqueeze(0)
    with torch.inference_mode():
        lp = m(x.to(device))[0][0, :, 0, :].T.float().log_softmax(-1).cpu().numpy()
    T = lp.shape[0]
    Win = x.shape[-1]
    Wt = Win - 2 * PAD                      # width of the height-normalised line before padding
    stride = Win / T
    text = r.Target
    lab, src = encode(text)
    pred = greedy(lp)
    cer = Levenshtein.distance(pred, text) / max(1, len(text))
    ali, sc = forced_align(lp, lab) if len(lab) else (None, None)
    if ali is None:
        n_fail += 1
        continue
    # first / last frame of every character
    first, last = {}, {}
    for t, li in enumerate(ali):
        if li >= 0:
            j = int(src[li])
            first.setdefault(j, t)
            last[j] = t
    words, spans, pos = text.split(" "), [], 0
    for wd in words:
        fr = [f for j in range(pos, pos + len(wd)) for f in (first.get(j), last.get(j)) if f is not None]
        spans.append((min(fr), max(fr)) if fr else None)
        pos += len(wd) + 1

    def to_x(frame):                         # frame boundary -> x in the original image
        return float(np.clip(((frame * stride) - PAD) * W0 / Wt, 0, W0))

    cuts = [0.0]
    for k in range(len(words) - 1):
        a, b = spans[k], spans[k + 1]
        cuts.append(to_x((a[1] + 1 + b[0]) / 2) if a and b else np.nan)
    cuts.append(float(W0))
    for k, wd in enumerate(words):
        x0, x1 = cuts[k], cuts[k + 1]
        rows.append((r.ID, r.batch, r.fold, k, len(words), wd, x0, x1, W0, H0, round(cer, 4),
                     round(sc / max(1, T), 4), spans[k] is not None))
    if n % 500 == 0:
        print(n, f"{time.time() - t0:.0f}s fails={n_fail}", flush=True)

df = pd.DataFrame(rows, columns=["ID", "batch", "fold", "k", "n_words", "word", "x0", "x1", "w", "h", "cer", "conf", "aligned"])
df.to_csv(out_path, index=False)
print("done", len(df), "words from", df.ID.nunique(), "lines; alignment failures", n_fail, f"{(time.time() - t0) / 60:.1f} min", flush=True)
