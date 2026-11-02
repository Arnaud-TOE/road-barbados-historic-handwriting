"""Test predictions of the fine-tuned PP-OCRv6 recognizer (greedy CTC decoding with the kraken CLI on the
pre-segmented line images; same command as at the end of scripts/train_ppocr.py).

Usage: python scripts/predict_ppocr.py <model.safetensors> <out dir> [device]
Writes <out dir>/test_preds.csv (ID, Target = prediction).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
model, out_dir = os.path.abspath(sys.argv[1]), Path(sys.argv[2])
device = sys.argv[3] if len(sys.argv) > 3 else "cuda:0"
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
IMG_DIR = Path(os.environ.get("IMG_DIR", DATA_DIR / "images")).resolve()
test = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig")
work = (out_dir / "work").resolve()
work.mkdir(parents=True, exist_ok=True)
for i in test.ID:  # kraken writes <image>.pred.txt next to each input: work on symlinks
    dst = work / f"{i}.jpg"
    if not dst.exists():
        os.symlink(IMG_DIR / f"{i}.jpg", dst)
t0 = time.time()
cmd = ["kraken", "-d", device, "-I", f"{work}/*.jpg", "-o", ".pred.txt", "ocr", "-m", model, "--no-segmentation"]
print("$", " ".join(cmd), flush=True)
r = subprocess.run(cmd, text=True, capture_output=True)
print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
if r.returncode != 0:
    raise SystemExit(f"kraken failed with code {r.returncode}")
preds = []
for i in test.ID:
    f = work / f"{i}.jpg.pred.txt"
    if not f.exists():
        f = work / f"{i}.pred.txt"
    preds.append(" ".join(f.read_text(encoding="utf-8").split()) if f.exists() else "")
pd.DataFrame({"ID": test.ID, "Target": preds}).to_csv(out_dir / "test_preds.csv", index=False, lineterminator="\n")
n_empty = sum(p == "" for p in preds)
print(f"PP-OCRv6 Test predictions: {len(preds)} lines ({n_empty} empty), {(time.time() - t0) / 60:.1f} min "
      f"-> {out_dir / 'test_preds.csv'}", flush=True)
