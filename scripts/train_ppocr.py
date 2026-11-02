"""Fine-tune the historical PP-OCRv6 line recognizer (kraken 7.1.1; Apache-2.0 weights, Zenodo record 21788410,
"medium" variant) on the challenge lines, then predict the held-out fold and Test. A CTC recognizer: a model family
very different from the VLMs, used as a voter (weight 4) and as the CTC judge of the selection step.

Usage: python scripts/train_ppocr.py <config.json>       (from the package root; env CFG_JSON may override keys)
Outputs in out_dir: ckpt/ (kraken checkpoints), model_final.safetensors (best checkpoint on the held-out fold),
val_preds.csv (ID, Target, ..., Pred), test_preds.csv (ID, Target = prediction), log.json
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = {
    "variant_url": "https://zenodo.org/api/records/21788410/files/medium.safetensors/content",
    "val_fold": 0,          # -1 = train on all folds
    "device": "cuda:0",     # or "cpu"
    "epochs": 12,
    "batch_size": 4,
    "augment": True,
    "seed": 42,
    "workers": 4,
    "resize": "new",
    "extra_train_args": [],
    "max_train": 0,         # >0: subsample training lines (smoke tests)
    "work_dir": "",         # kraken "path" dataset dir (image + .gt.txt side by side); default <out_dir>/work
    "out_dir": "outputs/train/ppocr",
}
CFG.update(json.load(open(sys.argv[1], encoding="utf-8")))
if os.environ.get("CFG_JSON"):
    CFG.update(json.loads(os.environ["CFG_JSON"]))

OUT = CFG["out_dir"]
os.makedirs(OUT, exist_ok=True)
LOG = {"cfg": CFG}
T0 = time.time()


def save_log():
    json.dump(LOG, open(f"{OUT}/log.json", "w"), indent=2, default=str)


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, capture_output=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")
    return r


def cost(ref, pred):
    return Levenshtein.distance(ref.split(), pred.split()) / 12 + Levenshtein.distance(ref, pred) / 55


def score(refs, preds):
    return 1 - 0.5 * float(np.mean([cost(r, p) for r, p in zip(refs, preds)]))


try:
    LOG["hardware"] = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]).stdout.strip()
except (OSError, RuntimeError):
    LOG["hardware"] = "no NVIDIA GPU visible"
DATA_DIR = os.environ.get("DATA_DIR", f"{ROOT}/data")
IMG_DIR = os.path.abspath(os.environ.get("IMG_DIR", f"{DATA_DIR}/images"))
folds = pd.read_csv(f"{DATA_DIR}/folds.csv", keep_default_na=False)
folds["Target"] = folds.Target.map(lambda t: " ".join(t.split()))
test = pd.read_csv(f"{DATA_DIR}/Test.csv", encoding="utf-8-sig")
trn = folds[folds.fold != CFG["val_fold"]]
if CFG["max_train"]:
    trn = trn.sample(CFG["max_train"], random_state=0)
val = folds[folds.fold == CFG["val_fold"]] if CFG["val_fold"] >= 0 else folds.sample(200, random_state=0)

# kraken "path" format: image + <stem>.gt.txt side by side, in a writable directory
W = os.path.abspath(CFG["work_dir"] or f"{OUT}/work")
for split, df, with_gt in (("train", trn, True), ("val", val, True), ("test", test.assign(Target=""), False)):
    d = f"{W}/{split}"
    os.makedirs(d, exist_ok=True)
    with open(f"{W}/{split}.txt", "w") as man:
        for r in df.itertuples():
            dst = f"{d}/{r.ID}.jpg"
            if not os.path.exists(dst):
                os.symlink(f"{IMG_DIR}/{r.ID}.jpg", dst)
            if with_gt:
                open(f"{d}/{r.ID}.gt.txt", "w", encoding="utf-8").write(r.Target)
            man.write(dst + "\n")
print("prepared", len(trn), len(val), len(test), flush=True)

base = f"{W}/medium.safetensors"
sh(["curl", "-sL", "--fail", "-o", base, CFG["variant_url"]])
LOG["base_model_bytes"] = os.path.getsize(base)

# ---- fine-tune ----
t1 = time.time()
cmd = ["ketos", "-d", CFG["device"], "--workers", str(CFG["workers"]), "-s", str(CFG["seed"]), "train", "-i", base,
       "--resize", CFG["resize"], "-f", "path", "-t", f"{W}/train.txt", "-e", f"{W}/val.txt", "-B", str(CFG["batch_size"]),
       "-N", str(CFG["epochs"]), "-q", "fixed", "-o", f"{OUT}/ckpt", "--augment" if CFG["augment"] else "--no-augment"] \
    + CFG["extra_train_args"]
r = sh(cmd)
LOG["train_minutes"] = round((time.time() - t1) / 60, 1)
LOG["train_tail"] = (r.stdout + r.stderr)[-1500:]
ckpts = sorted(glob.glob(f"{OUT}/ckpt/**/*.safetensors", recursive=True), key=os.path.getmtime)
LOG["checkpoints"] = ckpts
best = [c for c in ckpts if "best" in os.path.basename(c)]
model = (best or ckpts)[-1]
LOG["model_used"] = model
save_log()
print("model:", model, flush=True)


# ---- inference with the kraken CLI on pre-segmented lines (greedy CTC decoding) ----
def recognize(split, ids):
    t = time.time()
    sh(["kraken", "-d", CFG["device"], "-I", f"{W}/{split}/*.jpg", "-o", ".pred.txt", "ocr", "-m", model,
        "--no-segmentation"])
    preds = []
    for i in ids:
        f = f"{W}/{split}/{i}.jpg.pred.txt"
        if not os.path.exists(f):
            f = f"{W}/{split}/{i}.pred.txt"
        preds.append(" ".join(open(f, encoding="utf-8").read().split()) if os.path.exists(f) else "")
    LOG[f"infer_minutes_{split}"] = round((time.time() - t) / 60, 1)
    return preds


pv = recognize("val", val.ID.tolist())
LOG["val_score"] = round(score(val.Target.tolist(), pv), 5)
LOG["val_empty"] = sum(p == "" for p in pv)
LOG["val_by_batch"] = {b: round(score(g.Target.tolist(), [p for p, k in zip(pv, val.batch) if k == b]), 5)
                       for b, g in val.groupby("batch")}
val.assign(Pred=pv).to_csv(f"{OUT}/val_preds.csv", index=False)
save_log()
print("[VAL]", LOG["val_score"], LOG.get("val_by_batch"), flush=True)
pt = recognize("test", test.ID.tolist())
pd.DataFrame({"ID": test.ID, "Target": pt}).to_csv(f"{OUT}/test_preds.csv", index=False)
shutil.copy(model, f"{OUT}/model_final.safetensors")
LOG["total_minutes"] = round((time.time() - T0) / 60, 1)
LOG["status"] = "OK"
save_log()
print("DONE", flush=True)
