"""Build 5 CV folds for Train.csv.

- Stratified by scan batch (A: height <= 150 px, B: height > 150 px) and by line length.
- Near-duplicate transcriptions (normalized similarity >= 0.9) share a group, so they
  never straddle train/validation.

Output: data/folds.csv with columns ID, Target, fold, batch, h, w, n_chars, group
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from rapidfuzz import fuzz, process
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS = 5
SIM_THRESHOLD = 90  # rapidfuzz ratio (0-100)
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data"))


def normalize(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def near_duplicate_groups(texts: list[str]) -> np.ndarray:
    norm = [normalize(t) for t in texts]
    sim = process.cdist(norm, norm, scorer=fuzz.ratio, workers=-1)
    parent = list(range(len(texts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ii, jj = np.where(np.triu(sim >= SIM_THRESHOLD, k=1))
    for i, j in zip(ii, jj):
        parent[find(i)] = find(j)
    return np.array([find(i) for i in range(len(texts))])


def main():
    df = pd.read_csv(DATA / "Train.csv")
    sizes = [Image.open(DATA / "images" / f"{i}.jpg").size for i in df.ID]
    df["w"] = [s[0] for s in sizes]
    df["h"] = [s[1] for s in sizes]
    df["batch"] = np.where(df.h > 150, "B", "A")
    df["n_chars"] = df.Target.str.len()
    df["group"] = near_duplicate_groups(df.Target.tolist())

    len_bin = pd.qcut(df.n_chars, 4, labels=False)
    strat = df.batch + "_" + len_bin.astype(str)
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(sgkf.split(df, strat, groups=df.group)):
        df.loc[df.index[va], "fold"] = k

    assert (df.fold >= 0).all()
    df[["ID", "Target", "fold", "batch", "h", "w", "n_chars", "group"]].to_csv(DATA / "folds.csv", index=False)

    n_groups = df.group.nunique()
    multi = df.group.value_counts()
    print(f"rows={len(df)} groups={n_groups} rows_in_multi_groups={int(multi[multi > 1].sum())}")
    print(pd.crosstab(df.fold, df.batch, margins=True))
    print(df.groupby("fold").n_chars.mean().round(1).to_string())
    # Leakage check: no group in more than one fold
    assert (df.groupby("group").fold.nunique() == 1).all()
    print("folds.csv written; no group straddles folds")


if __name__ == "__main__":
    main()
