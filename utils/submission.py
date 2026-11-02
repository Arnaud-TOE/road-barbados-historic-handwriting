"""Text normalisation of predictions and validation of the Zindi submission format.

A submission has the columns ID, Target, one row per Test.csv ID (same order), UTF-8 without BOM,
single-line, non-empty texts.
"""
from __future__ import annotations

import itertools
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
FALLBACK = "the"  # most frequent word; strictly better than an empty string
MAX_RUN = 12  # longest identical-token run in Train labels is 11
REPEAT = re.compile(r"\b([A-Za-z]{2,})(?:\s+\1\b){2,}")


def clean_text(x) -> str:
    """Single-line text with single spaces; degenerate decoding loops removed."""
    if x is None or (isinstance(x, float) and x != x):
        return ""
    t = " ".join(str(x).replace("\r", " ").replace("\n", " ").split())
    # Degenerate decoding loops ("given given given ..."): no Train label has a word repeated 3+
    # times in a row (checked on all 4098 rows), so collapsing such runs to one word is safe.
    t = REPEAT.sub(r"\1", t)
    # Any other token (".", "_", "x") repeated more than MAX_RUN times in a row is a loop: the longest
    # such run in Train labels is 11 ("_"), so longer runs are dropped entirely.
    out = []
    for tok, grp in itertools.groupby(t.split()):
        n = len(list(grp))
        if n <= MAX_RUN:
            out.extend([tok] * n)
    return " ".join(out)


def build(pred: pd.DataFrame) -> pd.DataFrame:
    """Return the submission frame (ID, Target) in Test.csv order; raises on duplicate or unknown IDs."""
    test_ids = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig").ID
    if pred.ID.duplicated().any():
        raise ValueError(f"duplicate IDs: {pred.ID[pred.ID.duplicated()].tolist()[:5]}")
    extra = set(pred.ID) - set(test_ids)
    if extra:
        raise ValueError(f"{len(extra)} IDs not in Test.csv, e.g. {list(extra)[:5]}")
    sub = pd.DataFrame({"ID": test_ids}).merge(pred[["ID", "Target"]], on="ID", how="left")
    sub["Target"] = sub.Target.map(clean_text)
    n_empty = int((sub.Target == "").sum())
    if n_empty:
        print(f"WARNING: {n_empty} missing/empty predictions -> fallback '{FALLBACK}'")
        sub.loc[sub.Target == "", "Target"] = FALLBACK
    assert len(sub) == len(test_ids) and sub.Target.str.len().gt(0).all()
    return sub


def check_submission(path: str | Path) -> int:
    """Validate a written submission file against Test.csv; returns the number of rows."""
    test_ids = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig").ID.tolist()
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError("submission must be UTF-8 without BOM")
    sub = pd.read_csv(path, keep_default_na=False)
    if list(sub.columns) != ["ID", "Target"]:
        raise ValueError(f"columns must be ID, Target (got {list(sub.columns)})")
    if sub.ID.tolist() != test_ids:
        raise ValueError("IDs must be exactly the Test.csv IDs, once each, in Test.csv order")
    if (sub.Target.str.strip() == "").any() or sub.Target.str.contains("\n").any():
        raise ValueError("empty or multi-line Target found")
    return len(sub)
