"""Recogniser outputs ("systems") and the ensemble configuration (configs/ensemble.json).

A system file is one of
  - n-best file  ID, rank, text, seq_score     (rank 0 = top-1; written by train_vlm.py / infer_vlm.py)
  - top-1 file   ID, Target  or  ID, Pred      (greedy output; PP-OCRv6 output)
and is read as {ID: [(text, rank), ...]} sorted by rank, texts normalised with clean_text.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

from utils.metric import line_cost
from utils.submission import clean_text

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    return json.load(open(path or ROOT / "configs" / "ensemble.json", encoding="utf-8"))


def resolve_path(path: str) -> str:
    """Expand $MODELS_DIR (default: <package>/models) and other environment variables in a configured path."""
    os.environ.setdefault("MODELS_DIR", str(ROOT / "models"))
    return os.path.expandvars(path)


def member_path(member: dict, pred_dir: str | Path) -> str:
    """Test prediction file of an ensemble member inside a predictions directory."""
    return os.path.join(pred_dir, member["dir"], member["file"])


def load_system(path: str | Path) -> dict[str, list[tuple[str, int]]]:
    df = pd.read_csv(path, keep_default_na=False)
    out: dict[str, list[tuple[str, int]]] = {}
    if "rank" in df.columns:
        for r in df.sort_values(["ID", "rank"]).itertuples():
            out.setdefault(r.ID, []).append((clean_text(r.text), int(r.rank)))
    else:
        col = "Pred" if "Pred" in df.columns else "Target"
        for r in df.itertuples():
            out[r.ID] = [(clean_text(getattr(r, col)), 0)]
    return out


def load_voters(cfg: dict, pred_dir: str | Path) -> list[tuple[dict, float]]:
    """(system, vote weight) of every voting member, in the order of configs/ensemble.json."""
    return [(load_system(member_path(m, pred_dir)), float(m["vote"])) for m in cfg["members"] if m["vote"] > 0]


def voter_refs(voters: list[tuple[dict, float]], line_id: str, nbest_weight: float) -> list[tuple[str, float]]:
    """References of one line: each voter's top-1 at its weight, its ranks 1-2 at weight * nbest_weight."""
    refs = []
    for system, wt in voters:
        for text, rank in system.get(line_id, []):
            if rank == 0:
                refs.append((text, wt))
            elif rank < 3:
                refs.append((text, wt * nbest_weight))
    return refs


def risk(cand: str, refs: list[tuple[str, float]]) -> float:
    """MBR risk: weighted mean leaderboard loss of cand against the references."""
    tw = sum(wt for _, wt in refs)
    return sum(wt * line_cost(t, cand) for t, wt in refs) / tw if tw else 0.0
