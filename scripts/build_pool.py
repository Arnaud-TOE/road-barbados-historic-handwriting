"""Candidate pool of the selection step: for every Test line, the union of the candidates of the pool
members (top-1, plus the n-best when the member's "pool" mode is "nbest"). PP-OCRv6 (pool "none") only votes
and scores: it is never selectable, because it always maximises its own CTC score.

Usage: python scripts/build_pool.py <predictions dir> <out pool.csv>      (columns ID, text; sorted)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.submission import DATA_DIR  # noqa: E402
from utils.systems import load_config, load_system, member_path  # noqa: E402


def build(pred_dir: str) -> pd.DataFrame:
    cfg = load_config()
    ids = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig").ID.tolist()
    members = [m for m in cfg["members"] if m["pool"] in ("top1", "nbest")]
    systems = [(load_system(member_path(m, pred_dir)), m["pool"] == "nbest") for m in members]
    rows = set()
    for i in ids:
        for system, nbest in systems:
            for text, rank in system.get(i, []):
                if (rank == 0 or nbest) and text:
                    rows.add((i, text))
    print("pool members:", ", ".join(m["name"] for m in members), flush=True)
    return pd.DataFrame(sorted(rows), columns=["ID", "text"])


if __name__ == "__main__":
    pred_dir, out = sys.argv[1], sys.argv[2]
    df = build(pred_dir)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(f"pool: {len(df)} candidates for {df.ID.nunique()} lines -> {out}", flush=True)
