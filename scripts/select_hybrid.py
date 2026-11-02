"""Selection and word-level hybrid search (CPU): MBR risk against the voters + PP-OCRv6 CTC likelihood.

For each Test line:
  1. start = argmin over the pool candidates of  obj(c) = risk(c) - lambda * ctc(c)
     risk(c) = weighted mean leaderboard loss of c against every voter's top-1 (weight w) and n-best (w * 0.3),
     ctc(c)  = log-likelihood of c under the fine-tuned PP-OCRv6 for this line image (one forward pass per line);
  2. greedy word-level search: from word alignments of all pool candidates to the current string, try every single
     word substitution / deletion / insertion and apply the one that lowers obj the most; repeat (at most
     max_edits times) until no edit helps. The output can be a string that no single model produced.

Usage: python scripts/select_hybrid.py <predictions dir> <pool.csv> <out dir> [workers]
Writes <out dir>/hybrid_test.csv (ID, start, hybrid, n_edits) and <out dir>/sub09_test.csv (submission before the
near-tie rule, validated with utils.submission.build). Lines are independent, so workers only change the speed.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.ctc import CTCJudge  # noqa: E402
from utils.submission import DATA_DIR, build  # noqa: E402
from utils.systems import load_config, load_voters, resolve_path, risk, voter_refs  # noqa: E402

STATE = {}  # per-process: config, voters, CTC judge


def init_worker(pred_dir: str):
    cfg = load_config()
    model = os.environ.get("PPOCR_MODEL", resolve_path(cfg["ctc_judge"]))
    STATE.update(cfg=cfg, voters=load_voters(cfg, pred_dir), judge=CTCJudge(model, int(cfg["torch_threads"])),
                 img_dir=os.environ.get("IMG_DIR", str(DATA_DIR / "images")))


def variants(pivot_words: list[str], cands: list[str]) -> set[str]:
    """Single-word edits of the pivot (substitution, deletion, insertion) drawn from alignments to the candidates."""
    out = set()
    for cand in cands:
        cw = cand.split()
        for op in Levenshtein.editops(pivot_words, cw):
            v = list(pivot_words)
            if op.tag == "replace":
                v[op.src_pos] = cw[op.dest_pos]
            elif op.tag == "delete":
                del v[op.src_pos]
            elif op.tag == "insert":
                v.insert(op.src_pos, cw[op.dest_pos])
            out.add(" ".join(v))
    return out


def search(item: tuple[str, list[str]]) -> tuple[str, str, str, int]:
    line_id, cands = item
    cfg, judge = STATE["cfg"], STATE["judge"]
    lam = float(cfg["lambda_ctc"])
    lp = judge.log_posteriors(f"{STATE['img_dir']}/{line_id}.jpg")
    refs = voter_refs(STATE["voters"], line_id, float(cfg["nbest_weight"]))
    obj = {c: risk(c, refs) - lam * judge.score(lp, c) for c in cands}
    start = min(obj, key=obj.get)
    cur, steps = start, 0
    cur_obj = risk(cur, refs) - lam * judge.score(lp, cur)
    while steps < int(cfg["max_edits"]):
        best_v, best_o = None, cur_obj
        for v in variants(cur.split(), cands) - {cur}:
            o = risk(v, refs) - lam * judge.score(lp, v)
            if o < best_o - 1e-9:
                best_v, best_o = v, o
        if best_v is None:
            break
        cur, cur_obj, steps = best_v, best_o, steps + 1
    return line_id, start, cur, steps


def main(pred_dir: str, pool_csv: str, out_dir: str, workers: int):
    t0 = time.time()
    pool = pd.read_csv(pool_csv, keep_default_na=False)
    items = [(i, list(g.text)) for i, g in pool.groupby("ID", sort=False)]
    if workers > 1:
        ex = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker, initargs=(pred_dir,))
        results = ex.map(search, items, chunksize=4)
    else:
        init_worker(pred_dir)
        ex, results = None, map(search, items)
    rows = []
    for n, r in enumerate(results):
        rows.append(r)
        if n % 200 == 0:
            print(f"hybrid search {n}/{len(items)} lines, {time.time() - t0:.0f}s", flush=True)
    if ex is not None:
        ex.shutdown()
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    hyb_csv = f"{out_dir}/hybrid_test.csv"
    pd.DataFrame(rows, columns=["ID", "start", "hybrid", "n_edits"]).to_csv(hyb_csv, index=False, lineterminator="\n")
    h = pd.read_csv(hyb_csv, keep_default_na=False).set_index("ID")
    ids = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig").ID.tolist()
    assert set(h.index) == set(ids), "the pool must cover every Test line"
    sub = build(pd.DataFrame({"ID": ids, "Target": h.loc[ids, "hybrid"].tolist()}))
    sub.to_csv(f"{out_dir}/sub09_test.csv", index=False, encoding="utf-8", lineterminator="\n")
    n_changed = int((h.start != h.hybrid).sum())
    print(f"hybrid search done: {len(rows)} lines, {n_changed} changed by word edits, "
          f"{(time.time() - t0) / 60:.1f} min -> {out_dir}/sub09_test.csv", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
