"""Near-tie arbitration by joint VLM + CTC decoders ("C5" rule, chosen on fold 0: k = 3, delta = 0.05).

For every Test line, rank the pool candidates by the selection objective of the first stage,
    obj(c) = risk(c) - lambda * (ctc(c) - max_c' ctc(c'))      (same voters, lambda and CTC judge),
and take the two best, cand0 and cand1. If obj(cand1) - obj(cand0) <= delta and at least k of the 5 joint
decoders (beam search scored by VLM + 0.3 * PP-OCRv6 CTC, scripts/infer_vlm.py with ctc_fusion) read exactly cand1
as their top-1, the line's output becomes cand1; otherwise the output of the first stage (sub09_test.csv) is kept.

Usage: python scripts/near_tie.py <predictions dir> <pool.csv> <sub09_test.csv> <out final_submission.csv> [workers]
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.ctc import CTCJudge  # noqa: E402
from utils.submission import DATA_DIR, check_submission  # noqa: E402
from utils.systems import load_config, load_system, load_voters, resolve_path, risk, voter_refs  # noqa: E402

STATE = {}  # per-process: config, voters, CTC judge


def init_worker(pred_dir: str):
    cfg = load_config()
    model = os.environ.get("PPOCR_MODEL", resolve_path(cfg["ctc_judge"]))
    STATE.update(cfg=cfg, voters=load_voters(cfg, pred_dir), judge=CTCJudge(model, int(cfg["torch_threads"])),
                 img_dir=os.environ.get("IMG_DIR", str(DATA_DIR / "images")))


def best_two(item: tuple[str, list[str]]) -> tuple[str, list[tuple[str, float]]]:
    """The two best candidates of one line (pool order kept for ties) with their objective values."""
    line_id, cands = item
    cfg, judge = STATE["cfg"], STATE["judge"]
    lp = judge.log_posteriors(f"{STATE['img_dir']}/{line_id}.jpg")
    ctc = [judge.score(lp, t) for t in cands]
    refs = voter_refs(STATE["voters"], line_id, float(cfg["nbest_weight"]))
    best_ctc, lam = max(ctc), float(cfg["lambda_ctc"])
    obj = [risk(t, refs) - lam * (c - best_ctc) for t, c in zip(cands, ctc)]
    order = sorted(range(len(cands)), key=lambda j: obj[j])  # stable: ties keep the pool order
    return line_id, [(cands[j], obj[j]) for j in order[:2]]


def main(pred_dir: str, pool_csv: str, base_csv: str, out_csv: str, workers: int):
    t0 = time.time()
    cfg = load_config()
    rule = cfg["near_tie"]
    k, delta = int(rule["min_votes"]), float(rule["delta"])
    pool = pd.read_csv(pool_csv, keep_default_na=False)
    items = [(i, list(g.text)) for i, g in pool.groupby("ID")]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker,
                                 initargs=(pred_dir,)) as ex:
            best2 = dict(ex.map(best_two, items, chunksize=8))
    else:
        init_worker(pred_dir)
        best2 = dict(map(best_two, items))
    joint = [load_system(os.path.join(pred_dir, d["dir"], d["file"])) for d in rule["joint_decoders"]]
    sub = pd.read_csv(base_csv, keep_default_na=False)
    new, n_switch = [], 0
    for i, t in zip(sub.ID, sub.Target):
        c = best2.get(i, [])
        if len(c) >= 2:
            c1 = " ".join(c[1][0].split())
            votes = sum((s.get(i) or [("", 0)])[0][0] == c1 for s in joint)
            if votes >= k and c[1][1] - c[0][1] <= delta and c1 != t:
                new.append(c1)
                n_switch += 1
                continue
        new.append(t)
    out = sub.copy()
    out["Target"] = new
    assert len(out) == len(sub) and (out.Target.str.strip() != "").all()
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False, lineterminator="\n")
    n = check_submission(out_csv)
    print(f"near-tie rule (k={k}, delta={delta}): {n_switch} of {n} lines switched to cand1, "
          f"{(time.time() - t0) / 60:.1f} min -> {out_csv}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5], int(sys.argv[5]) if len(sys.argv) > 5 else 1)
