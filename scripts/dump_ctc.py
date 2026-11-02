"""PP-OCRv6 CTC log-posteriors of every Test line image, used by the joint VLM + CTC decoders
(scripts/infer_vlm.py with ctc_fusion > 0). Same model, transform and normalisation as the CTC judge.

Writes <out dir>/ctc_post_test.npz (one (T, C) float16 array of log-probabilities per ID, blank = 0) and
<out dir>/ctc_codec.json (character -> label ids).
Usage: python scripts/dump_ctc.py <out dir>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.ctc import CTCJudge  # noqa: E402
from utils.submission import DATA_DIR  # noqa: E402
from utils.systems import load_config, resolve_path  # noqa: E402

out_dir = Path(sys.argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
cfg = load_config()
judge = CTCJudge(os.environ.get("PPOCR_MODEL", resolve_path(cfg["ctc_judge"])), int(cfg["torch_threads"]))
img_dir = os.environ.get("IMG_DIR", str(DATA_DIR / "images"))
ids = pd.read_csv(DATA_DIR / "Test.csv", encoding="utf-8-sig").ID.tolist()
post = {i: judge.log_posteriors(f"{img_dir}/{i}.jpg").numpy().astype(np.float16) for i in ids}
np.savez_compressed(out_dir / "ctc_post_test.npz", **post)
json.dump({ch: [int(x) for x in v] for ch, v in judge.c2l.items()}, open(out_dir / "ctc_codec.json", "w"))
T = [v.shape[0] for v in post.values()]
print(f"test: {len(post)} lines; frames {min(T)}-{max(T)}; labels {next(iter(post.values())).shape[1]} -> {out_dir}",
      flush=True)
