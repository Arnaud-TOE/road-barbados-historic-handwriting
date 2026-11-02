"""Agreement of freshly computed Test predictions with the shipped competition predictions, per recogniser:
share of Test lines with the same top-1 text and with the same whole n-best list (GPU kernels, batch composition
and dtype can change a few beam-search results without changing the method).

Usage: python scripts/compare_predictions.py <new predictions dir> <reference predictions dir>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.systems import load_config, load_system  # noqa: E402

new_dir, ref_dir = sys.argv[1], sys.argv[2]
cfg = load_config()
files = [(m["name"], m["dir"], m["file"]) for m in cfg["members"]]
files += [(d["name"], d["dir"], d["file"]) for d in cfg["near_tie"]["joint_decoders"]]
print(f"{'member':<12} {'lines':>6} {'same top-1':>11} {'same n-best':>12}")
for name, d, f in files:
    a, b = os.path.join(new_dir, d, f), os.path.join(ref_dir, d, f)
    if not (os.path.exists(a) and os.path.exists(b)):
        print(f"{name:<12} missing {'new' if not os.path.exists(a) else 'reference'} file")
        continue
    sa, sb = load_system(a), load_system(b)
    ids = sorted(set(sa) | set(sb))
    top1 = sum(bool(sa.get(i)) and bool(sb.get(i)) and sa[i][0][0] == sb[i][0][0] for i in ids)
    full = sum(sa.get(i) == sb.get(i) for i in ids)
    print(f"{name:<12} {len(ids):>6} {100 * top1 / len(ids):>10.1f}% {100 * full / len(ids):>11.1f}%")
