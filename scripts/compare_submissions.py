"""Compare a produced submission with the submission scored on the leaderboard (sub14_tie_joint_neartie.csv,
public 0.931198, the private-leaderboard submission of the team): identical bytes, or number of differing lines.

Usage: python scripts/compare_submissions.py <produced.csv> <reference.csv>
"""
import hashlib
import sys

import pandas as pd

new, ref = sys.argv[1], sys.argv[2]
md5 = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in (new, ref)]
if md5[0] == md5[1]:
    print(f"IDENTICAL to the scored submission (MD5 {md5[0]})")
else:
    a = pd.read_csv(new, keep_default_na=False).set_index("ID").Target
    b = pd.read_csv(ref, keep_default_na=False).set_index("ID").Target
    diff = int((a.reindex(b.index) != b).sum())
    print(f"differs from the scored submission on {diff} of {len(b)} lines (MD5 {md5[0]} vs {md5[1]})")
