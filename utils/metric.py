"""Local reproduction of the leaderboard metric.

score = 1 - 0.5 * (mean_word_edits / 12 + mean_char_edits / 55)

Edits are absolute Levenshtein distances per line (not rates), so long lines weigh more.
Formula reconstructed on the challenge forum (threads 33847, 34861); reported to match the
leaderboard to ~1e-9.
"""
from __future__ import annotations

from typing import Sequence

from rapidfuzz.distance import Levenshtein

WORD_NORM = 12.0
CHAR_NORM = 55.0


def _clean(x) -> str:
    # NaN / None predictions are scored as empty strings (i.e. fully wrong).
    if x is None or (isinstance(x, float) and x != x):
        return ""
    return str(x)


def word_edits(ref: str, pred: str) -> int:
    return Levenshtein.distance(_clean(ref).split(), _clean(pred).split())


def char_edits(ref: str, pred: str) -> int:
    return Levenshtein.distance(_clean(ref), _clean(pred))


def line_cost(ref: str, pred: str) -> float:
    """Per-line loss; score = 1 - 0.5 * mean(line_cost). Used for MBR and GRPO rewards."""
    return word_edits(ref, pred) / WORD_NORM + char_edits(ref, pred) / CHAR_NORM


def score(refs: Sequence[str], preds: Sequence[str]) -> dict:
    if len(refs) != len(preds):
        raise ValueError(f"length mismatch: {len(refs)} refs vs {len(preds)} preds")
    if not refs:
        raise ValueError("empty input")
    n = len(refs)
    we = sum(word_edits(r, p) for r, p in zip(refs, preds)) / n
    ce = sum(char_edits(r, p) for r, p in zip(refs, preds)) / n
    return {
        "wer_weighted": we,
        "cer_weighted": ce,
        "score": 1.0 - 0.5 * (we / WORD_NORM + ce / CHAR_NORM),
        "n": n,
    }


if __name__ == "__main__":
    # Sanity checks
    assert score(["a b c"], ["a b c"])["score"] == 1.0
    r = score(["the cat sat"], ["the bat sat"])
    assert r["wer_weighted"] == 1 and r["cer_weighted"] == 1
    assert abs(r["score"] - (1 - 0.5 * (1 / 12 + 1 / 55))) < 1e-12
    # Empty / NaN predictions are fully wrong
    r = score(["abc def"], [float("nan")])
    assert r["wer_weighted"] == 2 and r["cer_weighted"] == 7
    # Whitespace: extra spaces cost chars but not words
    r = score(["a b"], ["a  b"])
    assert r["wer_weighted"] == 0 and r["cer_weighted"] == 1
    print("metric.py: all sanity checks passed")
