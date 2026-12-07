# -*- coding: utf-8 -*-
"""Metrics for the RotBench pipeline.

All metrics operate on rows produced by the pipeline (dicts with at least
``gt``, ``pred_letter``, ``mapping``, ...). Soft accuracy groups the four
angles the same way as the RotBench paper: {0, 180} vs {90, 270}.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

ANGLE_GROUPS: dict[int, str] = {
    0: "0/180",
    180: "0/180",
    90: "90/270",
    270: "90/270",
}


def is_correct(row: Mapping) -> bool:
    """Exact accuracy: predicted letter matches the angle applied to the input."""
    return angle_of(row) == row["gt"]


def is_correct_soft(row: Mapping) -> bool:
    """Soft accuracy: both angles belong to the same group ({0,180} or {90,270})."""
    try:
        pred = angle_of(row)
    except (KeyError, ValueError):
        return False
    return ANGLE_GROUPS[pred] == ANGLE_GROUPS[row["gt"]]


def angle_of(row: Mapping) -> int:
    """Ground-truth-free angle implied by the model's chosen letter.

    ``row["pred_letter"]`` is the letter the model chose and
    ``row["mapping"]`` the letter->angle assignment used in the grid.
    """
    return int(row["mapping"][row["pred_letter"]])


def accuracy_per_angle(rows: Sequence[Mapping]) -> dict[int, float]:
    """Exact accuracy grouped by ground-truth angle."""
    totals: dict[int, int] = {}
    hits: dict[int, int] = {}
    for row in rows:
        gt = int(row["gt"])
        totals[gt] = totals.get(gt, 0) + 1
        hits[gt] = hits.get(gt, 0) + int(is_correct(row))
    return {gt: hits.get(gt, 0) / n for gt, n in sorted(totals.items())}


def overall_accuracy(rows: Sequence[Mapping]) -> float:
    """Mean exact accuracy."""
    if not rows:
        return 0.0
    return sum(int(is_correct(row)) for row in rows) / len(rows)


def soft_accuracy(rows: Sequence[Mapping]) -> float:
    """Mean soft accuracy over the {0, 180} and {90, 270} angle groups."""
    if not rows:
        return 0.0
    return sum(int(is_correct_soft(row)) for row in rows) / len(rows)


def majority_vote(votes: Mapping[int, int]) -> int | None:
    """Return the modal angle, preserving the insertion order on ties.

    Vote mappings are built in a fixed permutation order.  Keeping the first
    angle that reaches the modal count makes ties deterministic without using
    ground truth; callers should document this rule when reporting results.
    """
    if not votes:
        return None
    return max(votes, key=lambda angle: votes[angle])


def expected_calibration_error(
    probabilities: Sequence[Mapping],
    hits: Sequence[int | bool],
    n_bins: int = 10,
) -> float:
    """ECE from per-option ``probabilities`` against ground-truth correctness.

    Parameters
    ----------
    probabilities:
        For each example, a mapping option -> probability. The confidence is
        the top probability.
    hits:
        For each example, 1/True if the model's chosen option was actually
        correct *against the ground truth*, 0/False otherwise. This is what
        makes the ECE a real calibration metric: confidence vs empirical
        accuracy per bin, not self-consistency of the argmax.
    """
    if len(probabilities) != len(hits) or not probabilities:
        raise ValueError("probabilities and hits must be non-empty and aligned")

    confidence_bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for probs, hit in zip(probabilities, hits, strict=True):
        if not probs:
            continue
        confidence = max(float(v) for v in probs.values())
        index = min(n_bins - 1, math.floor(confidence * n_bins))
        confidence_bins[index].append((confidence, int(bool(hit))))

    total = sum(len(bucket) for bucket in confidence_bins)
    if total == 0:
        return 0.0
    ece = 0.0
    for bucket in confidence_bins:
        if not bucket:
            continue
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        mean_acc = sum(h for _, h in bucket) / len(bucket)
        ece += (len(bucket) / total) * abs(mean_acc - mean_conf)
    return float(ece)