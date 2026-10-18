# -*- coding: utf-8 -*-
"""Constants and utilities for rotation angles."""

from __future__ import annotations

from enum import Enum

LABELS: tuple[str, ...] = ("0", "90", "180", "270")


class Angles(str, Enum):
    """Canonical rotation labels used by the benchmark."""

    DEG_0 = "0"
    R90 = "90"
    R180 = "180"
    R270 = "270"


def angle_to_label(angle: int) -> str:
    """Normalize an angle (positive or negative) to the canonical label "0"|"90"|"180"|"270"."""
    normalized = int(angle) % 360
    if normalized in (0, 90, 180, 270):
        return str(normalized)
    raise ValueError(f"Unsupported angle: {angle} (expected a multiple of 90)")


def label_to_angle(label: str) -> int:
    """Convert a canonical label to an integer angle in degrees."""
    try:
        return int(label)
    except (ValueError, TypeError) as exc:  # pragma: no cover - trivial
        raise ValueError(f"Invalid label: {label!r}") from exc