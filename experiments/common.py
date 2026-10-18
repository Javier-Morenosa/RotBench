"""Shared helpers for experiment scripts: dataset access and per-angle aggregation."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

# Make src/ importable when running scripts straight from the repo checkout.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from datasets import load_dataset

DEFAULT_SPLIT = "small"
GT_ANGLES = (0, 90, 180, 270)


def get_images(dataset_id: str = "tianyin/RotBench", split: str = DEFAULT_SPLIT, n: int | None = None):
    ds = load_dataset(dataset_id)
    imgs = [ds[split][i] for i in range(len(ds[split]))]
    return imgs if n is None else imgs[:n]


def aggregate(df: pd.DataFrame, gt_col: str = "gt", correct_col: str = "correct") -> pd.DataFrame:
    """Mean accuracy per gt angle, aggregated over runs (paper-style table)."""
    if "run" in df.columns:
        per_run = df.groupby(["run", gt_col])[correct_col].mean().unstack()
        summary = per_run.agg(["mean", "std"]).T
        summary.columns = ["acc", "sd"]
    else:
        summary = df.groupby(gt_col)[correct_col].agg(["mean", "count"])
        summary.columns = ["acc", "n"]
    summary.index = [f"{int(v)}°" for v in summary.index]
    return summary


def overall(df: pd.DataFrame, correct_col: str = "correct", run_col: str = "run") -> tuple[float, float]:
    """Overall accuracy, mean ± sd over runs if `run` is present."""
    if run_col in df.columns:
        per_run = df.groupby(run_col)[correct_col].mean()
        return float(per_run.mean()), float(per_run.std(ddof=1)) if len(per_run) > 1 else 0.0
    return float(df[correct_col].mean()), 0.0


def save(df: pd.DataFrame, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def load_frames(paths: Sequence[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
