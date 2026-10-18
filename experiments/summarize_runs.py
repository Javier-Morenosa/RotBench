"""Aggregate experiment parquet files into a paper-style comparison table.

Usage:
    python experiments/summarize_runs.py results/exp1_direct.parquet results/exp2_grid_local.parquet
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import aggregate, load_frames, overall  # noqa: E402

PAPER_QWEN_ZEROSHOT = {"0°": 0.95, "90°": 0.57, "180°": 0.03, "270°": 0.15}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()

    for path in args.paths:
        df = load_frames([path])
        df = df[df["error"].isna()] if "error" in df.columns else df
        print(f"\n=== {path.name} ({len(df)} rows) ===")
        if "pred" in df.columns:  # direct-format runs
            df = df.rename(columns={"pred": "predicted_angle"})
        print(aggregate(df).to_string())
        mean, sd = overall(df)
        print(f"Overall: {mean:.2%} ± {sd:.4f}")

    print("\nPaper reference — Qwen2.5-VL-7B zero-shot (RotBench-small):")
    for angle, acc in PAPER_QWEN_ZEROSHOT.items():
        print(f"  {angle}: {acc:.2f}")


if __name__ == "__main__":
    main()
