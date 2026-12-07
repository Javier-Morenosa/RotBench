"""Regenerate every headline number in the paper from the saved result files.

The image is the independent sampling unit: repeated rotations and runs of the
same image are averaged before the paired bootstrap.  No notebook state or
network access is required.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from rotbench.evaluation.metrics import ANGLE_GROUPS, majority_vote

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

CONDITIONS = {
    "clef_direct": ("exp1_direct_clef_50x4x3.parquet", "direct"),
    "clef_grid_1x": ("exp3a_grid_clef_1x_50x4x3.parquet", "grid"),
    "clef_grid_2x": ("exp3_grid_clef_up2x_50x4x3.parquet", "grid"),
    "clef_grid_1x4": ("exp8a_grid1x4_clef_1x_50x4x3.parquet", "grid"),
    "clef_large_direct": ("exp5a_direct_clef_large_300x4x3.parquet", "direct"),
    "clef_large_grid": ("exp5b_grid_clef_large_300x4x3.parquet", "grid"),
    "qwen_direct": ("exp6_direct_qwen_local_50x4x3.parquet", "direct"),
    "qwen_grid_1x": ("exp2_grid_qwen25vl_7b_50x4x3.parquet", "grid"),
    "qwen_grid_2x": ("exp2b_grid_qwen25vl_7b_up2x_50x4x3.parquet", "grid"),
    "qwen_vote": ("exp4_grid_qwen_voting_50x4x3x4.parquet", "vote"),
    "gemma_direct": ("exp7a_direct_gemma31b_50x4x3.parquet", "direct"),
    "gemma_grid_1x": ("exp7b_grid_gemma31b_50x4x3.parquet", "grid"),
}

DELTAS = [
    ("clef_grid_1x", "clef_direct", "clef small: grid 1x - direct"),
    ("clef_grid_2x", "clef_direct", "clef small: grid 2x - direct"),
    ("clef_large_grid", "clef_large_direct", "clef large: grid - direct"),
    ("qwen_grid_1x", "qwen_direct", "qwen: grid - direct"),
    ("gemma_grid_1x", "gemma_direct", "gemma: grid - direct"),
    ("qwen_grid_2x", "qwen_grid_1x", "qwen: grid 2x - grid 1x"),
    ("clef_grid_1x4", "clef_grid_1x", "clef: 1x4 - 2x2 at 1x"),
    ("clef_grid_2x", "clef_grid_1x", "clef: 2x2 at 2x - 2x2 at 1x"),
    ("qwen_vote", "qwen_grid_1x", "qwen: 4-perm ensemble - grid 1x"),
]


def expected_angle(gt: pd.Series, kind: str) -> np.ndarray:
    gt = gt.astype(int).to_numpy()
    return gt if kind == "direct" else (360 - gt) % 360


def predicted_angles(df: pd.DataFrame) -> np.ndarray:
    if "mapping" in df and "pred_letter" in df:
        return np.array([
            row.mapping[row.pred_letter] if row.pred_letter in row.mapping else -1
            for row in df.itertuples()
        ])
    if "predicted_angle" in df:
        return df["predicted_angle"].fillna(-1).astype(int).to_numpy()
    return df["pred"].fillna(-1).astype(int).to_numpy()


def load_conditions() -> tuple[dict[str, pd.DataFrame], dict]:
    frames: dict[str, pd.DataFrame] = {}
    summary: dict[str, dict] = {}
    for name, (filename, kind) in CONDITIONS.items():
        df = pd.read_parquet(RESULTS / filename)
        expected = expected_angle(df["gt"], kind)
        predicted = predicted_angles(df)
        verified = predicted == expected
        if not np.array_equal(verified, df["correct"].astype(bool).to_numpy()):
            raise AssertionError(f"stored correctness disagrees with raw columns: {name}")
        if "error" in df:
            api_errors = int(df["error"].notna().sum())
        elif "n_errors" in df:
            api_errors = int(df["n_errors"].sum())
        else:
            api_errors = 0
        if api_errors:
            raise AssertionError(f"{name} still has {api_errors} failed requests")
        df = df.copy()
        df["_verified_correct"] = verified
        df["_kind"] = kind
        frames[name] = df

        per_run = df.groupby("run")["_verified_correct"].mean()
        per_angle = df.groupby("gt")["_verified_correct"].mean()
        if "correct_soft" in df:
            soft = float(df["correct_soft"].mean())
        else:
            pred_group = pd.Series(predicted).map(ANGLE_GROUPS)
            gt_group = df["gt"].astype(int).map(ANGLE_GROUPS)
            soft = float((pred_group.to_numpy() == gt_group.to_numpy()).mean())
        letters = None
        letter_col = "pred_letter" if "pred_letter" in df else ("pred" if kind == "grid" else None)
        if letter_col:
            counts = df[letter_col].value_counts(normalize=True)
            letters = {letter: float(counts.get(letter, 0.0)) for letter in "ABCD"}
        summary[name] = {
            "file": filename,
            "kind": kind,
            "queries": int(len(df)),
            "images": int(df["image_name"].nunique()),
            "api_errors": api_errors,
            "accuracy": float(verified.mean()),
            "soft_accuracy": soft,
            "per_angle": {str(int(k)): float(v) for k, v in per_angle.items()},
            "run_mean": float(per_run.mean()),
            "run_sd": float(per_run.std(ddof=1)),
            "letter_distribution": letters,
        }
    return frames, summary


def cell_means(df: pd.DataFrame, value: str = "_verified_correct") -> pd.DataFrame:
    return df.groupby(["image_name", "gt"], as_index=False)[value].mean()


def paired_bootstrap(
    left: pd.DataFrame,
    right: pd.DataFrame,
    seed: int,
    n_boot: int,
    value: str = "_verified_correct",
) -> dict:
    a = cell_means(left, value).rename(columns={value: "a"})
    b = cell_means(right, value).rename(columns={value: "b"})
    merged = a.merge(b, on=["image_name", "gt"], validate="one_to_one")
    merged["delta"] = merged["a"] - merged["b"]
    images = merged["image_name"].unique()
    by_image = {name: group["delta"].to_numpy() for name, group in merged.groupby("image_name")}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(images, size=len(images), replace=True)
        draws[i] = np.concatenate([by_image[name] for name in sampled]).mean()
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "delta": float(merged["delta"].mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "images": int(len(images)),
        "cells": int(len(merged)),
    }


def vote_analysis(frames: dict[str, pd.DataFrame], seed: int, n_boot: int) -> dict:
    raw = pd.read_parquet(RESULTS / "exp4_grid_qwen_voting_50x4x3x4_raw.parquet")
    if raw["error"].notna().any():
        raise AssertionError("raw voting responses contain failed requests")
    raw = raw.sort_values(["run", "image_name", "gt", "perm_idx"]).reset_index(drop=True)
    expected_raw = (360 - raw["gt"].astype(int)) % 360
    raw["_verified_correct"] = [
        row.mapping.get(row.letter, -1) == expected
        for row, expected in zip(raw.itertuples(), expected_raw)
    ]
    rows = []
    for key, group in raw.groupby(["run", "image_name", "gt"], sort=False):
        votes: Counter = Counter()
        for row in group.itertuples():
            if row.letter in row.mapping:
                votes[int(row.mapping[row.letter])] += 1
        top_count = max(votes.values())
        tied = [angle for angle, count in votes.items() if count == top_count]
        expected = (360 - int(key[2])) % 360
        rows.append({
            "run": key[0],
            "image_name": key[1],
            "gt": key[2],
            "first": majority_vote(votes),
            "smallest": min(tied),
            "largest": max(tied),
            "random_tie_expected_accuracy": np.mean([angle == expected for angle in tied]),
            "expected": expected,
            "pattern": "-".join(str(v) for v in sorted(votes.values(), reverse=True)),
            "votes": dict(votes),
        })
    ensembles = pd.DataFrame(rows)
    saved = frames["qwen_vote"]
    merged = saved.merge(
        ensembles,
        on=["run", "image_name", "gt"],
        validate="one_to_one",
    )
    if not np.array_equal(
        merged["predicted_angle"].astype(int).to_numpy(),
        merged["first"].astype(int).to_numpy(),
    ):
        raise AssertionError("saved voting result does not match deterministic aggregation")

    patterns = []
    for pattern, group in merged.groupby("pattern"):
        patterns.append({
            "pattern": pattern,
            "n": int(len(group)),
            "images": int(group["image_name"].nunique()),
            "fraction": float(len(group) / len(merged)),
            "accuracy": float(group["correct"].mean()),
        })
    patterns.sort(key=lambda row: row["pattern"], reverse=True)

    single = raw.groupby(["image_name", "gt"], as_index=False)["_verified_correct"].mean()
    single = single.rename(columns={"_verified_correct": "single"})
    ensemble = ensembles.assign(correct=(ensembles["first"] == ensembles["expected"]).astype(float))
    ensemble = ensemble.groupby(["image_name", "gt"], as_index=False)["correct"].mean()
    paired = single.merge(ensemble, on=["image_name", "gt"])
    paired["delta"] = paired["correct"] - paired["single"]
    rng = np.random.default_rng(seed + 1)
    images = paired["image_name"].unique()
    by_image = {name: group["delta"].to_numpy() for name, group in paired.groupby("image_name")}
    draws = np.empty(n_boot)
    for i in range(n_boot):
        sampled = rng.choice(images, size=len(images), replace=True)
        draws[i] = np.concatenate([by_image[name] for name in sampled]).mean()
    low, high = np.quantile(draws, [0.025, 0.975])

    return {
        "raw_queries": int(len(raw)),
        "single_query_accuracy": float(raw["_verified_correct"].mean()),
        "single_query_d_fraction": float((raw["letter"] == "D").mean()),
        "single_accuracy_by_permutation": {
            str(int(k)): float(v) for k, v in raw.groupby("perm_idx")["_verified_correct"].mean().items()
        },
        "ensemble_accuracy": float(saved["correct"].mean()),
        "ensemble_minus_single": {
            "delta": float(paired["delta"].mean()),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "images": int(len(images)),
        },
        "vote_patterns": patterns,
        "tie_sensitivity": {
            "first_modal_angle": float((merged["first"] == merged["expected"]).mean()),
            "smallest_modal_angle": float((merged["smallest"] == merged["expected"]).mean()),
            "largest_modal_angle": float((merged["largest"] == merged["expected"]).mean()),
            "uniform_random_tie_expectation": float(merged["random_tie_expected_accuracy"].mean()),
        },
        "unanimous_n": int((merged["pattern"] == "4").sum()),
        "unanimous_accuracy": float(merged.loc[merged["pattern"] == "4", "correct"].mean()),
        "no_agreement_n": int((merged["pattern"] == "1-1-1-1").sum()),
        "no_agreement_accuracy": float(merged.loc[merged["pattern"] == "1-1-1-1", "correct"].mean()),
        "accuracy_excluding_no_agreement": float(
            merged.loc[merged["pattern"] != "1-1-1-1", "correct"].mean()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS / "paper_summary.json")
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20_261_207)
    args = parser.parse_args()

    frames, conditions = load_conditions()
    deltas = {}
    for left, right, label in DELTAS:
        deltas[label] = paired_bootstrap(frames[left], frames[right], args.seed, args.bootstrap)
    report = {
        "protocol": {
            "independent_unit": "image",
            "paired_bootstrap_resamples": args.bootstrap,
            "bootstrap_seed": args.seed,
            "interval": "percentile 95%",
        },
        "conditions": conditions,
        "paired_deltas": deltas,
        "voting": vote_analysis(frames, args.seed, args.bootstrap),
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    for name, values in conditions.items():
        print(f"{name:20s} {values['accuracy'] * 100:6.2f}%  "
              f"soft={values['soft_accuracy'] * 100:6.2f}%  "
              f"run_sd={values['run_sd'] * 100:.2f}")
    print("\nPaired deltas (percentage points, image-bootstrap 95% CI):")
    for label, values in deltas.items():
        print(f"{label:38s} {values['delta'] * 100:+6.2f} "
              f"[{values['ci95_low'] * 100:+6.2f}, {values['ci95_high'] * 100:+6.2f}]")
    voting = report["voting"]
    print(f"\nVoting: single={voting['single_query_accuracy'] * 100:.2f}% "
          f"ensemble={voting['ensemble_accuracy'] * 100:.2f}% "
          f"unanimous={voting['unanimous_accuracy'] * 100:.2f}% "
          f"(n={voting['unanimous_n']})")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()