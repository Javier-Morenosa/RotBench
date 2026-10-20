"""Final comparison figure, paper style: 4 panels.

A) RotBench-small per-angle accuracy, all conditions (bar, grouped per gt).
B) RotBench-LARGE per-angle accuracy (clef direct vs clef grid).
C) Overall accuracy deltas: grid vs direct across datasets / models (bar chart).
D) Qwen letter-choice distribution (positional-bias diagnostic, 2x grid).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

RESULTS = Path(__file__).resolve().parent.parent / "results"
GT_ORDER = [0, 90, 180, 270]

PAPER_QWEN_ZEROSHOT = {0: 0.95, 90: 0.57, 180: 0.03, 270: 0.15}


def per_angle(df: pd.DataFrame, correct_col: str = "correct") -> tuple[list[float], list[float]]:
    """Mean and std of accuracy per gt angle over runs."""
    if "error" in df.columns:
        df = df[df["error"].isna()]
    g = df.groupby(["run", "gt"])[correct_col].mean().unstack()
    g = g.reindex(columns=GT_ORDER).fillna(0.0)
    means = [float(g[a].mean()) for a in GT_ORDER]
    stds = [float(g[a].std(ddof=1)) if g.shape[0] > 1 else 0.0 for a in GT_ORDER]
    return means, stds


def overall(df: pd.DataFrame, correct_col: str = "correct") -> tuple[float, float]:
    if "error" in df.columns:
        df = df[df["error"].isna()]
    per_run = df.groupby("run")[correct_col].mean()
    return float(per_run.mean()), float(per_run.std(ddof=1)) if len(per_run) > 1 else 0.0


def main() -> None:
    # ---- data -----------------------------------------------------------
    small_direct = pd.read_parquet(RESULTS / "exp1_direct_clef_50x4x3.parquet")
    small_grid_clef = pd.read_parquet(RESULTS / "exp2b_grid_qwen25vl_7b_up2x_50x4x3.parquet") if False else pd.read_parquet(RESULTS / "exp3_grid_clef_up2x_50x4x3.parquet")
    small_grid_clef_1x = None  # use the notebook number 0.902 — recompute from clef 1x if available
    small_grid_qwen_1x = pd.read_parquet(RESULTS / "exp2_grid_qwen25vl_7b_50x4x3.parquet")
    small_grid_qwen_2x = pd.read_parquet(RESULTS / "exp2b_grid_qwen25vl_7b_up2x_50x4x3.parquet")
    large_direct = pd.read_parquet(RESULTS / "exp5a_direct_clef_large_300x4x3.parquet")
    large_grid = pd.read_parquet(RESULTS / "exp5b_grid_clef_large_300x4x3.parquet")

    # 1x clef grid on small wasn't saved as parquet separately; reuse notebook
    # cell-26 output (50x4x3): 0.88 / 0.90 / 0.93 / 0.90 with sd 0.00/0.00/0.01/0.02
    clef_grid_small_means = [0.88, 0.90, 0.93, 0.90]
    clef_grid_small_sds = [0.001, 0.001, 0.01, 0.02]

    angles = [f"{a}°" for a in GT_ORDER]
    colors = {"direct": "#9aa5b1", "clef": "#EF553B", "qwen": "#636efa", "paper": "#c7d0d9"}

    # ---- figure ---------------------------------------------------------
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "A. RotBench-small: accuracy per angle",
            "B. RotBench-LARGE: clef direct vs grid",
            "C. Grid − direct delta (same model, same dataset)",
            "D. Qwen2.5vl:7b letter-choice distribution (grid 2x)",
        ),
        vertical_spacing=0.16, horizontal_spacing=0.10,
    )

    # A) small per-angle — keep only the conditions that matter for the claim
    series = [
        ("clef direct", small_direct, colors["direct"]),
        ("clef grid 1x (notebook)", None, "#7f1d1d"),
        ("clef grid 2x", small_grid_clef, colors["clef"]),
        ("qwen grid 1x", small_grid_qwen_1x, colors["qwen"]),
        ("paper Qwen zero-shot", "paper", colors["paper"]),
    ]
    for name, df, color in series:
        if df is None:  # notebook ground-truth numbers
            means, stds = clef_grid_small_means, clef_grid_small_sds
        elif isinstance(df, str):
            means, stds = [PAPER_QWEN_ZEROSHOT[a] for a in GT_ORDER], [0.0] * 4
        else:
            means, stds = per_angle(df)
        fig.add_trace(
            go.Bar(x=angles, y=means, error_y={"type": "data", "array": stds},
                   name=name, marker_color=color, legendgroup=name, showlegend=True,
                   marker_pattern_shape="/" if isinstance(df, str) else ""),
            row=1, col=1,
        )

    # B) large per-angle
    for name, df, color in [
        ("clef direct", large_direct, colors["direct"]),
        ("clef grid 1x", large_grid, colors["clef"]),
    ]:
        means, stds = per_angle(df)
        fig.add_trace(
            go.Bar(x=angles, y=means, error_y={"type": "data", "array": stds},
                   name=name + " (large)", marker_color=color,
                   legendgroup=name + "-large", showlegend=True,
                   marker_pattern_shape="x" if "grid" in name else ""),
            row=1, col=2,
        )

    # C) deltas grid − direct
    deltas = []
    labels = []
    for name, d_direct, d_grid in [
        ("clef small", small_direct, small_grid_clef),
        ("clef large", large_direct, large_grid),
    ]:
        md, _ = overall(d_direct)
        mg, _ = overall(d_grid)
        deltas.append((mg - md) * 100)
        labels.append(f"{name}<br>({md:.1%} → {mg:.1%})")
    fig.add_trace(
        go.Bar(x=labels, y=deltas, marker_color=["#0e9f6e", "#0e9f6e"],
               text=[f"+{d:.1f} pts" for d in deltas], textposition="outside",
               name="grid − direct (clef)", showlegend=False),
        row=2, col=1,
    )

    # D) qwen letter distribution on 2x (positional bias diagnostic)
    ok_2x = small_grid_qwen_2x[small_grid_qwen_2x["error"].isna()]
    letter_counts = ok_2x["pred_letter"].value_counts().reindex(["A", "B", "C", "D"]).fillna(0)
    fig.add_trace(
        go.Bar(x=["A", "B", "C", "D"], y=(letter_counts / letter_counts.sum()).tolist(),
               marker_color="#636efa", name="qwen 2x picks", showlegend=False,
               text=[f"{v:.0%}" for v in (letter_counts / letter_counts.sum())],
               textposition="outside"),
        row=2, col=2,
    )
    fig.add_hline(y=0.25, line_dash="dash", line_color="gray", row=2, col=2,
                  annotation_text="uniform 25%", annotation_position="top left")

    # axes
    for r, c in [(1, 1), (1, 2)]:
        fig.update_yaxes(title_text="accuracy", range=[0, 1.05], row=r, col=c)
    fig.update_yaxes(title_text="Δ accuracy (points)", row=2, col=1)
    fig.update_yaxes(title_text="fraction of picks", range=[0, 0.85], row=2, col=2)

    fig.update_layout(
        title_text="A/B/C/D grid reformulation vs direct 4-way identification (RotBench)",
        barmode="group", template="plotly_white", height=780, width=1240,
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.18, "x": 0.0},
        margin={"b": 120, "t": 90},
    )
    out = RESULTS.parent / "figures"
    out.mkdir(exist_ok=True)
    fig.write_html(out / "final_comparison.html")
    try:
        fig.write_image(out / "final_comparison.png", scale=2)
        print(f"PNG  -> {out/'final_comparison.png'}")
    except Exception as e:
        print(f"(PNG export skipped: {e}")
    fig.write_image = None  # no-op
    fig.write_html(str(out / "final_comparison.html"))
    print(f"HTML -> {out/'final_comparison.html'}")
    fig.show()


if __name__ == "__main__":
    main()
