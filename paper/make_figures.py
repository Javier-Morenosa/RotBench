"""Generate the two PDFs referenced by paper/main.tex: grid_example.pdf and letter_bias.pdf."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from datasets import load_dataset
from rotbench.pipeline.grid import build_grid, make_choice_mapping, rotate_image
import random

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

# 1. grid_example.pdf — one real 2x2 grid from RotBench-small
# Fireworks have unambiguous orientation cues; seed 2 puts the 270-degree
# correction (the upright panel for gt=90) in panel C.
ds = load_dataset("tianyin/RotBench", split="small")
img = ds[32]["image"]
rng = random.Random(2)
grid = build_grid(rotate_image(img, 90), make_choice_mapping(rng))
assert grid.mapping.letter_for(270) == "C"
fig, ax = plt.subplots(figsize=(5.2, 5.8))
ax.imshow(grid.image)
ax.axis("off")
fig.savefig(OUT / "grid_example.pdf", bbox_inches="tight", dpi=180)
print("wrote", OUT / "grid_example.pdf")

# 2. letter_bias.pdf — letter-choice distribution per model on 2x2 grid (small)
rows = []
for f, model, col in [
    ("exp3_grid_clef_up2x_50x4x3.parquet", "Clef-27B (2x)", "pred_letter"),
    ("exp7b_grid_gemma31b_50x4x3.parquet", "gemma4:31b (1x)", "pred"),
    ("exp2_grid_qwen25vl_7b_50x4x3.parquet", "qwen2.5vl:7b (1x)", "pred_letter"),
    ("exp2b_grid_qwen25vl_7b_up2x_50x4x3.parquet", "qwen2.5vl:7b (2x)", "pred_letter"),
]:
    df = pd.read_parquet(Path(__file__).resolve().parent.parent / "results" / f)
    df = df[df["error"].isna()] if "error" in df.columns else df
    counts = df[col].value_counts().reindex(["A", "B", "C", "D"]).fillna(0)
    rows.append((model, counts / counts.sum()))

fig, ax = plt.subplots(figsize=(5.2, 2.9))
x = np.arange(4)
width = 0.20
for i, (name, fr) in enumerate(rows):
    ax.bar(x + (i - 1.5) * width, fr.values, width, label=name)
ax.axhline(0.25, color="gray", linestyle="--", linewidth=1)
ax.text(3.4, 0.26, "uniform 25%", fontsize=8, color="gray")
ax.set_xticks(x); ax.set_xticklabels(list("ABCD"))
ax.set_ylabel("fraction of picks")
ax.set_ylim(0, 0.85)
ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "letter_bias.pdf", bbox_inches="tight", dpi=180)
print("wrote", OUT / "letter_bias.pdf")
