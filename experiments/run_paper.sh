#!/usr/bin/env bash
# Reproduce the conditions used in paper/main.tex, then regenerate the summary
# and figures.  Cloud experiments need OLLAMA_API_KEY or ~/.ollama_api_key.
# Local qwen experiments require Ollama with qwen2.5vl:7b and must run serially.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}

# Clef, RotBench-small
$PY experiments/exp1_direct_baseline.py --split small --n-images 50 --runs 3 \
  --workers 2 --out results/exp1_direct_clef_50x4x3.parquet
$PY experiments/exp3_grid_clef_upscale.py --upscale 1.0 --runs 3 --n-images 50 \
  --workers 2 --out results/exp3a_grid_clef_1x_50x4x3.parquet
$PY experiments/exp3_grid_clef_upscale.py --upscale 2.0 --runs 3 --n-images 50 \
  --workers 2 --out results/exp3_grid_clef_up2x_50x4x3.parquet
$PY experiments/exp8_layout_ablation.py --layout 1x4 --runs 3 --n-images 50 \
  --workers 2 --out results/exp8a_grid1x4_clef_1x_50x4x3.parquet

# Clef, RotBench-large
$PY experiments/exp1_direct_baseline.py --split large --n-images 300 --runs 3 \
  --workers 2 --out results/exp5a_direct_clef_large_300x4x3.parquet
$PY experiments/exp3_grid_clef_upscale.py --split large --upscale 1.0 \
  --runs 3 --n-images 300 --workers 2 \
  --out results/exp5b_grid_clef_large_300x4x3.parquet

# Gemma, cloud chat API (serial/small worker count avoids provider throttling)
$PY experiments/exp7_gptoss.py --model gemma4:31b --mode direct --runs 3 \
  --n-images 50 --workers 2 --out results/exp7a_direct_gemma31b_50x4x3.parquet
$PY experiments/exp7_gptoss.py --model gemma4:31b --mode grid --runs 3 \
  --n-images 50 --workers 2 --out results/exp7b_grid_gemma31b_50x4x3.parquet

# Qwen, local Ollama; workers=1 avoids the local vision-server deadlock.
$PY experiments/exp6_direct_qwen_local.py --runs 3 --n-images 50 --workers 1 \
  --out results/exp6_direct_qwen_local_50x4x3.parquet
$PY experiments/exp2_grid_local_vlm.py --upscale 1.0 --runs 3 --n-images 50 \
  --workers 1 --out results/exp2_grid_qwen25vl_7b_50x4x3.parquet
$PY experiments/exp2_grid_local_vlm.py --upscale 2.0 --runs 3 --n-images 50 \
  --workers 1 --out results/exp2b_grid_qwen25vl_7b_up2x_50x4x3.parquet
$PY experiments/exp4_grid_voting.py --runs 3 --n-images 50 --k 4 --workers 1 \
  --out results/exp4_grid_qwen_voting_50x4x3x4.parquet
# Deterministic re-aggregation/resume from the raw voting responses.
$PY experiments/exp4b_resume_voting.py \
  --raw-path results/exp4_grid_qwen_voting_50x4x3x4_raw.parquet \
  --out results/exp4_grid_qwen_voting_50x4x3x4_raw.parquet

$PY experiments/summarize_paper.py --bootstrap 20000
$PY paper/make_figures.py
$PY paper/make_methodology_figure.py