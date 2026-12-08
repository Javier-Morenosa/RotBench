# ARR Submission Metadata
# Paper: Seeing All Options at Once
# Updated: 2026-12-07

## OpenReview Fields

**Title:**
Seeing All Options at Once: Grid Reformulation Reveals and Partially Bypasses Positional Bias in MLLM Rotation Identification

**Abstract:**
Multimodal large language models (MLLMs) often fail to identify image rotation when asked for an angle directly. We study how much measured performance changes when a visual scaffold presents all four candidate rotations in one image and asks for the upright panel. On RotBench-small, this same-model correction grid raises accuracy from 48.5% to 90.7% for Clef-27B, from 49.5% to 86.8% for gemma4:31b, and from 30.5% to 55.2% for qwen2.5vl:7b; Clef-27B rises from 59.3% to 97.6% on RotBench-large. Paired image-level bootstrap intervals exclude zero for every direct-grid comparison. The gain persists under a 1x4 layout and at two input resolutions, although these ablations do not identify the mechanism by themselves. The grid also exposes a strong option bias: qwen2.5vl selects D in 67.0% of native-resolution grid queries. Aggregating four letter-permuted queries reaches 66.5% accuracy, 12.5 points above the mean single-query result from the same permutations, but requires four calls and does not remove the underlying D preference. We relate the correction grid and permutation aggregation to RotBench's Rotation Grid and Normalized Rotation Voting. These are inference-time scaffolds: they improve the rotation-identification task without changing the model, and do not by themselves show improved rotation perception without the scaffold. We report option distributions, paired uncertainty, tie sensitivity, selective results, and inference cost alongside accuracy.

**Keywords:**
multimodal reasoning, vision-language models, spatial reasoning, benchmark evaluation, positional bias, permutation aggregation, visual scaffolding

**TL;DR:**
Inference-time correction grids change measured task accuracy by 24.7-43.0 points and expose a model-specific D preference; these gains do not by themselves show improved rotation perception without the scaffold.

**Paper type:**
Short paper (4 pages of content plus references)

**Primary area:**
Multimodality and Language Grounding to Vision, Robotics and Beyond

**Secondary areas:**
- Resources and Evaluation
- Interpretability and Analysis of Models for NLP

**Files:**
- main.pdf (anonymous review mode with line numbers)
- supplementary.zip (code, data, results and reproduction script)

## Local Checks

- `paper/submission/main.pdf`: anonymous review build, 4 pages plus references
- `paper/main_final.pdf`: signed author copy
- `paper/arxiv/source.zip`: signed arXiv source archive
- `results/paper_summary.json`: every headline number, with paired intervals
- `experiments/run_paper.sh`: end-to-end reproduction commands
- `paper/submission/supplementary.zip`: code, raw responses and results