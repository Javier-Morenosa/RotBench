# RotBench — grid pipeline

Replication + extension of *RotBench* (Niu et al., EACL 2026, arXiv:2508.13968).

Instead of asking the model how many degrees an image has been rotated,
we show it a 2x2 grid with the four candidate corrections (A/B/C/D) and
let it pick the upright one. The hidden rotation is recovered with
`(-chosen_angle) mod 360`.

## Layout

- `src/rotbench/data`      — dataset loading (`tianyin/RotBench`), angle labels
- `src/rotbench/pipeline` — grid builder, cloud decision client, local VLM client, end-to-end pipeline
- `src/rotbench/evaluation` — accuracy / soft accuracy / per-angle / ECE (vs ground truth)
- `experiments/`            — reproducible experiment scripts (direct vs grid, cloud vs local VLM)
- `tests/`                  — smoke tests for geometry, metrics and scoring

## Install

```bash
pip install -e .[dev]
```

`experiments/` scripts that hit Ollama Cloud need `OLLAMA_API_KEY` in the
environment or `~/.ollama_api_key`. The local-VLM experiments need a running
Ollama daemon (`ollama serve`) with `qwen2.5vl:7b` pulled.

## Experiments

```bash
python experiments/exp1_direct_baseline.py --model clef --runs 3 --n-images 50   # cloud, direct 4-way
python experiments/exp2_grid_local_vlm.py --model qwen2.5vl:7b --runs 3 --n-images 50   # local, grid
```

## Results (RotBench-small, 50 imgs × 4 rotations × 3 runs)

| Condition | Model | 0° | 90° | 180° | 270° | Overall | Soft |
|---|---|---|---|---|---|---|---|
| Direct 4-way, 1x | clef (cloud) | 62% | 90% | 38% | 4% | 48.5% | — |
| Grid A/B/C/D, 1x | clef (cloud) | 88% | 90% | 93% | 90% | 90.2% | 92.7% |
| Grid A/B/C/D, 2x | clef (cloud) | 92% | 90% | 93% | 91% | 91.5% | 94.0% |
| Grid A/B/C/D, 1x | qwen2.5vl:7b (local) | 55% | 59% | 57% | 50% | 55.2% | 69.3% |
| Grid A/B/C/D, 2x | qwen2.5vl:7b (local) | 53% | 52% | 57% | 47% | 52.3% | 64.5% |
| Grid 1x + **voting (k=4 permutations)** | qwen2.5vl:7b (local) | 65% | 67% | 71% | 63% | **66.5%** | 76.7% |
| **Direct 4-way, 1x** | qwen2.5vl:7b (local) | 22% | 100% | 0% | 0% | **30.5%** | — |
| Direct 4-way, 1x | gemma4:31b (cloud) | 100% | 23% | 24% | 51% | 49.5% | — |
| Grid A/B/C/D, 1x | gemma4:31b (cloud) | 89% | 86% | 87% | 86% | **86.8%** | — |
| Paper zero-shot | Qwen2.5-VL-7B | 95% | 57% | 3% | 15% | ~42.5% | — |

## Results (RotBench-LARGE, 300 imgs × 4 rotations × 3 runs)

| Condition | Model | 0° | 90° | 180° | 270° | Overall | Soft |
|---|---|---|---|---|---|---|---|
| Direct 4-way, 1x | clef (cloud) | 86% | 97% | 53% | 2% | 59.3% | — |
| Grid A/B/C/D, 1x | clef (cloud) | 98% | 98% | 98% | 97% | **97.6%** | 98.3% |

Δ grid − direct on LARGE: **+38.3 points** (same model, same dataset).

Same model (clef), same dataset, same metric: the A/B/C/D grid reformulation
is **+42 points** over direct angle identification (small) and **+38 points**
on large. The trick transfers to qwen2.5vl-7b but much more weakly (+13
points over the paper's zero-shot).

The upscale hypothesis is **rejected**: doubling input resolution (574 →
1934 native vision tokens) does not lift qwen (55.2% → 52.3%, within noise).
The residual 45-48% error on qwen is not pixel scarcity but a strong
positional bias toward panel D (~70% of picks) that 2x resolution does not
fix. clef shows almost no such bias (its probabilities are near-uniform
across letters) — the clef advantage is architectural (decision-tuned),
not resolution-driven.

**Letter-permutation voting (k=4) cancels most of the positional bias:**
qwen rises from 55.2% (single grid) to **66.5%** when the same query is
scored by majority vote over 4 shuffled letter assignments. The diagnostic
is sharp: when all 4 permutations agree (95 of 600 rows), accuracy reaches
**98.9%**. Remaining errors concentrate in 2-2 ties between the correct
panel and panel D. This is the same "voting" family the RotBench paper
uses to lift weaker models — here shown to specifically cancel a
letter-position prior, not a perceptual deficit.

**Direct-vs-grid transfer, same model, same dataset, same machine:** qwen
2.5-VL-7B run locally without the grid collapses to **30.5%** overall
(0% on 180/270, 22% on 0 — the confusion matrix shows the model defaults
to "90" when uncertain). With the grid it reaches **55.2%**, and with
voting over permutations **66.5%**. The grid reformulation's value for
open VLMs is not incremental — it is the difference between chance-level
and usable.

**The pattern replicates across three independently-trained model families:**
gemma4:31b (cloud, open-weight) shows the same direct → grid jump
(49.5% → 86.8%, +37 points), confirming that the delta is a property of
the task reformulation, not of clef's tuning or architecture.

**Layout is not the mechanism:** clef on a flat 1x4 row layout (same panels,
same letters, same image content per panel, ~582 vision tokens) reaches
**89.0%** — statistically indistinguishable from the 2x2 layout (90.2%).
The gain comes from the multiple-choice formulation over candidate
corrections, not from the 2D arrangement.
