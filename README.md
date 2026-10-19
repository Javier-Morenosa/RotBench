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
| Paper zero-shot | Qwen2.5-VL-7B | 95% | 57% | 3% | 15% | ~42.5% | — |

## Results (RotBench-LARGE, 300 imgs × 4 rotations × 3 runs)

| Condition | Model | 0° | 90° | 180° | 270° | Overall | Soft |
|---|---|---|---|---|---|---|---|
| Direct 4-way, 1x | clef (cloud) | 86% | 97% | 53% | 2% | 59.3% | — |
| Grid A/B/C/D, 1x | clef (cloud) | 98% | 98% | 98% | 97% | **97.6%** | 98.3% |

Δ grid − direct on LARGE: **+38.3 points** (same model, same dataset).

