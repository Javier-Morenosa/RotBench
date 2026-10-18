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

| Condition | Model | 0° | 90° | 180° | 270° | Overall |
|---|---|---|---|---|---|---|
| Direct 4-way | clef (cloud) | 0.62 | 0.90 | 0.38 | 0.04 | 48.5% |
| Grid A/B/C/D | clef (cloud) | 0.88 | 0.90 | 0.93 | 0.90 | 90.2% |
| Grid A/B/C/D | qwen2.5vl:7b (local) | 0.55 | 0.59 | 0.57 | 0.50 | 55.2% |
| Paper zero-shot | Qwen2.5-VL-7B | 0.95 | 0.57 | 0.03 | 0.15 | ~42.5% |

Same model (clef), same dataset, same metric: the A/B/C/D grid reformulation
is **+42 points** over direct angle identification. On qwen2.5vl:7b — the
same 7B open VLM the paper evaluates — the grid lifts it from ~42.5% to
**55.2% overall** (+13 points) with soft accuracy 69.3%.

The residual 45% error on qwen is not angle confusion but a strong
positional bias: the model picks panel D 402/600 times (67%) regardless of
which panel holds the upright image. clef shows almost no such bias.

