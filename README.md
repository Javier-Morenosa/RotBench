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
