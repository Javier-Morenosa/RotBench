# RotBench — grid evaluation pipeline

Replication and extension of *RotBench* (Niu et al., EACL 2026). The direct
protocol asks a model to name the rotation of one image. The grid protocol shows
four candidate corrections (A/B/C/D) in one composite and asks which panel is
upright; the hidden rotation is recovered with `(-chosen_correction) mod 360`.
The grid is an inference-time visual scaffold: it changes the measured task
without changing the model. The design builds on RotBench's Rotation Grid and
Normalized Rotation Voting; this repository focuses on controlled same-model
measurement, option-bias analysis and reproducibility.

For a didactic walkthrough, see [`paper/PAPER_STORY.md`](paper/PAPER_STORY.md).

## Paper and headline results

The signed manuscript is [`paper/main_final.pdf`](paper/main_final.pdf).
Direct-to-grid accuracy changes are positive in every tested configuration:

| Model / split | Direct | Grid | Paired change |
|---|---:|---:|---:|
| Clef-27B, small, 1x | 48.5% | 90.7% | +42.2 points |
| Clef-27B, small, 2x | 48.5% | 91.5% | +43.0 points |
| Clef-27B, large, 1x | 59.3% | 97.6% | +38.3 points |
| gemma4:31b, small, 1x | 49.5% | 86.8% | +37.3 points |
| qwen2.5vl:7b, small, 1x | 30.5% | 55.2% | +24.7 points |

All intervals are paired image-level bootstrap 95% intervals and exclude zero.
The grid also exposes a model-specific option preference: Qwen selects D in
67.0% of native-resolution grid responses. Four-permutation aggregation reaches
66.5% overall, at four times the query cost; it does not remove the preference.

## Layout

- `Makefile` — test, regenerate figures, and build both paper packages
- `src/rotbench/data` — dataset loading (`tianyin/RotBench`) and angle labels
- `src/rotbench/pipeline` — grid construction, cloud/local clients, full pipeline
- `src/rotbench/evaluation` — accuracy, soft accuracy and calibration metrics
- `experiments/` — one script per condition plus `run_paper.sh`
- `results/` — raw responses and per-condition parquet files used by the paper
- `paper/` — anonymous review source, figures and bibliography
- `paper/arxiv/` — signed arXiv source, metadata and build script
- `paper/submission/` — generated anonymous review package
- `archive/` — superseded runs not used in the paper

## Install

```bash
pip install -e '.[dev,paper]'
pytest -q
```

Cloud experiments need `OLLAMA_API_KEY` in the environment or
`~/.ollama_api_key`. Local qwen experiments need Ollama with `qwen2.5vl:7b`.
Run local vision requests serially (`--workers 1`). Paper builds require
`tectonic` on `PATH`.

## Reproduce

```bash
PYTHON=python bash experiments/run_paper.sh
```

The script runs all conditions, regenerates `results/paper_summary.json` with
20,000 image-level paired-bootstrap draws, and rebuilds the paper figures.
Individual commands can also be copied from `experiments/run_paper.sh`.
For an interrupted Clef 1x4 run, fill only the failed rows with:

```bash
python experiments/exp8b_resume_errors.py \
  results/exp8a_grid1x4_clef_1x_50x4x3.parquet --layout 1x4 --workers 2
```

## Build the paper packages

```bash
# Signed arXiv version: paper/main_final.pdf + paper/arxiv/source.zip
bash paper/arxiv/build.sh

# Anonymous review version: paper/submission/main.pdf + supplementary.zip
bash paper/build_submission.sh
```

The equivalent Makefile targets are `make arxiv` and `make review`. Run
`make verify` for tests, the numerical summary, and both packages. `make
reproduce` reruns the complete experimental pipeline before verification. If
the intended environment is not active, pass it explicitly, for example
`make PY=/path/to/venv/bin/python verify`.

`paper/main.tex` is the anonymous review source. The signed author copy is
`paper/arxiv/main.tex`; `paper/arxiv/build.sh` compiles it and creates the
source archive. The arXiv metadata and endorsement notes live in
`paper/arxiv/` and are not included in the anonymous review package.

## Results

All numbers below come from `results/paper_summary.json`. Each small condition
has 50 images × 4 rotations × 3 runs = 600 queries; each large condition has
300 × 4 × 3 = 3,600. The summary script checks stored correctness against the
saved predictions and refuses to summarize a condition with failed requests.

| Model | Condition | Input | Soft | Overall |
|---|---|---:|---:|---:|
| Clef-27B | direct | 1x | 74.5% | 48.5% |
| Clef-27B | grid 2x2 | 1x | 93.7% | 90.7% |
| Clef-27B | grid 2x2 | 2x | 94.0% | 91.5% |
| Clef-27B | grid 1x4 | 1x | 94.2% | 92.2% |
| Clef-27B (large) | direct | 1x | 84.3% | 59.3% |
| Clef-27B (large) | grid 2x2 | 1x | 98.3% | 97.6% |
| gemma4:31b | direct | 1x | 72.8% | 49.5% |
| gemma4:31b | grid 2x2 | 1x | 90.7% | 86.8% |
| qwen2.5vl:7b | direct | 1x | 55.5% | 30.5% |
| qwen2.5vl:7b | grid 2x2 | 1x | 69.3% | 55.2% |
| qwen2.5vl:7b | grid 2x2 | 2x | 64.5% | 52.3% |
| qwen2.5vl:7b | grid + 4-permutation aggregation | 1x | 76.7% | 66.5% |

Paired image-bootstrap 95% intervals for the main direct-to-grid gains:

- Clef-small, 1x: **+42.2 points** [36.5, 47.8]
- Clef-small, 2x: **+43.0 points** [37.5, 48.5]
- Clef-large, 1x: **+38.3 points** [36.3, 40.4]
- gemma4:31b: **+37.3 points** [29.7, 44.8]
- qwen2.5vl:7b: **+24.7 points** [17.0, 32.2]

The resolution and layout differences are small relative to these gains:
qwen 2x minus 1x is **-2.8** [-8.3, 2.7], Clef 2x minus 1x is **+0.8**
[-0.7, 2.7], and Clef 1x4 minus 2x2 at 1x is **+1.5** [-0.3, 3.8].

### Option bias and aggregation

Qwen chooses D in 67.0% of native-resolution grid responses and 72.5% at 2x.
Across the voting experiment's individual responses, D is chosen 68.5% of the
time: aggregation does not remove the preference. It maps choices back to
correction angles and aggregates them. The four-query ensemble reaches 66.5%,
which is **+12.5 points** [9.7, 15.3] over the mean single-query result from
the same permutations (54.0%), at four times the query cost. Relative to the
separate native-resolution grid run, the difference is +11.3 [6.3, 16.3].

The deterministic tie rule gives 66.5%; smallest/largest/uniform-random tie
alternatives give 65.5%, 65.8%, and 65.9% expected accuracy. Unanimous votes
occur in 95/600 rows (15.8%) from 27 images and are 94/95 correct (98.9%).
This is a selective, in-sample result, not an overall accuracy or a validated
abstention policy.

## Data provenance

The earlier unseeded Clef 1x4 run (89.0%) is archived at
`archive/unseeded/`. The paper uses the seeded 1x4 run at 92.2%, whose mappings
are retained and match the other Clef grid conditions. See
`archive/README.md`.

## License

Code is released under the MIT License. The manuscript is distributed under the
license selected on arXiv.