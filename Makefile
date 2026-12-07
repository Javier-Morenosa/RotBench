PY ?= python

.PHONY: test summary figures arxiv review verify reproduce

test:
	$(PY) -m pytest -q

summary:
	$(PY) experiments/summarize_paper.py --bootstrap 20000

figures:
	$(PY) paper/make_figures.py
	$(PY) paper/make_methodology_figure.py

arxiv: figures
	bash paper/arxiv/build.sh

review: figures
	bash paper/build_submission.sh

verify: test summary arxiv review

reproduce:
	PYTHON=$(PY) bash experiments/run_paper.sh
	$(MAKE) verify