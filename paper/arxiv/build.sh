#!/usr/bin/env bash
# Build the signed arXiv PDF and a self-contained LaTeX source archive.
set -euo pipefail
cd "$(dirname "$0")"

tectonic -k main.tex >/dev/null 2>&1
cp main.pdf ../main_final.pdf
rm -f main.aux main.out source.zip

zip -q source.zip \
  main.tex main.bbl references.bib acl.sty acl_natbib.bst \
  figures/grid_example.pdf figures/methodology.pdf figures/letter_bias.pdf

echo "signed PDF: paper/main_final.pdf"
echo "arXiv source: paper/arxiv/source.zip"