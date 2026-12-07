#!/usr/bin/env bash
# Build the anonymous ARR package:
#   paper/submission/main.pdf + paper/submission/supplementary.zip
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=paper/submission
rm -rf "$OUT"
mkdir -p "$OUT"

# --- anonymity audit for the review sources only ---
if grep -RInE "javier|morenosa|javiersanchezmoreno2" \
  --include='*.py' --include='*.md' --include='*.tex' --include='*.sh' \
  --exclude='build_submission.sh' \
  src experiments paper/main.tex paper/references.bib \
  paper/make_figures.py paper/make_methodology_figure.py \
  paper/ARR_SUBMISSION.md README.md 2>/dev/null | grep -v "Binary"; then
  echo "FAIL: author traces found — fix before packaging" >&2
  exit 1
fi
echo "anonymity audit: clean"

# --- review PDF (line numbers) ---
(cd paper && tectonic main.tex >/dev/null 2>&1)
cp paper/main.pdf "$OUT/main.pdf"

# --- supplementary: source, reproduction script, responses and results ---
SUP_DIR=$(mktemp -d)
rsync -a \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' \
  --exclude 'explore_labels.ipynb' \
  --exclude 'exp4_grid_qwen_voting_50x4x3x4.raw_partial.parquet' \
  src experiments results tests paper/figures \
  paper/main.tex paper/references.bib paper/acl.sty paper/acl_natbib.bst \
  paper/make_figures.py paper/make_methodology_figure.py \
  README.md pyproject.toml "$SUP_DIR"/

rm -rf "$OUT/supplementary.zip"
(cd "$SUP_DIR" && zip -qr "$OLDPWD/$OUT/supplementary.zip" .)
rm -rf "$SUP_DIR"

echo "--- packaged:"
ls -la "$OUT"