#!/usr/bin/env bash
# Builds the ARR/anonymous submission package:
#   paper/submission/main.pdf + paper/submission/supplementary.zip
# Everything anonymized: audits author traces, excludes caches and notebook.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=paper/submission
rm -rf "$OUT"
mkdir -p "$OUT"

# --- anonymity audit before packaging ---
if grep -RInE "javier|morenosa|javiersanchezmoreno2" --include='*.py' --include='*.md' --include='*.tex' src experiments paper/main.tex README.md 2>/dev/null | grep -v "Binary"; then
  echo "FAIL: author traces found — fix before packaging" >&2
  exit 1
fi
echo "anonymity audit: clean"

# --- compile fresh PDF ---
(cd paper && tectonic main.tex >/dev/null 2>&1)
cp paper/main.pdf "$OUT/main.pdf"

# --- supplementary: code + data + results (no notebook, no caches) ---
SUP_DIR=$(mktemp -d)
rsync -a \
  --exclude '__pycache__' --exclude '*.pyc' --exclude '.git' \
  --exclude 'explore_labels.ipynb' \
  --exclude 'exp4_grid_qwen_voting_50x4x3x4.raw_partial.parquet' \
  src experiments results tests caffrun.sh README.md pyproject.toml "$SUP_DIR"/

rm -rf "$OUT/supplementary.zip"
(cd "$SUP_DIR" && zip -qr "$OLDPWD/$OUT/supplementary.zip" .)
rm -rf "$SUP_DIR"

echo "--- packaged:"
ls -la "$OUT"