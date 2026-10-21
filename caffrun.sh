#!/usr/bin/env bash
# Wrapper for long experiments: prevents Mac sleep/screen-lock suspension.
# Usage: ./caffrun.sh python experiments/expX.py --flag value
set -euo pipefail
exec caffeinate -dimsu "$@"
