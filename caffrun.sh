# Run this directly in your shell to never lose a long job to Mac sleep again.
# Usage:
#   source caffrun.sh   # then run your long command normally
# or:
#   ./caffrun.sh python experiments/exp.py --flag value
exec caffeinate -dimsu "$@"
