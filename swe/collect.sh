#!/bin/bash
# Runs inside the instance container after the agent exits (piped to `bash -s`); prints the model patch.
# Everything the agent changed relative to the baseline, new files included, minus interpreter and tool
# droppings and binary files (a binary hunk cannot be applied by the scoring harness).
set -u
cd /testbed
base=$(cat /tmp/swe-baseline)
git add -A -- . ':(exclude).omp*' ':(exclude)*__pycache__*' ':(exclude)*.pyc' ':(exclude).pytest_cache*' ':(exclude)*.egg-info*' ':(exclude).hypothesis*' >/dev/null 2>&1
git diff --cached --numstat -z "$base" | tr '\0' '\n' | awk -F'\t' '$1=="-" && $2=="-" {print $3}' | while IFS= read -r f; do
  git reset -q -- "$f"
  echo "binary file left out of patch: $f" >&2
done
git diff --cached --no-color "$base"
