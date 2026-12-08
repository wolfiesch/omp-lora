#!/bin/bash
# Runs inside a fresh SWE-bench instance container before the agent starts (piped to `bash -s`).
# The image's /testbed keeps upstream tags and reflogs that point at commits after the task's base commit, so
# the fix is one `git show` away. Keep only the checked-out history: drop every other ref, expire reflogs, repack.
# If the image's working tree is not clean, commit it as the baseline the final diff is taken against.
set -eu
cd /testbed
head=$(git rev-parse HEAD)
cur=$(git symbolic-ref -q HEAD || true)
git for-each-ref --format='%(refname)' | while IFS= read -r ref; do
  [ "$ref" = "$cur" ] || git update-ref -d "$ref"
done
rm -f .git/ORIG_HEAD .git/FETCH_HEAD .git/MERGE_HEAD
git reflog expire --expire=now --all
git -c pack.threads=1 repack -a -d -q
git prune --expire=now
[ "$(git rev-parse HEAD)" = "$head" ]
dirty=$(git status --porcelain | wc -l)
if [ "$dirty" != 0 ]; then
  git add -A
  git -c user.name=swe -c user.email=swe@example.invalid commit -qm "baseline (image working tree)"
fi
git rev-parse HEAD > /tmp/swe-baseline
echo "baseline=$(cat /tmp/swe-baseline) image_head=$head dirty=$dirty reachable_commits=$(git rev-list --all | wc -l) refs=$(git for-each-ref | wc -l)"
