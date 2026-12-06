#!/bin/bash
# Pull one finished arm from the box into data/swe/<arm>/ (gzip the OMP event trajectories, drop the raw copies).
#   swe/pull.sh base [ssh-config]
set -euo pipefail
arm=$1
cfg=${2:-${OMP_LORA_SSH_DIR:-$HOME/.ssh/omp-lora}/swe.conf}   # same default as tools/gpu_box.py
dest=data/swe/$arm
mkdir -p "$dest"
rsync -az -e "ssh -F $cfg -o BatchMode=yes" "omplora-swe:/work/swe-out/$arm/" "$dest/" --exclude score --exclude home
for f in "$dest"/events/*.jsonl; do
  [ -e "$f" ] || continue
  gzip -9 -f "$f"
done
du -sh "$dest"
