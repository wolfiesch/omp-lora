#!/bin/bash
# Pull one finished arm from the box into data/swe/<arm>/ (gzip the OMP event trajectories, drop the raw copies).
#   swe/pull.sh base [ssh-config]      # box omplora-NAME for config NAME.conf (default swe.conf)
set -euo pipefail
arm=$1
cfg=${2:-${OMP_LORA_SSH_DIR:-$HOME/.ssh/omp-lora}/swe.conf}   # same default as tools/gpu_box.py
host=omplora-$(basename "$cfg" .conf)
dest=data/swe/$arm
mkdir -p "$dest"
rsync -az -e "ssh -F $cfg -o BatchMode=yes" "$host:/work/swe-out/$arm/" "$dest/" --exclude score --exclude home
for f in "$dest"/events/*.jsonl; do
  [ -e "$f" ] || continue
  gzip -9 -f "$f"
done
du -sh "$dest"
