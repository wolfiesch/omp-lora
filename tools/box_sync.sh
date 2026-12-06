#!/usr/bin/env bash
# Copies the repo and the data a role needs to a tools/gpu_box.py sandbox:
#   tools/box_sync.sh serve|train [NAME]    # box omplora-NAME (default: the role)
#   SFT=data/sft-v2 tools/box_sync.sh train v2train
# The ssh config dir written by gpu_box.py is $OMP_LORA_SSH_DIR (default ~/.ssh/omp-lora).
# Only token ids leave the laptop: replay runs locally through an ssh tunnel to the serve box.
set -euo pipefail
role=${1:?serve|train [NAME]}
case "$role" in serve | train) ;; *) echo "unknown role $role" >&2; exit 2 ;; esac
name=${2:-$role}
sft=${SFT:-data/sft-v1}
here=$(cd "$(dirname "$0")/.." && pwd)
ssh_cmd="ssh -F ${OMP_LORA_SSH_DIR:-$HOME/.ssh/omp-lora}/$name.conf -o BatchMode=yes"
host="omplora-$name"

$ssh_cmd "$host" 'mkdir -p /work/omp-lora/data'
# Tracked plus untracked-but-not-ignored files only: gitignored local files (privacy.local.json,
# .cargo/, data/) never leave the laptop this way.
git -C "$here" ls-files -z -co --exclude-standard |
  rsync -az --from0 --files-from=- -e "$ssh_cmd" "$here/" "$host:/work/omp-lora/"
cd "$here" # -R keeps these relative paths; macOS rsync ignores the /./ anchor
case "$role" in
  serve) rsync -azR -e "$ssh_cmd" "$sft/val.tokens.jsonl" data/qwen4-tokenizer "$host:/work/omp-lora/" ;;
  train) rsync -azR -e "$ssh_cmd" "$sft/train.tokens.jsonl" "$sft/val.tokens.jsonl" "$sft/manifest.json" "$host:/work/omp-lora/" ;;
esac
echo "synced $role to $host"
