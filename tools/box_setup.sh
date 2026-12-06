#!/usr/bin/env bash
# Prepares a tools/gpu_box.py sandbox, run on the box after tools/box_sync.sh:
#   tools/box_setup.sh serve   # weights (vLLM comes with the serve image)
#   tools/box_setup.sh train   # weights, training venv /work/venv-train
# Weights go to local disk (/models): the volume is S3-backed and slow for 114 GB of reads.
set -euo pipefail
role=${1:?serve|train}
case "$role" in serve | train) ;; *) echo "unknown role $role" >&2; exit 2 ;; esac
MODEL_REPO=Qwen/Qwen4-35B-A3B
MODEL_REV=849378c8db0d4537b7c6731738147378729d8920 # the revision data/qwen4-tokenizer came from
MODEL_DIR=/models/Qwen4-35B-A3B
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

command -v uv >/dev/null || pip install -q uv
export PATH="$HOME/.local/bin:$PATH"

if [ ! -f "$MODEL_DIR/.complete" ]; then
  log "downloading $MODEL_REPO@$MODEL_REV"
  mkdir -p "$MODEL_DIR"
  uvx --from 'huggingface_hub[hf_xet]' hf download "$MODEL_REPO" --revision "$MODEL_REV" --local-dir "$MODEL_DIR" >/dev/null
  touch "$MODEL_DIR/.complete"
  log "weights: $(du -sh "$MODEL_DIR" | cut -f1)"
fi

case "$role" in
  serve) ;;
  train)
    if [ ! -f /work/venv-train/.complete ]; then
      log "creating /work/venv-train"
      # uv's managed Python ships the headers Triton compiles its CUDA driver shim against. torch 2.15
      # brings triton 3.9, which the flash-linear-attention kernels want on Hopper; its CUDA build is cu132 only.
      uv venv -q --clear /work/venv-train --python 3.12 --python-preference only-managed
      uv pip install -q --python /work/venv-train/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
      uv pip install -q --python /work/venv-train/bin/python transformers==5.26.0 peft==0.22.0 accelerate==1.16.0 \
        safetensors==0.8.0 tokenizers==0.23.3 flash-linear-attention==0.6.1
      touch /work/venv-train/.complete
    fi
    /work/venv-train/bin/python -c 'import torch, triton, transformers, peft, fla; print("torch", torch.__version__, "triton", triton.__version__, "cuda", torch.cuda.is_available(), "transformers", transformers.__version__, "peft", peft.__version__, "fla", fla.__version__)'
    ;;
esac
log "setup $role done"
