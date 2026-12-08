#!/usr/bin/env bash
# Serves bf16 Qwen4-35B-A3B on a tools/gpu_box.py serve box with vLLM (image vllm/vllm-openai:qwen4),
# flags from the vLLM recipe (H200, BF16, tool calling, reasoning, text only), without MTP so the
# base and adapter arms decode the same way. Pass an adapter directory to serve it as model `lora`:
#   tools/serve_vllm.sh                      # base, model qwen4-35b-a3b on 127.0.0.1:8000
#   tools/serve_vllm.sh /work/adapters/v1    # base plus adapter `lora`
# With an adapter, more checkpoints of the same rank from its parent directory load without a restart:
#   curl localhost:8000/v1/load_lora_adapter -d '{"lora_name":"ck40","lora_path":"/work/adapters/v1-ck40"}' \
#     -H 'content-type: application/json'
# A LoRA-enabled server runs the base model through different kernels (the QSA indexer projection
# stays unfused), so compare an adapter with the base model served by the same LoRA-enabled server.
set -euo pipefail
adapter=${1:-}
lora=()
if [ -n "$adapter" ]; then
  rank=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["r"])' "$adapter/adapter_config.json")
  lora=(--enable-lora --max-lora-rank "$rank" --max-loras 4 --lora-modules "lora=$adapter")
  export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES="$(dirname "$(realpath "$adapter")")"
fi
export VLLM_USE_RUST_FRONTEND=1
# Loopback only: reach it through an SSH tunnel; the SWE-bench containers reach it only through swe/relay.py.
MODEL_PATH=${MODEL_PATH:-/models/Qwen4-35B-A3B}
SERVED_NAME=${SERVED_NAME:-qwen4-35b-a3b}
MAX_LEN=${MAX_LEN:-65536}   # 98304 matches the Mac llama-server context for eval/run.py suites
exec vllm serve "$MODEL_PATH" --served-model-name "$SERVED_NAME" --host 127.0.0.1 --port 8000 \
  --trust-remote-code --enable-prefix-caching --max-model-len "$MAX_LEN" --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --language-model-only \
  "${lora[@]}"
