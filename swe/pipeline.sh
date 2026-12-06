#!/bin/bash
# Box-side driver: record the environment, check the harness on gold patches, then run and score each arm in turn.
# Run under tmux from /work/omp-lora after the instance images are in place and vLLM serves base + `lora`:
#   tmux new-session -d -s pipe 'swe/pipeline.sh 2>&1 | tee -a /work/pipeline.log'
# Arms: base (qwen4-35b-a3b) then rft-public (`lora`). A third arm (rft-dpo) is started by hand once its
# held-out comparison picks it; the commands are in the SWE-bench Verified section of README.md.
set -u
cd /work/omp-lora
mkdir -p /work/logs /vol/swe
log() { echo "$(date -u +%FT%TZ) $*"; }

env_report() {
  {
    date -u; uname -a; nvidia-smi -L; nvidia-smi --query-gpu=driver_version,memory.total --format=csv,noheader
    docker version --format 'docker server {{.Server.Version}}'; crane version | sed 's/^/crane /'
    /work/venv-swe4/bin/python -c 'import importlib.metadata as m; print("swebench", m.version("swebench"))'
    /work/omp/omp --version; sha256sum /work/omp/omp tools/serve_vllm.sh
    python3 -c 'import importlib.metadata as m; print("vllm", m.version("vllm"))' 2>/dev/null || vllm --version 2>/dev/null | tail -1
    nproc; cat /sys/fs/cgroup/cpu.max; free -g | head -2
  } > /work/env.txt 2>&1
  cp /work/env.txt /vol/swe/env.$(date -u +%Y%m%dT%H%M%SZ).txt
}

arm() {
  local name=$1 model=$2
  log "arm $name: generate"
  python3 swe/run_arm.py --arm "$name" --serve-model "$model" --mirror /vol/swe --concurrency "${CONCURRENCY:-12}" >> "/work/logs/$name.log" 2>&1
  log "arm $name: generation exit $?"
  python3 swe/score.py --arm "$name" --workers 6 --mirror "/vol/swe/$name/harness" >> "/work/logs/$name-score.log" 2>&1
  log "arm $name: scoring exit $?"
}

env_report
if [ "${SKIP_GOLD:-0}" != 1 ]; then
  log "gold check"
  python3 swe/score.py --arm gold-check --gold --workers 8 --mirror /vol/swe/gold-check/harness >> /work/logs/gold-check.log 2>&1
  log "gold check exit $?"
fi
arm base qwen4-35b-a3b
arm rft-public lora
log "pipeline done"
