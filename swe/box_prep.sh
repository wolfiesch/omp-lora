#!/usr/bin/env bash
# One-time preparation of a tools/gpu_box.py box (image with docker.io baked in via `up --apt docker.io ...`) for
# the SWE-bench runs. Idempotent; run on the box after the code is rsynced to /work/omp-lora:
#   swe/box_prep.sh docker     # IPv4-only resolver, dockerd (Daytona did not autostart it here)
#   swe/box_prep.sh omp        # stock OMP 19.4.5 linux-x64, sha256 checked against the release's SHA256SUMS.txt
#   swe/box_prep.sh venv       # swebench 4.1.0 evaluation harness in /work/venv-swe4 (swe/score.py's default)
#   swe/box_prep.sh images [TASKS]   # pull every image TASKS names (default data/swe/tasks-100.json; the SWE-smith
#                                    # pool is data/smith/tasks.json), 8 at a time
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
OMP_TAG=v19.4.5
step=${1:?docker|omp|venv|images [TASKS]}

case "$step" in
  docker)
    # The sandbox has no IPv6 route; dockerd's registry client dials the AAAA record first and gives up.
    sysctl -w net.ipv6.conf.all.disable_ipv6=1 net.ipv6.conf.default.disable_ipv6=1 >/dev/null
    if ! docker info >/dev/null 2>&1; then
      tmux new-session -d -s dockerd "dockerd 2>&1 | tee /work/dockerd.log"
      for _ in $(seq 60); do docker info >/dev/null 2>&1 && break; sleep 1; done
    fi
    docker info --format 'docker {{.ServerVersion}} storage={{.Driver}} cgroup={{.CgroupVersion}}'
    ;;
  omp)
    mkdir -p /work/omp
    base=https://github.com/can1357/oh-my-pi/releases/download/$OMP_TAG
    curl -fsSL "$base/SHA256SUMS.txt" -o /work/omp/SHA256SUMS.txt
    want=$(awk '$2=="omp-linux-x64"{print $1}' /work/omp/SHA256SUMS.txt)
    if [ ! -x /work/omp/omp ] || [ "$(sha256sum /work/omp/omp | cut -d' ' -f1)" != "$want" ]; then
      curl -fsSL "$base/omp-linux-x64" -o /work/omp/omp.tmp
      echo "$want  /work/omp/omp.tmp" | sha256sum -c -
      chmod 755 /work/omp/omp.tmp && mv /work/omp/omp.tmp /work/omp/omp
    fi
    echo "omp sha256 $want"
    ;;
  venv)
    [ -x /work/venv-swe4/bin/python ] || uv venv -q /work/venv-swe4 --python 3.12 --python-preference only-managed
    uv pip install -q --python /work/venv-swe4/bin/python swebench==4.1.0
    /work/venv-swe4/bin/python -c 'import importlib.metadata as m; print("swebench", m.version("swebench"))'
    ;;
  images)
    tasks=${2:-$here/data/swe/tasks-100.json}
    python3 -c 'import json,sys; [print(t["image"]) for t in json.load(open(sys.argv[1]))["tasks"]]' "$tasks" | sort -u > /tmp/box-images.txt
    xargs -P 8 -I{} sh -c 'docker image inspect {} >/dev/null 2>&1 || docker pull -q {} >/dev/null || echo "PULL FAILED {}"' < /tmp/box-images.txt
    echo "images: $(xargs -I{} sh -c 'docker image inspect {} >/dev/null 2>&1 && echo {}' < /tmp/box-images.txt | wc -l)/$(wc -l < /tmp/box-images.txt) present"
    ;;
  *) echo "unknown step $step" >&2; exit 2 ;;
esac
