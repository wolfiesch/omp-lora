# Measuring the tuned MTP head on the Mac

Run these only when no other model server is using the Mac GPU (the harness starts its own llama-server / oMLX on a
free port and stops it; it does not touch port 18090, but two 35B models do not fit in memory together, and parallel
GPU work would confound the timings). Everything is greedy, so the base model's text does not depend on the draft: the
paired comparison differs only in acceptance and speed.

Files (all under `~/Projects/omp-lora`):

| what | path |
| --- | --- |
| held-out replay prompts (60 turns of 30 test sessions, 5.6k-22k tokens each) | `data/mtp/live-prompts.json` |
| shipped draft (reference) | `~/tmp/qwen4-bench.mJepCp/mtp-Qwen4-35B-A3B-Q4_K_M.gguf` |
| tuned draft (scrubbed retrain) | `data/mtp/gguf/tuned-scrubbed/mtp-tuned-Q4_K_M.gguf` (Q8_0 / BF16: rebuild with the command at the end) |
| tuned oMLX model dir (scrubbed retrain) | `data/mtp/omlx/Qwen4-35B-A3B-oQ4e-mtp-tuned-scrubbed/` (build step below) |
| tuned head, bf16 HF names (scrubbed retrain) | `data/mtp/runs/ne_kl05_scrubbed/best.safetensors` |
| first tuned head (unscrubbed training data, carries the owner's home path in its targets; never publish) | `data/mtp/gguf/tuned/`, `data/mtp/omlx/Qwen4-35B-A3B-oQ4e-mtp-tuned/`, `data/mtp/runs/ne_kl05/` |

## 1. llama.cpp

```bash
cd ~/Projects/omp-lora
# shipped draft vs tuned draft vs MTP off; ~6 min each
python3 mtp/measure_live.py run llama --tag shipped
python3 mtp/measure_live.py run llama --tag scrubbed --draft data/mtp/gguf/tuned-scrubbed/mtp-tuned-Q4_K_M.gguf
python3 mtp/measure_live.py run llama --tag off --no-mtp          # optional: speedup over no speculation
python3 mtp/measure_live.py compare data/mtp/live/llama-shipped.json data/mtp/live/llama-scrubbed.json
```

`run` starts `llama-b12973/llama-server` with exactly the production flags (`-md DRAFT -ngl 99 -ngld 99
--spec-type draft-mtp --spec-draft-n-max 3 -np 1`, context sized to the longest prompt) and prints, per prompt and in
total, `accept` (draft tokens accepted / drafted, the same quantity as the 44-48 % measured in live runs) and decode
tok/s. `compare` prints pooled acceptance and decode speed of both runs, the paired difference with a 95 % session
bootstrap interval, the share of prompts with identical greedy text, and acceptance per task. Quick smoke test:
add `--limit 6` to `run`.

Offline prediction for the comparison (teacher-forced on held-out sessions, `train.py`, test split): acceptance
0.478 shipped vs 0.657 tuned (bf16). Live result (this machine, 60 prompts, greedy): 0.513 vs 0.754,
`data/mtp/live/compare-llama.txt`.

## 2. oMLX

Build the tuned model dir once (CPU, about 15 GB of shard rewrites; unchanged shards are APFS clones; needs the oMLX venv
because `mlx` lives there):

```bash
cd ~/Projects/omp-lora
~/tmp/qwen4-bench.mJepCp/venv-omlx/bin/python mtp/export_omlx.py write \
    --mtp data/mtp/runs/ne_kl05_scrubbed/best.safetensors \
    --omlx ~/tmp/qwen4-bench.mJepCp/omlx-models/Qwen4-35B-A3B-oQ4e-mtp \
    --out data/mtp/omlx/Qwen4-35B-A3B-oQ4e-mtp-tuned-scrubbed
```

It re-quantizes the head at the shipped bit widths (plain round-to-nearest; the shipped oQ4e used an imatrix refinement),
writes only the shards holding `mtp.*`, and reads every new tensor back from the shard the index names.

```bash
python3 mtp/measure_live.py run omlx --tag shipped
python3 mtp/measure_live.py run omlx --tag scrubbed --model-dir data/mtp/omlx --model-name Qwen4-35B-A3B-oQ4e-mtp-tuned-scrubbed   # --model-name: data/mtp/omlx holds several dirs
python3 mtp/measure_live.py compare data/mtp/live/omlx-shipped.json data/mtp/live/omlx-scrubbed.json
python3 mtp/measure_live.py cycles data/mtp/live/omlx-shipped.server.log data/mtp/live/omlx-scrubbed.server.log
```

Add `--limit 30` to either `run` to halve the time (each oMLX run is ~10 min for 30 prompts). oMLX drafts adaptively, so
read tokens per cycle (`cycles`), not `accept`. The tuned model dir is built with `/bin/cp -c` clones of the unchanged
shards (about 14 GB of new data, not 33 GB).

oMLX is started with `--no-cache`, so every prompt is prefilled from scratch (the long prompts make this the slow part);
acceptance comes from the server log's `MTP[0] ... accept=a/b` lines, speed from the streamed token timestamps.

## 3. What would make the result wrong

* `identical greedy text` well below 100 % means the two servers diverge numerically early; acceptance is still valid
  but pairs are no longer on identical text.
* The shipped oMLX head (oQ4e, imatrix-refined) is compared with a plain-RTN requantization of the tuned head. The
  offline fake-quant evaluation (`train.py eval --head`) shows what that costs: about 0.3 points of acceptance for the
  shipped head.
* Decode tok/s drifts between identical runs (13 % between two shipped runs here); run the baseline before and after
  the tuned run, or repeat each side, before quoting a speed ratio. Acceptance does not drift (deterministic).
* Acceptance is not speed: decode tok/s is the number that matters. Draft depth sweep with the tuned head (2026-12-06,
  same 60 turns, one server per depth, run back to back on a quiet laptop, `--draft-n-max N --tag tuned-dN`):

  | `--spec-draft-n-max` | 2 | 3 | 4 | 5 |
  | --- | --- | --- | --- | --- |
  | Acceptance | 0.836 | 0.754 | 0.659 | 0.584 |
  | Decode tok/s | 66.2 | 76.1, 73.4 (two runs) | 70.7 | 67.1 |
  | vs depth 3 (95% CI, bootstrap over 30 sessions) | 0.90 (0.89 to 0.91) | 1 | 0.93 (0.88 to 0.98) | 0.88 (0.84 to 0.93) |

  Depth 3 is the fastest; the depth 2 ratio is against the second depth 3 run, the depth 4 and 5 ratios against the
  first. Each extra step adds a draft pass whose acceptance is lower than the last, and from step 4 on it costs more
  than it saves. Results: `data/mtp/live/llama-tuned-d{2,3,4,5}.json`, `llama-tuned-d3-rerun2.json`.

## 4. Restore

Stop anything the harness left running (`pgrep -fl llama-server`, `pgrep -fl 'omlx serve'`; the harness stops its own
server in a `finally`), then start the production server again, e.g. the llama.cpp command in
`data/mac-lora/REPORT.md`; point `-md` at the tuned draft only if the measurement shows a gain.

## 5. Other quants

Q4_K_M is what was pulled back from the GPU box. Q8_0 / BF16 from the same weights (CPU, a minute; needs the llama.cpp
b12973 sources for the converter and its `llama-quantize`):

```bash
cd ~/Projects/omp-lora
PYTHONPATH=/tmp/maclora/llama.cpp-b12973/gguf-py /tmp/maclora/venv-gguf/bin/python mtp/export.py gguf \
    --mtp data/mtp/runs/ne_kl05_scrubbed/best.safetensors --name tuned --out data/mtp/gguf/tuned-scrubbed --quants bf16,q8_0 \
    --llama-cpp /tmp/maclora/llama.cpp-b12973   # --quantize defaults to ~/tmp/qwen4-bench.mJepCp/llama-b12973/llama-quantize
```
