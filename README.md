# omp-lora

Coding-agent LoRA and matched MTP speculative-decoding draft head for **Qwen4-35B-A3B** driving stock [`oh-my-pi`](https://github.com/can1357/oh-my-pi) (OMP), plus the full open distillation and evaluation pipeline.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![HF LoRA](https://img.shields.io/badge/Hugging%20Face-omp--v3--lora-yellow.svg)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)
[![HF MTP Draft](https://img.shields.io/badge/Hugging%20Face-omp--v3--mtp--GGUF-yellow.svg)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)
[![SWE-bench Verified](https://img.shields.io/badge/SWE--bench%20Verified-75.0%25%20at%203.5x%20fewer%20tokens-brightgreen.svg)](#headline-results)

[LoRA Weights (HF)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) · [Matched MTP Draft (HF)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF) · [SFT Dataset (HF)](https://huggingface.co/datasets/wolfiesch/omp-v3-sft-deepseek-flash) · [Quickstart](#quickstart) · [Full Writeup](docs/writeup.md) · [Pipeline & Experiment Log](docs/pipeline.md)

![Full 500/500 SWE-bench Verified benchmark overview](docs/assets/swe500-overview.png)

## Quickstart

Requires `llama.cpp >= b12973` (`qwen4_moe` + `draft-mtp` support). Works on Linux, Windows, and macOS:

```sh
hf download ggml-org/Qwen4-35B-A3B-GGUF --include "Qwen4-35B-A3B-Q4_K_M-*.gguf" --local-dir .
hf download wolfiesch/Qwen4-35B-A3B-omp-v3-lora Qwen4-35B-A3B-omp-v3-lora-f16.gguf --local-dir .
hf download wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf --local-dir .

llama-server -m Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --lora Qwen4-35B-A3B-omp-v3-lora-f16.gguf \
  -md Qwen4-35B-A3B-omp-v3-mtp-Q4_K_M.gguf \
  -c 98304 -np 1 -ngl 99 -ngld 99 --spec-type draft-mtp --spec-draft-n-max 3 --jinja
```

<details>
<summary>Connect stock <code>omp</code> (<code>~/.omp/agent/models.yml</code>)</summary>

```yaml
providers:
  local-qwen4:
    baseUrl: http://127.0.0.1:8080/v1
    api: openai-completions
    auth: none
    models:
      - id: qwen4-35b-a3b
        name: Qwen4 35B-A3B (omp-v3 + MTP)
        reasoning: true
        input: [text]
        contextWindow: 98304
        maxTokens: 16384
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
```
</details>

For full-precision **vLLM** serving without `--enable-lora` overhead, merge the PEFT adapter into bf16 base weights first with `python3 tools/merge_lora.py --base Qwen/Qwen4-35B-A3B --adapter <peft-dir> --out <merged-dir>`.

## Headline Results

On all 500 SWE-bench Verified tasks, the adapter solves as many tasks as the base model while writing **3.5x fewer output tokens**. With at most 250 model requests per task and no time limit (the step cap of the SWE-bench bash-only leaderboard), it resolves `375 / 500` against base's `370 / 500`, uses `71%` fewer output tokens, and never submits an empty patch.

| Benchmark | Baseline | Published v3 (`v3t-mask`) | Delta |
| --- | --- | --- | --- |
| SWE-bench Verified cost per task (`500` tasks, `250` requests, no time limit): output tokens / model requests / empty patches | `48,559` / `46.2` / `15` | **`14,058` / `39.2` / `0`** | **`-71.0%` tokens (`3.5x` fewer) · `-15.0%` requests** |
| SWE-bench Verified resolved (`500` tasks, merged bf16, fused vLLM, stock `omp/19.4.5`, `250` requests, no time limit) | `370 / 500` (`74.0%`) | **`375 / 500` (`75.0%`)** | `+1.0 pts` (`95% CI [-2.0, +4.0]`) |
| SWE-bench Verified under a `600 s` limit per task: wall / output tokens / timeouts | `436.7 s` / `34,666` / `211` | **`189.0 s` / `13,765` / `33`** | **`-56.7%` wall · `-60.3%` tokens · `0` XML leaks** |
| SWE-bench Verified resolved under a `600 s` limit per task | `299 / 500` (`59.8%`) | **`372 / 500` (`74.4%`)** | **`+14.6 pts`** (`95% CI [+10.8, +18.4]`) |
| Apple Silicon Q4_K_M (`core` 60 + `hard` 36 runs, `llama.cpp` b12973) | `94 / 96` (`97.9%`) | **`95 / 96` (`99.0%`)** | **`-36.4%` tokens · `-33.1%` wall** (`18.8%` vs `18.3%` edit error rate in bf16) |
| Matched MTP draft head (`60` held-out turns, `llama.cpp` Q4_K_M + `v3t-mask` A-B-A) | `0.511` accept (`41.4 tok/s` mean) | **`0.753` accept (`51.5 tok/s`)** | **`+24.15 pts` acceptance · `+24.4%` decode `tok/s`** (`60/60` identical text) |

**What the 600 s result measures.** Under the 600 s limit the base model timed out on 211 tasks, so most of the `+14.6`-point gap is speed. Rerunning every task that ended within 3 s of the limit (214 base, 34 adapter) with a 250-request cap and no time limit lifted base from 299 to 370 and the adapter from 372 to 375. One task per arm reached the 250-request cap. Both arms solve 343 tasks; 32 are solved only with the adapter and 27 only by base. The rerun used the same omp binary, prompt, images and scoring as the 600 s runs (`swe/run_arm.py --max-time 0 --max-steps 250`).

## Why It Works

- **Masking teacher `<think>` blocks (+8 pts):** Training on the teacher's tool calls and final text while zero-masking teacher reasoning preserves Qwen4's native thinking (`76/100` vs `68/100` unmasked on stratified SWE-bench Verified, `95% CI [+1, +16]`).

![Training ablation: masking the teacher's reasoning against training on it, on 100 SWE-bench Verified tasks](docs/assets/masking-ablation.png)

- **Matched MTP draft head (+24.4% tok/s):** The shipped draft head loses agreement on adapted trajectories (`0.511` acceptance); fine-tuning non-expert `mtp.*` weights against merged `v3t-mask` states lifts acceptance to `0.753` with `60/60` identical greedy output.

![Matched MTP draft head: per-step draft agreement and live acceptance against the shipped head](docs/assets/mtp-head.png)

## Repo Overview

| Path | Role |
| --- | --- |
| `extract.py`, `build_sft.py` | Turn OMP session logs into privacy-scrubbed, request-anchored SFT windows |
| `train/` | Qwen4 chat formatting (`format.py`), PEFT LoRA SFT (`train.py`), and DPO (`dpo.py`) |
| `rft/` | Public bug-repair pool, isolated `omp` rollouts, and cleanest-pass window export |
| `swe/` | SWE-bench Verified container runner, model-only API relay, and paired evaluation |
| `mtp/` | Draft-head fine-tuning against trunk hidden states (`train.py`) and GGUF/oMLX export |
| `eval/` | Offline replay, held-out NLL, live fixture suites (`run.py`), and paired bootstrap |
| `docs/` | Narrative summary ([writeup.md](docs/writeup.md)) and full CLI + experiment log ([pipeline.md](docs/pipeline.md)) |

See [docs/writeup.md](docs/writeup.md) for the full narrative story and [docs/pipeline.md](docs/pipeline.md) for CLI recipes, Daytona runbooks, and every `v1` / `v2` / `rft` / `v3` ablation.

## Provenance & License

- **Clean public training data:** Distilled purely from public MIT/Apache/BSD repositories using MIT-licensed `DeepSeek-V4.1-Flash`, with **0 repository overlap** against SWE-bench Verified.
- **Reproducible budget:** ~$50 end-to-end LoRA + MTP training cost (`$29.26` teacher API + `~$12` LoRA H200 + `~$9` MTP H200).
- **Licenses:** MIT for repository code ([LICENSE](LICENSE)); Apache-2.0 for published LoRA weights, MTP draft weights, and SFT dataset.
