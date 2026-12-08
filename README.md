# omp-lora

Coding-agent LoRA and matched MTP speculative-decoding draft head for **Qwen4-35B-A3B** driving stock [`oh-my-pi`](https://github.com/can1357/oh-my-pi) (OMP), plus the full open distillation, evaluation, and GGUF/oMLX export pipeline.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![HF LoRA](https://img.shields.io/badge/Hugging%20Face-omp--v3--lora-yellow.svg)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)
[![HF MTP Draft](https://img.shields.io/badge/Hugging%20Face-omp--v3--mtp--GGUF-yellow.svg)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)
[![SWE-bench Verified](https://img.shields.io/badge/SWE--bench%20Verified-372%2F500%20(74.4%25)-brightgreen.svg)](#public-lora-v3-distilled-from-an-open-weight-teacher-2026-12-08)

[LoRA Weights (HF)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) · [Matched MTP Draft (HF)](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF) · [SFT Dataset (HF)](https://huggingface.co/datasets/wolfiesch/omp-v3-sft-deepseek-flash) · [Quickstart](#quickstart) · [Full Writeup](docs/writeup.md) · [SWE-bench 500/500 Results](#public-lora-v3-distilled-from-an-open-weight-teacher-2026-12-08)

![Full 500/500 SWE-bench Verified and matched MTP benchmark overview](docs/assets/swe500-overview.png)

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

## Headline Results (`v3t-mask` + Matched MTP Head, 2026-12-08)

| Benchmark | Baseline | Published v3 (`v3t-mask`) | Delta |
| --- | --- | --- | --- |
| Full SWE-bench Verified (`500` tasks, merged bf16, fused vLLM, stock `omp/19.4.5`, `600 s`) | `299 / 500` (`59.8%`) | **`372 / 500` (`74.4%`)** | **`+14.6 pts`** (`95% CI [+10.8, +18.4]`, `+12` to `+16` on all five 100-task shards) |
| SWE-bench Verified cost per task (wall / output tokens / timeouts) | `436.7 s` / `34,666` / `211` | **`189.0 s` / `13,765` / `33`** | **`-56.7%` wall · `-60.3%` tokens · `0` XML leaks** |
| Apple Silicon Q4_K_M (`core` 60 + `hard` 36 runs, `llama.cpp` b12973) | `94 / 96` (`97.9%`) | **`95 / 96` (`99.0%`)** | **`-36.4%` tokens · `-33.1%` wall** (`18.8%` vs `18.3%` edit error rate in bf16) |
| Matched MTP draft head (`60` held-out turns, `llama.cpp` Q4_K_M + `v3t-mask` A-B-A) | `0.511` accept (`41.4 tok/s` mean) | **`0.753` accept (`51.5 tok/s`)** | **`+24.15 pts` acceptance · `+24.4%` decode `tok/s`** (`60/60` identical text) |

## Layout

| Path | Purpose |
| --- | --- |
| `extract.py` | Stage 1: OMP session logs to tool-calling segments (scrubbed, sharded JSONL), no training policy |
| `build_sft.py` | Stage 2: segments to weighted SFT windows with current OMP prompts, holdout, and validation split |
| `tools/capture_prompts.py` | Records the system prompts and tool schemas OMP sends, per agent type (scripted capture or logging proxy) |
| `tools/edit-validate/` | Rust CLI that checks hashline `edit` inputs with the parser of the installed OMP build |
| `eval/tasks.py` | Core suite: 20 small fixture tasks, each with a deterministic behavioral check |
| `eval/tasks_hard.py` | Hard suite: 12 spec, debugging, refactor, perf, and test-writing tasks scored by hidden tests |
| `eval/run.py` | Runs every task through headless `omp -p --mode json`, then scores it |
| `eval/replay.py` | Offline eval: scores a model's next turn on held-out SFT windows (call validity, edit grounding, tool choice, output tokens) |
| `eval/compare.py` | Paired comparison of replay runs on shared turns, with window-bootstrap intervals |
| `eval/nll.py` | Held-out NLL of trained tokens as scored by a vLLM server (base or served adapter) |
| `eval/render_parity.py` | Checks that a vLLM server renders replay requests to the token ids training used |
| `train/format.py` | Encodes SFT windows with Qwen4's own chat encoder into `input_ids` and loss `labels` |
| `train/test_format.py` | Checks the encoding against the tokenizer's chat template on real windows |
| `train/train.py` | PEFT LoRA SFT on the token windows: trained-token loss, checkpoints with resume, val loss and accuracy |
| `tools/gpu_box.py` | Daytona spot GPU sandboxes: create, ssh config, TTL, teardown, cost receipt |
| `tools/box_sync.sh`, `tools/box_setup.sh` | Copy the repo and data to a box; install weights and the serve or train stack |
| `tools/serve_vllm.sh` | bf16 vLLM server for the replay arms, optionally with a LoRA adapter |
| `tools/lora_adapters.py` | `merge-qkv-gate` makes a converted LoRA GGUF loadable by llama.cpp; `bake-scale` writes a serving scale into a PEFT or GGUF adapter |
| `tools/privacy_audit.py`, `tools/env_audit.py` | Count private and environment markers per window, split into trained turns and context; gate on rates |
| `tools/public_export.py` | Export the tracked tree to a fresh directory and fail on any private marker |
| `privacy.example.json` | Placeholder privacy config; copy to the gitignored `privacy.local.json` |
| `rft/pool.py`, `rft/repos.json` | Public bug-repair task pool: pinned open-source Python repos, injected mutations caught by their own tests, train and held-out repos |
| `rft/rollout.py`, `rft/isolation.py` | Runs stock OMP on pool tasks in an isolated home against an OpenAI-compatible server and grades each run with the pinned suite |
| `rft/verify_heldout.py`, `rft/compare_arms.py` | Check that held-out tasks reproduce on a new host; compare rollout arms with paired per-task bootstrap intervals |
| `train/dpo_pairs.py`, `train/dpo.py` | Encode the exported pass/fail pairs; sigmoid DPO on top of a LoRA adapter with a cached frozen reference |
| `swe/` | SWE-bench Verified on a GPU box: seeded 100-task sample, stock OMP per task in the official image behind a model-only relay, `swebench` scoring, summary |
| `rft/export.py` | Keeps the leanest passing, grounded, error-free rollouts per task as SFT windows, pairs them with failed ones for DPO |
| `mtp/` | Fine-tunes Qwen4's MTP draft head on the model's own OMP outputs and exports it to llama.cpp GGUF and oMLX; `mtp/FEASIBILITY.md` (method, results), `mtp/MEASURE.md` (Mac measurement) |
| `tools/bench_context.py` | Prefill and decode at 4k to 64k prompt tokens on llama.cpp and oMLX, base vs adapter |
| `docs/writeup.md` | Results and lessons for readers outside this repo |
| `data/` | Generated output, gitignored |

## Dataset

```sh
python3 extract.py --out data/segments            # all OMP session logs (default: the OMP sessions directory)
python3 extract.py --limit 300 --out data/smoke   # quick check
```

- One record per segment of a session's active branch. A compaction starts a new segment that opens with the compaction summary, replays the kept tail with `train: false`, then continues.
- Messages use OpenAI chat format: assistant `tool_calls`, `reasoning_content`, and the source `model`; tool messages carry `is_error`.
- Injected harness messages (async results, wakeups, peer messages) become user messages tagged with `source`.
- Dropped: abandoned branches, errored or aborted assistant turns, tool calls without results, and whole sessions that touch personal-account tools or skills (`exclude_tools_re`, `exclude_text_re` in the privacy config; see [Privacy](#privacy)).
- Scrubbed: API keys, cloud and VCS tokens, JWTs, private keys, secret-looking assignments, email addresses, tailnet hosts and IPs. Home directories listed in the privacy config (plus `$HOME`) are replaced with `~`; `--keep-home` keeps them. Tool-call arguments are scrubbed value by value before JSON encoding, so a redaction never breaks the JSON or eats an escaped newline.
- Tool results are capped at 12,000 characters (head and tail kept).
- Logs keep no tool schemas, and the system prompts they keep are personal; `build_sft.py` attaches captured current ones.

## SFT set

```sh
(cd tools/edit-validate && cargo build --release)   # once per OMP build
python3 tools/capture_prompts.py capture        # -> data/prompts/omp-<version>/{intent,plain}/<agent>.json
python3 build_sft.py                            # -> data/sft/{train,val}.jsonl + manifest.json
python3 build_sft.py --min-tokens 16384 --max-tokens 24576 --main-share 0.7 \
  --n-train 2500 --n-val 200 --out data/sft-v1   # v1: small, main-heavy first cut
python3 build_sft.py --segments data/segments data/segments-remote --prompts data/prompts/omp-19.4.1 \
  --min-tokens 16384 --max-tokens 24576 --main-share 0.7 --edit-bonus 0.5 --n-train 4000 --n-val 200 --seed 0 \
  --no-env-filter --no-anonymize-home --out data/sft-v3   # v3 (byte-identical rebuild)
python3 build_sft.py --segments data/segments data/segments-remote --prompts data/prompts/omp-19.4.1 \
  --min-tokens 16384 --max-tokens 24576 --main-share 0.7 --edit-bonus 0.5 --n-train 4000 --n-val 200 --seed 0 \
  --out data/sft-v4                                       # v4: environment filter and home anonymization on
```

`tools/edit-validate` builds against the public OMP release `v19.4.1` (the crate `omp-edit`); change the `tag` in its `Cargo.toml` when OMP moves. To build against a local OMP checkout instead, create the gitignored `.cargo/config.toml` at the repo root:

```toml
[patch."https://github.com/can1357/oh-my-pi"]
omp-edit = { path = "/path/to/oh-my-pi/crates/edit" }
```

Prompt capture runs headless `omp` under an `omp-lora-capture` profile with the eval flags and the `qwen4-eval` provider and model ids, behind a scripted model that spawns one subagent of every available type. It runs twice, with tool intents (`i`) on and off. Each capture stores the system prompt, the tool schemas, and the date and cwd reminder OMP prepends to the first user turn, with `{{CWD}}` and `{{DATE}}` placeholders. Agents whose frontmatter pins a model the profile lacks are not captured. `capture_prompts.py serve --upstream URL --log DIR` is a pass-through logging proxy for real runs.

Policy, all in `build_sft.py`:

| Rule | Effect |
| --- | --- |
| Teachers | Only turns from the configured teacher models (the `teachers` list in `privacy.local.json`) get weight 1; other turns stay as context |
| Errors | A turn whose tool call errored gets weight 0; the turn after it (recovery) keeps weight 1 |
| Validity | Calls must name a tool in the current schema for that agent type, match its parameters, and (for `edit`) parse with OMP's hashline parser; otherwise weight 0. Exact rewrites first: null optionals dropped, `i` dropped where the tool has none, bash `cwd` folded into `cd DIR && ...` |
| Prompts | Captured system prompt and tools for the segment's agent type; intent variant only when every call carries `i`; cwd and local session date filled into the first user turn |
| Windows | `--min-tokens`..`--max-tokens` estimated tokens including the prompt (default 16-32k); each trained turn lands in one window. Every window shows the request it serves: the latest genuine user message (carried from an earlier segment of the same session when the segment starts on a compaction or injected message), then up to 25% preceding context at weight 0, always including the block just before the trained span. A window with no room for its request and that block is dropped, so no window starts mid-task with no context |
| Retired tools | A window whose context calls a tool missing from its prompt's tools (`hub`, `yield`, `context_notes`, ...) is dropped, so the model never sees calls it cannot make |
| Grounding | A trained `edit` whose `[PATH#TAG]` anchors appear nowhere earlier in the window gets weight 0 in that window; training on it would teach invented tags |
| Holdout | Session groups (session plus subagents) whose cwd or tool arguments mention `omp-lora` are excluded everywhere |
| Environment | `--env-filter` (default; `--no-env-filter` reproduces v3): a trained turn whose text or calls mention `ssh://`, `skill://`, a `.omp` path, or a private host (the config's `env_hosts` plus `~/.ssh/config` aliases when `auto_seed.ssh_config` is on), or that calls `todo`, is context only; a window with any such assistant call is dropped; trained `eval` turns are kept at most `--eval-cap` (1) per window and none where eval is over `--eval-max-share` (0.25) of assistant turns |
| Home | `--anonymize-home` (default): the config's home directories and `$HOME` become `~` everywhere (`/home/user` inside quoted call arguments, where `~` does not expand) |
| Split | Groups that started in the last 14 days are the validation pool; training samples `--n-train` windows weighted toward edit and recovery turns. `--main-share` fixes the share of main-agent windows in both splits. Output lines are shuffled |

Records are OpenAI chat format with `messages`, `tools`, and `meta` (including the session `cwd`); assistant messages carry `weight`. `manifest.json` counts every drop and weight-0 reason.

## Privacy

Personal sessions make a personal adapter: the windows carry private project names, home paths, host names, and custom agent definitions, and a model trained on them reproduces that environment (see the Mac check of v3). Adapters trained on personal sessions stay private; the public adapter comes from [RFT on public tasks](#rft-on-public-tasks).

`privacy.example.json` holds placeholder markers; copy it to the gitignored `privacy.local.json` and fill in your own names, home directories, hosts, teacher models, and exclusion patterns. `extract.py`, `build_sft.py`, the audits, and the export check all read it.

```sh
uv run tools/privacy_audit.py data/sft-v3/train.jsonl data/sft-v3/val.jsonl --json data/report/privacy-sft-v3.json
uv run tools/privacy_audit.py data/sft-v4/train.jsonl --max-rate home_path:trained=0   # exits nonzero over a limit
uv run python tools/env_audit.py data/sft-v4/train.jsonl --json data/report/env-audit-v4-train.json
uv run tools/public_export.py --source worktree /tmp/omp-lora-public-check     # exits 1 on any hit
```

- `privacy_audit.py` counts each marker per window three ways: anywhere, in trained turns, and only in context (system prompt, tool docs, user turns, tool results, masked reasoning). `--max-rate MARKER=F`, `MARKER:trained=F`, and `MARKER/LABEL=F` gate on those rates.
- `env_audit.py` counts the environment-filter markers per message class and turn.
- `public_export.py` exports the tracked tree (`--source head`, default) or what git would commit now (`--source worktree`) into a fresh directory with one commit under a neutral identity, scans every line and path against the markers plus `public_markers`, and exits 1 on any hit. `public_allow` exempts a path from named markers, for example the docs that name OMP's URI schemes.

Audit of `sft-v3` train (4,000 windows):

| Marker | Any | Trained turns | Context only |
| --- | --- | --- | --- |
| Private project names | 93.0% | 76.7% | 16.3% |
| Home path | 98.8% | 45.3% | 53.5% |
| Private host | 58.3% | 24.3% | 34.0% |
| `skill://` | 4.4% | 2.7% | 1.7% |
| Custom agent names | 98.7% | 5.9% | 92.8% |

Environment markers in trained turns, `sft-v3` against `sft-v4` (`data/report/env-audit-v{3,4}-train.*`):

| Marker | v3 turns (of 15,682) | v3 windows (of 4,000) | v4 turns (of 13,552) | v4 windows |
| --- | --- | --- | --- | --- |
| `ssh://` | 251 (1.6%) | 139 (3.5%) | 0 | 0 |
| `skill://` | 110 (0.7%) | 108 (2.7%) | 0 | 0 |
| `.omp` paths | 624 (4.0%) | 390 (9.8%) | 0 | 0 |
| Home paths | 4,285 (27.3%) | 1,814 (45.4%) | 0 | 0 |
| Private host | 2,308 (14.7%) | 968 (24.2%) | 0 | 0 |
| `todo` calls | 341 (2.2%) | | 0 | 0 |
| `eval` calls | 1,139 (7.3%) | 17.2% | 230 (1.7%) | 5.8% |
| Largest private project name (not filtered) | 5,661 (36.1%) | 2,144 (53.6%) | 4,419 (32.6%) | 1,780 (44.5%) |

`sft-v4` keeps 3,874 tokenized train windows (58.6M tokens, 3.00M trained, 21% fewer than v3). Tool results and user turns still mention hosts and `.omp` paths as inputs, and private project names remain in trained turns, so a v4 adapter would also stay private. v4 is built and tokenized but not trained.

## Training format

```sh
uv run train/test_format.py                                            # encoding checks on 3 real val windows
uv run train/format.py data/sft-v1/train.jsonl -o data/sft-v1/train.tokens.jsonl
```

Qwen4 has no Jinja chat template: its tokenizer renders chats with a Python encoder (`Qwen4ChatEncoder`), so stock trainers cannot read the per-turn `weight`. `train/format.py` encodes each window with that encoder (tokenizer files from `Qwen/Qwen4-35B-A3B` in `data/qwen4-tokenizer/`) and emits `{id, input_ids, labels}`, with labels `-100` everywhere except weight-1 assistant turns. The untrained tail after the last trained token is cut.

Thinking policy (v1): the whole `<think>...</think>` block is masked from the loss and teacher reasoning stays in the context. Teacher reasoning is a short provider summary or empty on 28-74% of trained turns depending on the teacher, so supervising it would teach Qwen4 to think less and in a foreign style. The loss covers the visible reply, the tool calls, and `<|im_end|>`.

`test_format.py` checks, per window: the ids equal the tokenizer's own chat template, the trained spans are exactly the weight-1 turns' content, calls, and end token, no thinking token is trained, and each turn's generation prompt is a prefix of the full encoding.

Sequence length sets the trainer's memory budget. `format.py --max-len` drops longer windows; on `sft-v1` train (real Qwen4 tokens, after the untrained tail is cut):

| `--max-len` | Windows kept | Tokens kept |
| --- | --- | --- |
| 12,288 | 397 (16%) | 4.3M |
| 16,384 | 1,427 (57%) | 19.2M |
| 20,480 | 2,395 (96%) | 36.7M |
| 24,576 | 2,493 (100%) | 38.9M |

The captured main-agent prompt alone is about 11k tokens, so caps below 16k leave little conversation. Prefer `--max-len 20480` with gradient checkpointing and chunked cross-entropy, and check peak memory on a 5-step smoke run before a full run.

## Training

```sh
uv run train/train.py --tiny --train data/sft-v1/train.tokens.jsonl --val data/sft-v1/val.tokens.jsonl \
    --out data/runs/tiny --crop 512 --limit 8 --grad-accum 2 --eval-windows 2   # CPU pipeline check
```

GPU runs use the box flow under [GPU runs](#gpu-runs-daytona).

`train.py` trains a PEFT LoRA (rank 16, alpha 32) on the attention, linear-attention, and shared-expert projections of every layer, about 19M parameters; the routed experts stay frozen. The loss is cross-entropy over the trained tokens only, computed in chunks without building full-vocabulary logits, and a step's loss is the mean over all trained tokens of its `--grad-accum` windows. The 41 GB PLE n-gram table of layer 2 stays in host memory. Each run writes `metrics.jsonl` (step loss, learning rate, gradient norm, throughput, peak GPU memory, and val loss and next-token accuracy on the first `--eval-windows` val windows) and `ckpt-NNNNN/` adapters with optimizer state; rerunning with the same `--out` resumes from `latest`.

`tools/box_setup.sh train` installs torch 2.15.0+cu132 (with triton 3.9, which the flash-linear-attention kernels want on Hopper) and the pinned training packages into `/work/venv-train` with uv. `train.py` sets `TRITON_DEFAULT_FP_FUSION=1`, the value the validated runs used.

Trial run `trial` (2026-12-04, spot H200): 200 train windows (3.0M tokens, 234k trained), `--grad-accum 4`, 50 steps at lr 1e-4, rank 16. It took 22.5 min of training at 2,300 tokens/s with a peak of 88 GB GPU memory, plus 82 s to load the model. On the first 16 val windows, loss fell from 0.557 to 0.514 at step 25 and 0.509 at step 50, and next-token accuracy on trained tokens rose from 0.864 to 0.871. The sandbox ran 57 minutes in total. Outputs are in `data/runs/gpu/runs/trial/`.

## Eval

```sh
python3 eval/run.py --selftest                                       # every check fails on the untouched fixture
python3 eval/run.py --out data/eval/<run>                            # local Qwen4 via the qwen4-eval profile
python3 eval/run.py --suite hard --harness full --out data/eval/<run>
python3 eval/run.py --profile '' --model PROVIDER/REFERENCE_MODEL --out data/eval/reference
python3 eval/run.py --rescore --out data/eval/<run>                  # re-run checks after fixing one
```

The `qwen4-eval` profile (`~/.omp/profiles/qwen4-eval/agent/models.yml`) points provider `local-qwen4` at a llama-server on `127.0.0.1:18090`. Its `agent/agents/` links the user's agent definitions directory, the same set the prompt capture profile links, so the `task` tool offers the same agents as the training prompts. Every run disables skills, rules, context files, and extensions. `--harness lean` (default) also disables LSP and limits tools to `read,grep,glob,edit,write,bash`; `--harness full` keeps OMP's default built-in tool set, which tests tool selection. Full-harness runs before 2026-12-04 17:13 PST (`baseline-qwen4-all-full`) predate those links.

Task wording changes break comparison for that task only. `write-cli` now defines a whitespace-only line as blank; runs before 2026-12-04 20:45 PST (including `qwen4-all-full-{noagents,agents}-r3`) used the ambiguous "non-empty lines" wording, so compare `write-cli` results only between runs on the same wording.

Suites: `core` (default), `hard`, `all`. Hidden tests in the hard suite are written into the workdir only after the agent finishes. `hard-write-tests` is scored by mutation testing: the agent's tests must pass on the real implementation and fail on four mutants.

Scored per task: pass/fail from the check (protected test files must stay byte-identical), turns, tool calls, tool errors by tool, output tokens, and wall time. `summary.md` aggregates pass rate, tool error rate, edit error rate, assistant turns, and output tokens.

Base Qwen4 passes 92-93 of 96 runs, so pass rate has little room to show a LoRA gain. Efficiency has room: per task, Qwen4 takes 5.3 turns and 1,890 output tokens (`qwen4-all-full-agents-r3`) where Sonnet takes 3.3 turns and 391 tokens (`reference-sonnet`, core suite). Compare turns and output tokens alongside pass rate.

### Replay eval

```sh
python3 eval/replay.py --limit 50 --out data/eval/replay-<run>        # base Qwen4 on the eval server
python3 build_sft.py --min-tokens 16384 --max-tokens 24576 --n-train 0 --n-val 1000 --out data/sft-v1-valpool
python3 eval/replay.py --windows data/sft-v1-valpool/val.jsonl --teacher-tool edit --limit 70 \
  --out data/eval/replay-<run>-edit                                   # ~100 teacher edit turns
```

For each trained turn of the first `--limit` val windows, `replay.py` sends the window up to that turn to an OpenAI-compatible server (default the `qwen4-eval` llama-server) and scores the reply: reply ok (no error, not cut at `--max-tokens`), calls valid against the schema and OMP's edit parser, edits anchored only to tags seen earlier in the window, same first tool as the teacher, and output tokens. The request carries the thinking flags and token budget OMP sends this server. Turns of a window run in order so the prompt cache reuses the prefix; results append to `results.jsonl`, so rerunning with the same `--out` resumes. `--teacher-tool edit` scores only turns where the teacher edited: `sft-v1` val holds 25 edit windows in 200, too few to measure the edit error rate, so the edit slice draws from a 1,000-window val sample. Compare an adapter only against a base run on the same engine and quantization: an adapter served on oMLX (oQ4e) needs a base oMLX replay, not the llama.cpp one.

`--engine vllm` sends no thinking flags (vLLM applies the model's defaults); `--workers N` replays N windows at once, keeping each window's turns in order.

## RFT on public tasks

The public adapter trains on Qwen4's own successful trajectories (rejection sampling, STaR-style) instead of on personal sessions: stock OMP prompts, no custom agents, no private repositories, and the model's own reasoning in its own voice.

```sh
python -m rft.pool --workers 8                                     # venv with rft/requirements.txt -> data/rft/pool/{train,heldout}.jsonl + stats.json
PATH="$STOCK_OMP_DIR:$PATH" python -m rft.rollout --base-url http://127.0.0.1:18000/v1 \
  --out data/rft/rollouts/daytona-train --n 4 --workers 16 --max-time 300    # resumable; --n 8 appends reps
uv run rft/export.py --run data/rft/rollouts/daytona-train --out data/rft/public-rft
uv run train/format.py data/rft/public-rft/sft.jsonl --train-thinking -o data/rft/public-rft/train.tokens.jsonl
uv run train/format.py data/rft/public-rft/val.jsonl --train-thinking -o data/rft/public-rft/val.tokens.jsonl
PATH="$STOCK_OMP_DIR:$PATH" python -m rft.rollout --split heldout --base-url ... --serve-model lora --out data/rft/rollouts/heldout-lora   # vLLM's name for the adapter; OMP's config is unchanged
```

- **Tasks.** `rft/repos.json` pins ten MIT or BSD Python libraries at exact commits. `pool.py` injects one mutation per task (removed return or branch, swapped arguments, negated condition, wrong default, off-by-one, and five more kinds), keeps it only if the repo's own suite catches it, and writes a prompt naming the failing tests: fix the library, do not touch tests or test configuration, run `pytest -q`. Seven repos (213 tasks) are for training and three disjoint repos (60 tasks: cachetools, natsort, semver) are held out; training runs cannot select held-out ids and the exporter drops them.
- **Rollouts.** `rollout.py` runs the pinned stock OMP release binary (`$STOCK_OMP_DIR`), not a source checkout, with a fresh home and default profile per run, under a macOS `sandbox-exec` profile that denies by default: reads only of system directories, the OMP binary, the Python runtime, the task workdir, and the timezone database; writes only in the workdir; network only to the local inference relay. The owner's session logs and `privacy.local.json` are unreadable from inside. Python comes from a neutral venv (`rft/requirements.txt`) so tracebacks carry no owner paths. A run passes when the pinned suite's outcomes match the clean baseline and the test files are unchanged.
- **Selection.** `export.py` keeps up to `--keep` (2) passing rollouts per task with zero tool errors, no loops, and every `edit` anchored to tags the run had already seen, preferring fewest turns, then fewest output tokens. 5% of tasks (by hash) become validation; all reps of a task stay in one split. Each kept training rollout is paired with a failed or errored one of the same task for `dpo.jsonl`.
- **Thinking.** `format.py --train-thinking` puts Qwen4's own `<think>` blocks in the loss. The v1/v3 policy masked them because the teachers' reasoning was a short provider summary; these are the model's own tokens. Token ids are re-rendered from the transcript with Qwen4's encoder, not taken from the server.
- **Throughput.** A 20-task stratified tranche at 8 workers ran 20 rollouts in 332 s (about 217 per hour) against one H200; the laptop side used under half a core. At 16 workers, 461 rollouts took 3,226 s (about 514 per hour) and vLLM still had spare KV cache, so the laptop is the limit. Each rollout's workdir takes about 140 MB in `/tmp/rft-work`; at 32 workers a nearly full laptop disk ran out of space and the affected runs (`ENOSPC` in the OMP log) were dropped and rerun.
- **Collection run (2026-12-05).** 852 rollouts (213 train tasks, 4 reps, `--max-time 300`): 635 passed (74.5%), and 172 of 213 tasks passed at least once. Export kept 306 grounded passes, rejected 23 invalid trajectories, and wrote 231 train windows (5.47M tokens, 1.18M trained), 12 val windows, and 205 DPO pairs. Windows run long because a whole rollout is one window: median 21.5k tokens, 90th percentile 38k, maximum 59k.
- **Training.** `--max-len 49152` keeps 228 of 231 windows and 95% of trained tokens. At 59k tokens the QSA indexer's score tensor (quadratic in length) runs a single H200 out of memory even with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; at 48.8k the peak is 125 GB at about 2,260 tokens/s. Run `rft-public`: rank 16, alpha 32, lr 1e-4, 2 epochs, 4 windows per step, eval on all 12 val windows every 19 steps. 114 steps took 3,511 s. Val loss went from 0.3857 to 0.3787 by step 38 and stayed there (0.3786 at step 114); token accuracy held near 0.859. The data is the model's own output, so there is little for the loss to move.
- **Held-out eval (2026-12-06).** The 60 held-out tasks, 4 reps each, base and `rft-public` (ckpt-00114) served by the same vLLM with the adapter loaded at runtime, 16 workers per arm run concurrently, `--max-time 300`. The relay rewrites the request's model name (`--serve-model`), so the OMP profile is identical in both arms.

  | | base | rft-public |
  | --- | --- | --- |
  | Passed | 178 / 240 (74.2%) | 184 / 240 (76.7%) |
  | Tasks passed at least once / all 4 times | 52 / 35 | 54 / 36 |
  | Per repo: cachetools, natsort, semver | 59, 58, 61 of 80 | 59, 61, 64 of 80 |
  | Failures at the 300 s budget / test failures | 60 / 2 | 55 / 1 |
  | Passing runs, per task: turns, wall, tool errors | 12.1, 139 s, 0.78 | 12.3, 136 s, 0.68 |

  The paired per-task difference is +2.5 points (95% bootstrap CI over tasks -2.1 to +7.5), so the adapter does not overfit the seven training repos and does not measurably help on three unseen ones. On tasks both arms solved, the adapter's passing runs use 0.93x the output tokens (CI 0.84 to 1.05, 51 tasks). Nearly every failure is a run that hit the time budget, under 32 concurrent agents on one H200; `rollout.py` now labels those `hit the 300s time budget` instead of `OMP failed`. ckpt-00057 (epoch 1, val loss 0.3787 against 0.3786) was not evaluated, since ckpt-00114 shows no held-out regression. Outputs: `data/rft/rollouts/heldout-{base,lora}`.
- **Mac regression check, other languages (2026-12-06).** The training tasks are all Python, so the core suite (20 tasks including `js-bug`, `ts-bun-bug`, `go-bug`) ran on the Mac with `lora-rft-public-merged-f16.gguf` (ckpt-00114, converted and `merge-qkv-gate`d as in `data/mac-lora/REPORT.md`) on one llama-server, 3 rounds alternating adapter scale 0 and 1. Base passed 57 of 60 runs and the adapter 59 of 60; both passed all 9 JS, TypeScript, and Go runs. Totals over 60 runs: turns 308 vs 318, output tokens 53.1k vs 49.2k (-7%), wall 1,165 s vs 1,170 s, tool errors 11 vs 16 (4 of them in `ts-bun-bug`, all `bash` and `edit` retries in passing runs). Runs: `data/eval/mac-core-{base2,rftpub}-r{0,1,2}`.
- **Held-out eval without the time limit, and stage-2 DPO (2026-12-06).** On a Linux H200 box (rollouts run inside a Python mount-namespace sandbox, `rft/isolation.py`, since the box's Sysbox runtime blocks bubblewrap; `rft/verify_heldout.py` reproduced all 60 held-out tasks on Linux first), every arm ran `--split heldout --n 4 --max-time 600 --workers 8` with stock OMP 19.4.5 (`data/rft/dpo/run_arm.sh`). DPO starts from `rft-public` ckpt-00114 with a frozen copy of it as reference:

  ```sh
  uv run train/dpo_pairs.py data/rft/public-rft/dpo.jsonl -o data/rft/dpo/pairs.tokens.jsonl --exclude-repos cachetools,natsort,semver --val-frac 0.1
  python train/dpo.py --pairs data/rft/dpo/pairs.tokens.jsonl --model /models/Qwen4-35B-A3B --init-adapter /vol/runs/rft-public/ckpt-00114 \
    --out /work/dpo-run --adapter-out /work/rft-dpo --max-len 36000 --grad-accum 2 --lr 2e-5 --beta 0.1 --warmup 3 --epochs 1 --eval-every 30
  data/rft/dpo/run_arm.sh heldout600-rft-dpo rft-dpo   # on the box, one per arm; full sequence in data/rft/dpo/chain.sh
  python3 -m rft.compare_arms base=data/rft/rollouts/heldout600-base rft-public=data/rft/rollouts/heldout600-rft-public \
    rft-dpo=data/rft/rollouts/heldout600-rft-dpo --pairs rft-public:base rft-dpo:rft-public rft-dpo:base --out data/rft/dpo/compare.json
  ```

  The 205 pairs split 182 train / 23 val by task hash; `--max-len 36000` keeps 120 train and 21 val pairs. One epoch is 60 steps (2,026 s, 106 GB peak). Train reward accuracy rose from 0.55 (steps 1 to 20) to 0.875 (steps 41 to 60); on the 21 val pairs it was 0.714 at steps 30 and 60, with val loss 0.587 to 0.536. The adapter moved 1.7% (relative L2) from `rft-public`.

  | Held-out, 60 tasks x 4, 600 s | base | rft-public | rft-dpo |
  | --- | --- | --- | --- |
  | Passed | 226 / 240 (94.2%) | 226 / 240 (94.2%) | 229 / 240 (95.4%) |
  | Per repo: cachetools, natsort, semver (of 80) | 72, 75, 79 | 69, 77, 80 | 74, 76, 79 |
  | Failures at the 600 s budget / test failures | 8 / 6 | 12 / 2 | 8 / 3 |
  | Tasks passed all 4 times | 53 | 53 | 53 |

  Paired per-task differences (95% bootstrap CI over tasks): `rft-public` minus base 0.0 points (-2.5 to +2.1), `rft-dpo` minus `rft-public` +1.25 (-1.7 to +5.0), `rft-dpo` minus base +1.25 (-0.8 to +3.8). With the budget doubled and concurrency halved, base climbs from 74% to 94% and the earlier +2.5 points for `rft-public` vanish: the 300 s runs measured throughput under load more than capability. Neither adapter separates from base on unseen repos. `rft-dpo` passed the most runs and was picked for the downstream comparisons by the plan's strict "more passes" rule, but its lead is three runs. Its mean wall time (123 s against 148 s and 156 s) is confounded: base and `rft-public` shared one server with two adapters loaded, while `rft-dpo` ran alone. Outputs: `data/rft/rollouts/heldout600-{base,rft-public,rft-dpo}`, `data/rft/dpo/{compare,decision}.json`, adapter `data/runs/rft-dpo`.
- **Mac hard suite, `rft-dpo` (2026-12-06).** The hard suite (12 tasks) on the Mac with `lora-rft-dpo-merged-f16.gguf` (converted with llama.cpp b12973's `convert_lora_to_gguf.py`, then `merge-qkv-gate`) as adapter 0 on one llama-server (Q4_K_M, shipped MTP draft at depth 3), 3 rounds alternating scale 0 and 1 through the server's `/lora-adapters` endpoint (runs `data/eval/mac-hard-{base3,rftdpo}-r{0,1,2}`). Base passed 36 of 36 and `rft-dpo` 35 of 36 (one `hard-ini-parser` miss). Over the 36 runs `rft-dpo` wrote 0.73x the output tokens (95% bootstrap over tasks 0.63 to 0.98) and took 0.69x the wall time (0.55 to 1.03), with 1.09x the turns. On small repo tasks the adapter is a cost saving at equal pass rate, the same shape as the earlier half-strength SFT adapter; SWE-bench below shows where that economy stops paying. Summary: `data/eval/mac-hard-rftdpo-summary.json`.

### SWE-bench Verified, 100 tasks (2026-12-06)

An outside benchmark for the public adapters, run entirely on one H200 box: stock OMP 19.4.5 (linux-x64 release binary, sha256 checked against the release `SHA256SUMS`) inside each instance's official SWE-bench image, on an internal Docker network with a per-task relay to the box's vLLM (no internet, no `/vol`), 3 CPUs and 12 GB per container, fresh home and profile per task, `--max-time 600`, 12 tasks at a time. One LoRA-enabled vLLM serves all three arms under different model names. The diff against the base commit is the prediction; `swebench` 4.1.0 scores it. During these runs vLLM listened on all interfaces, so a container could have reached it directly at the bridge gateway, bypassing the relay. None of the 300 trajectories mentions the bridge address or the adapter-loading endpoints, and their only mentions of port 8000 are in the repositories' own code and docs. `tools/serve_vllm.sh` now binds vLLM to 127.0.0.1, so the relay is the containers' only route to the model.

```sh
uv run --with pyarrow python swe/sample.py --out data/swe        # 100 Verified ids, proportional by repo and difficulty, seed 42
SKIP_GOLD=0 swe/pipeline.sh                                       # on the box: gold-patch check, then base, then rft-public
python3 swe/run_arm.py --arm rft-dpo --serve-model rft-dpo --mirror /vol/swe
python3 swe/score.py --arm rft-dpo --workers 6 --mirror /vol/swe/rft-dpo/harness
swe/pull.sh rft-dpo && python3 swe/summarize.py --arms base rft-public rft-dpo --dir data/swe   # on the laptop
```

Gold patches resolve 98 of 100: `psf__requests-1766` needs httpbin.org and `sphinx-doc__sphinx-9711` trips a `swebench` 4.1.0 log-parser miss, so both stay unresolved in every arm. 43 of the 100 images could not be pulled inside Daytona's nested Docker (rate limits, a layer-ownership error) and were imported with `crane` and checked to contain the base commit.

| 100 tasks, 600 s | base | rft-public | rft-dpo |
| --- | --- | --- | --- |
| Resolved | 59 | 51 | 45 |
| Empty patch (600 s budget / XML tool-call leak) | 25 (25 / 0) | 34 (29 / 5) | 44 (41 / 3) |
| Hit the budget, any patch | 38 | 42 | 55 |
| Patched but unresolved | 16 | 15 | 11 |
| Resolved by difficulty: <15 min, 15 min to 1 h, 1 to 4 h | 26/41, 29/52, 4/7 | 26/41, 24/52, 1/7 | 20/41, 24/52, 1/7 |
| Mean turns / mean wall | 35.3 / 405 s | 29.2 / 398 s | 27.0 / 436 s |
| Server decode throughput (LLM tokens / request s) | 72.2 tok/s | 56.7 tok/s (-21.5%) | 54.6 tok/s (-24.4%) |

Paired over tasks (95% bootstrap CI): `rft-public` minus base -8 points (-17 to +1; 6 tasks only it solved, 14 only base solved), `rft-dpo` minus base -14 points (-23 to -5; 4 against 18), `rft-dpo` minus `rft-public` -6 points (-14 to +2). On real repositories both adapters do worse than base, and the DPO round makes it worse, but the drop splits into serving overhead and a data-export bug rather than wrong patches. Although vLLM never queued a request and CPU steal was zero, runtime LoRA execution on the shared `--enable-lora` server ran 21.5% slower for `rft-public` (56.7 tok/s) and 24.4% slower for `rft-dpo` (54.6 tok/s) than `base` (72.2 tok/s), cutting the token budget available inside the 600 s cutoff; all 9 non-crash tasks where `base` passed and `rft-public` failed were 600 s timeouts (0 extra wrong patches). The remaining 5 `rft-public` losses (and 3 `rft-dpo` empty patches; 0 in `base`) were 3–22 s crashes where malformed XML leaked into assistant text (`<function=read>\n...<parameter=196-246\n</parameter>`), traced to `rft/export.py` omitting strict JSON-schema validation (76 of 231 training records contained extra `read`/`glob` keys, including literal numeric key `'1'`). For `rft-dpo`, unmasked-`<think>` DPO on 120 pairs destabilized `</think>` stopping (`p90` single-turn output hit the 16,384-token cap vs 12,241 for `rft-public`), raising timeouts from 38 to 55. Upgrading the small-library single-mutation pool to harder multi-file repositories and evaluating merged bf16 weights at matched decode speed addresses both confounds. Outputs: `data/swe/summary.json` (per repo, per difficulty, load), `data/swe/{base,rft-public,rft-dpo}/` (patches, results, harness reports, gzipped OMP event streams), `data/swe/tasks-100.json`.

### Public LoRA v2 and v2.1 on SWE-smith (2026-12-07)

Both fixes the SWE-bench result called for were tried: a multi-file training pool and merged bf16 weights (no `--enable-lora` server, so every arm decodes at base speed). Neither adapter clears the ship gate (more than 59 of 100 on merged weights, no XML tool-call leak, and base-level Mac suites), so nothing from this round is published.

- **Pool.** `swe/smith_sample.py` draws 362 [SWE-smith](https://github.com/SWE-bench/SWE-smith) tasks (MIT, none from SWE-bench Verified's 12 repos) from 23 permissively licensed repos; `swe/smith_score.py` smoke-validates each (bug fails, gold passes) and keeps 338 (231 Python, 58 TypeScript, 49 Go, 22 repos). `swe/smith_rollout.py` ran base Qwen4-35B-A3B bf16 on fused vLLM, stock OMP 19.4.5 in the offline task containers, 4 reps per task, `--max-time 600`, with `--capture-context` so each rollout carries the request OMP actually sent. Grading uses the validated FAIL_TO_PASS and PASS_TO_PASS lists and rejects test edits: about 1,350 graded rollouts, 638 resolved.
- **`pv2`** (rank 16, alpha 32, lr 4e-5, weight decay 0.05, 1 epoch, max length 32,768; 56 steps): 254 windows, only 51 from SWE-smith plus 219 re-exported `rft-public` windows. The export rejected any rollout with a tool error and `--strip-ignored-args` removed `offset`/`limit` from `read` while keeping the turn trained. Two findings from that export: requiring `tool_errors == 0` dropped 442 of the 623 passing SWE-smith rollouts because running the failing tests before the fix exits non-zero on `bash`, and 1,338 stripped arguments left trained `<think>` text describing a call that no longer matched. The data was 78% tiny-library mutants again.
- **`pv2.1`** (same hyperparameters; 39 steps, 156 of 250 windows fit 32,768 tokens): `rft/export.py --allow-bash-errors --mask-bad-turns` ignores `isError` on `bash` and sets `weight=0` (context only) on any turn whose call has a schema violation, an `edit-validate` error, an ungrounded anchor or a non-bash tool error, instead of dropping the rollout or editing the call. XML leaks, `web_search`, looping and turns over 8,192 tokens still reject the rollout. 304 passing rollouts qualify (2,437 masked turns over 1,090 rollouts), 250 train and 17 validation windows, all SWE-smith. `tools/privacy_audit.py` finds no private marker (the `email` hits are `user@example.com` and `pkg@version` strings in source code).
- **Merge check.** `tools/merge_lora.py` (shard by shard, 10 s) against the PEFT adapter on a LoRA-enabled server: validation NLL 0.3951 against 0.3950 for `pv2` and 0.3494 against 0.3497 for `pv2.1` (base 0.3990 and 0.3515 on the same windows), well inside the 0.002 bound.

| SWE-bench Verified, 100 tasks, 600 s, merged bf16, no LoRA server | base (fused) | base (LoRA server, earlier) | `pv2` | `pv2.1` |
| --- | --- | --- | --- | --- |
| Resolved | 61 | 59 | 61 | 58 |
| Empty patch | 22 | 25 | 27 | 26 |
| XML tool-call leak, tasks | 1 | 0 | 3 | 0 |
| Hit the budget | 36 | 38 | 38 | 38 |
| Mean turns / mean wall | 35.7 / 411 s | 35.3 / 405 s | 33.7 / 380 s | 36.3 / 414 s |
| Server decode throughput | 72.2 tok/s | 72.2 tok/s | 76.0 tok/s | 71.7 tok/s |

Paired over tasks against fused base (95% bootstrap CI): `pv2` +0 points (-9 to +9; 10 tasks each way), `pv2.1` -3 points (-11 to +5; 7 against 10). The earlier base run and the fused base run are the same model and differ by 2 points (9 against 7 tasks), so differences of 2 to 3 tasks are inside run-to-run noise. The merged adapters decode at base speed (71.7 against 72.2 tok/s for `pv2.1`), so the 21 to 24% slowdown of the earlier arms came from the LoRA-enabled server. `pv2` leaks XML in 3 tasks (`django-13401`, `django-14349`, `sympy-13877`, all unresolved; the call stops mid-argument, the same signature as before); base leaked once in the fused run. `pv2.1` has none.

| Mac, Q4_K_M + shipped MTP draft, 3 rounds, alternating | base | adapter |
| --- | --- | --- |
| core suite (20 tasks), `pv2` | 58 / 60 | 60 / 60 |
| hard suite (12 tasks), `pv2` | 35 / 36 | 35 / 36 |
| core suite, `pv2.1` | 59 / 60 | 57 / 60 |
| hard suite, `pv2.1` | 36 / 36 | 34 / 36 |

Misses for `pv2.1`: `regex-validator` twice and `py-offbyone` once on core, `hard-ini-parser` twice on hard; base missed `nested-indent-fix` once on core and nothing on hard. The matched tuned MTP draft head was not trained, because neither adapter cleared the gate it was meant to ship with. Runs: `data/swe/{base-fused,v2-merged,v21-merged}`, `data/eval/mac-{core,hard}-{base4,pv2,base5,pv21}-r{0,1,2}`, exports `data/rft/smith-v21`, windows `data/sft-pv2`, `data/sft-pv21`, checkpoints `/vol/pv2`, `/vol/pv21`. Two sandboxes, 16.7 box hours, about $114 of the $180 cap.

### Public LoRA v3: distilled from an open-weight teacher (2026-12-08)

v3 swaps the rejection-sampled base trajectories of `pv2` for an MIT-licensed teacher, DeepSeek-V4.1-Flash (`deepseek-flash` on the DeepSeek API), driving the same stock OMP 19.4.5 in the same offline task containers. After the bf16 check below confirmed that the Mac Q4_K_M edit-error spike is quantization noise (`18.8%` against `18.3%` for base on bf16, `8.5%` against `12.1%` on core), the masked-reasoning arm (`v3t-mask`) was extended to all 500 SWE-bench Verified tasks (**372/500 = 74.4%** against **299/500 = 59.8%** for fused base, +14.6 points, 95% CI +10.8 to +18.4, at less than half the wall time) and paired with a matched tuned MTP draft head. Both are published on Hugging Face: [wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) (PEFT + merged-`attn_qkv_gate` GGUF) and [wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF) (Q4_K_M / Q8_0 / BF16 GGUF + bf16 `mtp.*` safetensors).

- **Rollouts.** `swe/smith_rollout.py --serve-model deepseek-flash --upstream https://api.deepseek.com --api-key-env DEEPSEEK_API_KEY` routes each container's requests through `swe/relay.py`, which holds the key host-side and records the request OMP actually sent (`--capture-context`). A 20-task smoke run resolved 16. The full run covered 880 validated SWE-smith tasks from 22 repos (one rollout each, 600 s, 8 at a time) and resolved 584 (66%), graded against FAIL_TO_PASS and PASS_TO_PASS with test edits rejected; 100 `rft/repos.json` mutation tasks passed 85. Teacher API spend was about $28.50, run off-peak, with a guard that stops new rollouts before the balance falls under $3.
- **Export.** `rft/export.py --keep 2 --allow-bash-errors --mask-bad-turns --window-tokens 24576 --max-turn-tokens 8192 --max-windows-per-rollout 4` turns 654 grounded passing rollouts into 1,743 windows (1,657 train, 86 validation); 759 turns are masked as context only (schema or edit errors, ungrounded anchors, `web_search`). `--max-windows-per-rollout` keeps long rollouts from dominating, and exported rows rewrite tailnet host names that the rollout host's DNS search list leaked into the sandbox `resolv.conf`. `tools/privacy_audit.py` finds no private marker (`data/report/privacy-sft-v3t.json`). None of the 22 training repos is one of Verified's 12.
- **Two arms.** Rank 16, alpha 32, lr 8e-5, weight decay 0.05, one epoch, max length 32,768, on one H200 each. `v3t-mask` masks the teacher's reasoning (1.06M trained tokens, 415 steps, validation loss 0.2067 to 0.1654). `v3t-think` trains it (`format.py --train-thinking --max-think-tokens 2500`, which drops 18 windows with longer reasoning; 2.46M trained tokens, 410 steps, 0.7424 to 0.6519).
- **Merge check.** Merged bf16 against the PEFT adapter on 48 validation windows: NLL 0.1860 against 0.1861 for `v3t-mask` and 0.6900 against 0.6896 for `v3t-think` (base 0.2300 and 0.7837), inside the 0.002 bound.

| SWE-bench Verified, 100 tasks, 600 s, merged bf16 | base (fused) | `v3t-mask` | `v3t-think` |
| --- | --- | --- | --- |
| Resolved | 61 | 76 | 68 |
| Empty patch | 22 | 1 | 6 |
| XML tool-call leak, tasks | 1 | 0 | 0 |
| Hit the budget | 36 | 8 | 14 |
| Patched but unresolved | 17 | 23 | 26 |
| Resolved by difficulty: <15 min, 15 min to 1 h, 1 to 4 h | 25/41, 33/52, 3/7 | 30/41, 41/52, 5/7 | 24/41, 39/52, 5/7 |
| Mean turns / mean wall | 35.7 / 411 s | 37.2 / 188 s | 42.4 / 231 s |
| Mean output tokens | 33,185 | 13,350 | 16,792 |
| Server decode throughput | 72.2 tok/s | 74.2 tok/s | 74.9 tok/s |
| Edit error rate | 31.6% (50/158) | 13.4% (25/186) | 21.8% (42/193) |

Paired over tasks (95% bootstrap CI): `v3t-mask` minus base +15 points (+6 to +24; 19 tasks only it solved, 4 only base solved), `v3t-think` minus base +7 points (-2 to +16; 15 against 8), `v3t-think` minus `v3t-mask` -8 points (-16 to -1). Most of the gain comes from finishing inside the budget: `v3t-mask` writes 60% fewer output tokens, and 8 of its tasks hit the 600 s budget against 36 for base. The teacher's reasoning does not transfer well at this data size; training on it costs 8 points and 23% more wall time than masking it. The teacher may have seen Verified's public repositories during pretraining; the 22 SWE-smith training repos share none with Verified.

| Mac, Q4_K_M + shipped MTP draft, 3 rounds, alternating | base | `v3t-mask` | `v3t-think` |
| --- | --- | --- | --- |
| core suite (20 tasks) | 58 / 60 | 59 / 60 | 58 / 60 |
| hard suite (12 tasks) | 36 / 36 | 36 / 36 | 35 / 36 |
| core output tokens / wall, ratio to base (95% CI over tasks) | 1 | 0.54 (0.43 to 0.68) / 0.57 (0.47 to 0.72) | 0.60 (0.49 to 0.76) / 0.88 (0.73 to 1.05) |
| hard output tokens / wall, ratio to base | 1 | 0.69 (0.57 to 0.98) / 0.73 (0.54 to 1.20) | 0.83 (0.56 to 1.50) / 0.90 (0.58 to 1.65) |
| core / hard edit error rate | 10.2% / 15.0% | 21.1% / 37.0% | 18.2% / 21.3% |

Both adapters were served as llama.cpp LoRA GGUFs (`convert_lora_to_gguf.py`, then `tools/lora_adapters.py merge-qkv-gate`) on one llama-server, switched per run through `/lora-adapters`. Misses: base `multi-edit-one-file` and `answer-callers` on core; `v3t-mask` `regex-validator` once; `v3t-think` `nested-indent-fix` and `regex-validator` on core and `hard-ini-parser` once on hard.

The failed criterion is edits that OMP rejects without applying; the rejection names the current file hash and the model resends. 27 of the 35 rejected `v3t-mask` edits on the Mac cite a file hash the session never displayed, 16 of them the placeholder tags of the edit tool's own example (`#A1B2`, `#0000`); 7 of base's 12 rejections are of that kind. No teacher edit in the training windows uses those placeholders. The rejections add turns (1.07x on core, 1.19x on hard); every hard run still passed. Runs: `data/swe/{base-fused,v3t-mask-merged,v3t-think-merged}`, `data/eval/mac-{core,hard}-{base6,v3t-mask,v3t-think}-r{0,1,2}`, NLL `data/eval/v3t-nll`, rollouts `data/smith-runs/v3t-{smoke,flash}` and `data/rft/rollouts/v3t-rft`, export `data/rft/smith-v3`, windows `data/sft-v3t-{mask,think}`, checkpoints `data/runs/v3t-{mask,think}` and `/vol/v3t`, GGUF adapters `data/mac-lora/gguf/lora-v3t-*`. Three sandboxes, 8.1 box hours, about $48.83.

Most of that gap comes from the Q4_K_M quantization. The same suites against bf16 weights on vLLM (one H200; base and `v3t-mask` as adapter `lora` on one LoRA-enabled server; 3 rounds each) give these edit error rates:

| Mac suites, vLLM bf16, 3 rounds | base | `v3t-mask` |
| --- | --- | --- |
| core passed / edit error rate | 59 / 60, 12.1% (8/66) | 59 / 60, 8.5% (5/59) |
| hard passed / edit error rate | 36 / 36, 24.6% (16/65) | 35 / 36, 30.2% (16/53) |
| core / hard output tokens | 42,399 / 102,353 | 32,091 / 67,934 |
| rejected edits citing a placeholder tag | 0 of 24 | 3 of 21 |

At bf16 the adapter's combined rate (18.8%, 21/112) matches base (18.3%, 24/131), and placeholder tags nearly disappear (3 against 16 on Q4_K_M). The hard suite rejects more edits from both arms on vLLM than base saw on llama.cpp, so its 12% threshold fails for base too. The one `v3t-mask` miss is `hard-ini-parser`, an empty-input assertion, not an edit failure. Runs: `data/eval/mac-{core,hard}-bf16{base,mask}-r{0,1,2}`; `MAX_LEN=98304 tools/serve_vllm.sh /work/adapters/v3t-mask` with the `qwen4-eval-vllm` OMP profile. One sandbox, 0.7 box hours, about $4.08.

**Full 500/500 SWE-bench Verified.** To remove 100-task sample variance, the remaining 400 SWE-bench Verified tasks (`data/swe/remaining-400/tasks-s{0..3}.json`, disjoint from `tasks-100.json`) ran on 4 parallel H200 shards (`base-fused` vs `v3t-mask-merged`, same stock `omp/19.4.5` and 600 s cutoff; 12.31 box hours, $84.09, `data/swe/remaining-400/summary-500.json`):

| SWE-bench Verified, all 500 tasks, 600 s, merged bf16 | base (fused) | `v3t-mask` |
| --- | --- | --- |
| Resolved | 299 / 500 (59.8%) | **372 / 500 (74.4%)** |
| Per-100 shard resolved (`tasks-100`, `s0`, `s1`, `s2`, `s3`) | 61, 59, 62, 52, 65 | **76, 71, 78, 67, 80** |
| Resolved in `<= 30k` / `<= 50k` output tokens | 157 / 276 | **334 / 368** |
| Patched / empty patch / hit 600 s budget | 376 / 124 / 211 | **495 / 5 / 33** |
| XML tool-call leak, tasks | 8 | **0** |
| Mean turns / mean wall | 36.4 / 436.7 s | **38.7 / 189.0 s (-56.7%)** |
| Mean output tokens (total across 500 tasks) | 34,666 (17.33M) | **13,765 (6.88M, -60.3%)** |
| Edit error rate / `web_search` calls | 24.1% (189/785) / 470 | **17.9% (216/1207) / 278** |
| By difficulty: `<15m`, `15m–1h`, `1–4h`, `>4h` | 144/194, 146/261, 8/42, 1/3 | **160/194, 193/261, 19/42, 0/3** |

Paired over all 500 tasks (10,000 bootstrap draws): `v3t-mask` minus fused base is **+14.6 percentage points** (+73 tasks; 95% CI **+10.8 to +18.4** points, +54 to +92 tasks; 87 tasks only `v3t-mask` solved, 14 only base solved, 285 both, 114 neither). Every 100-task shard improves by +12 to +16 points, the hardest multi-hour slice (`1–4 h`) jumps from 19.0% (8/42) to 45.2% (19/42), and `v3t-mask` wins or ties all 12 repositories (`django/django` 130→176/231, `sphinx` 24→31/44, `matplotlib` 17→22/34, `astropy` 12→16/22, `sympy` 50→54/75).

![Ablation of teacher reasoning masking and matched MTP step agreement](docs/assets/ablation-and-mtp.png)

**Matched tuned MTP draft head for `v3t-mask`.** Trained on 470 scrubbed sequences (389 base + 81 completed `v3t-mask` Mac runs; 248 train / 74 val / 148 test; 0 flagged hits in `mtp/scan_seqs.py`) against frozen hidden states extracted from merged `v3t-mask` (`train.py --train nonexpert --lr 2e-5 --kl 0.5`, best at epoch 3, 1.58 h on one H200, $9.15, `data/mtp/v3t-mask/result.json`):

| Matched MTP head (`v3t-mask` trunk) | Shipped head | Matched tuned head | Gain |
| --- | --- | --- | --- |
| Offline test acceptance (148 seqs) | 0.4731 | **0.6539** | +18.1 pts (CI +17.5 to +18.6) |
| Offline test tokens / draft round | 2.42 | **2.96** | +22.4% (step 2/3: .538/.299 → .809/.754) |
| Mac live acceptance (`llama-b12973` Q4_K_M + LoRA, 60 turns) | 0.5114 | **0.7528** | +24.15 pts (CI +22.1 to +26.3), 60/60 identical text |
| Mac live decode speed (A-B-A: before / matched / after) | 46.05 / 36.68 tok/s | **51.47 tok/s** | +11.8% cold / +40.3% warmed (+24.4% vs A-B-A mean) |

Exported to GGUF (`BF16`, `Q8_0`, `Q4_K_M`; `export.py verify` confirms 32/32 tensors and exact quant layout) and oMLX (`data/mtp/omlx/Qwen4-35B-A3B-oQ4e-mtp-v3t-mask`). Published: [wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) and [wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF).

## GPU runs (Daytona)

```sh
omp-env run DAYTONA_API_KEY -- python3 tools/gpu_box.py up train --ttl-hours 12   # spot 1x H200, ssh alias omplora-train
tools/box_sync.sh train && ssh -F "$OMP_LORA_SSH_DIR/train.conf" omplora-train 'cd /work/omp-lora && tools/box_setup.sh train'
/work/venv-train/bin/python train/train.py --train data/sft-v1/train.tokens.jsonl --val data/sft-v1/val.tokens.jsonl \
  --model /models/Qwen4-35B-A3B --out /work/runs/v1 --eval-every 50               # on the box
tools/serve_vllm.sh /work/adapters/v1                                              # on the box: base + adapter `lora`
python3 eval/nll.py --model lora                                                   # on the box: held-out NLL
ssh -F "$OMP_LORA_SSH_DIR/train.conf" -N -L 18000:127.0.0.1:8000 omplora-train  # laptop: tunnel to vLLM
python3 eval/replay.py --engine vllm --base-url http://127.0.0.1:18000/v1 --model lora --workers 16 \
  --windows data/sft-v1/val.jsonl --limit 200 --out data/eval/replay-vllm-<run>
python3 eval/compare.py data/eval/replay-vllm-base-lorasrv-v1 data/eval/replay-vllm-<run>
omp-env run DAYTONA_API_KEY -- python3 tools/gpu_box.py down train                # delete as soon as the evals finish
```

- `gpu_box.py` writes a cost receipt to `data/gpu/NAME.json`; record every sandbox in the spend ledger. GPU sandboxes bill until deleted, and stopping one deletes it. It writes each box's ssh config, with a short-lived token, to `$OMP_LORA_SSH_DIR/NAME.conf` (mode 0600; default `$HOME/.ssh/omp-lora`); `gpu_box.py ssh NAME` refreshes the token.
- Spot boxes can be reclaimed at any time, even minutes after start: ssh then closes with `closed by remote host` and `gpu_box.py ls` no longer lists the box. Rerun `up` and `box_sync.sh`; anything not yet copied to `/vol` is gone.
- When the 1Password CLI is locked (`error initializing client: authorization timeout`, for example while nobody is at the laptop), use `omp-env run --source keychain DAYTONA_API_KEY -- ...`.
- The volume `omp-lora` is mounted at `/vol` on every box. It accepts new files only: appending to or overwriting a file there fails with `EPERM`, and copies out of it lose the executable bit. `train.py` appends to `metrics.jsonl` and replaces `latest`, so keep `--out` on `/work` and copy each `ckpt-NNNNN/` to `/vol` as it lands; a preempted box loses `/work`.
- `box_sync.sh ROLE [NAME]` syncs to box `omplora-NAME` (default: ROLE), so two boxes of one role can run side by side; `SFT=data/<set>` picks the data set it copies (default `data/sft-v1`).
- Replay runs on the laptop through the tunnel, so the val windows stay local; only token ids go to the box.
- Compare an adapter with the base model served by the same LoRA-enabled server: enabling LoRA changes the base model's kernels (the QSA indexer projection stays unfused).
- `eval/nll.py` should match the trainer's eval loss on the same windows; a gap means vLLM applies the adapter differently from PEFT.

### v1 results (2026-12-05)

Two adapters on `sft-v1` (2,395 train windows of at most 20,480 tokens, one epoch, lr 1e-4): `v1` is rank 32 on the attention and linear-attention projections (28.5M params, 150 steps of 16 windows, the Unsloth trainer of commit `03e7702`); `epoch1` is rank 16 on those plus the shared-expert MLP (19.2M params, 599 steps of 4 windows, `train/train.py`). Both served by vLLM bf16 on one H200. Replay deltas are paired by turn against the base model on the same server, with 95% window-bootstrap intervals; a repeat base run moved every rate metric by at most 1 point on the general slice. `train/train.py` replaced the Unsloth trainer because it reached a lower held-out NLL with fewer parameters and less GPU memory (88.6 vs 106.8 GiB peak).

| Metric | Base | v1 (r32) | epoch1 (r16) |
| --- | --- | --- | --- |
| Held-out NLL, 48 val windows (token mean) | 0.603 | 0.543 | 0.534 |
| Invalid calls, general slice (791 turns) | 2.7% | 0.3% (-2.3 [-3.6, -1.1]) | 1.1% (-1.5 [-2.8, -0.3]) |
| Output tokens per turn, general slice | 425 | 338 | 306 |
| Same tool as teacher, general slice | 60.8% | 62.8% | 59.8% |
| Cut at max tokens, general slice | 0 | 0 | 8 of 820 |
| Invalid edit calls, edit slice (171 turns) | 4.0% | 0.9% | 0.0% (-4.0 [-7.8, -1.0]) |
| Ungrounded edits, edit slice | 4.0% | 2.8% | 0.0% (-4.0 [-7.5, -1.0]) |
| Same tool as teacher, edit slice | 56.1% | 59.6% | 64.3% (+8.2 [+0.6, +15.3]) |

Runs: `data/runs/v1/`, `data/runs/gpu-epoch1/runs/epoch1/`, `data/eval/replay-vllm-{base-lorasrv-v1,v1,epoch1-r16}{,-edit}`; checkpoints 20, 40, and 60 of `v1` are in `data/eval/replay-vllm-v1-ck*`. The general slice has only about 30 edits, so its edit rates swing by 10 points between repeat base runs. Spend ledger: `data/daytona/ledger.md`.

### v3 results (2026-12-05)

`v3` answers a review of `epoch1`: 739 of the 2,500 `sft-v1` training windows started mid-segment with no context, compaction-anchored windows lacked the user request, and an edit weight of 2.0 skewed sampling toward edits. `sft-v3` anchors every window on its request (see Windows above), lowers `--edit-bonus` to 0.5, and adds the remote-worker sessions: 3,834 train windows of at most 20,480 tokens (59.1M tokens, 3.79M trained). Training used `train/train.py` with the `epoch1` settings (rank 16, alpha 32, attention, linear-attention, and shared-expert projections, lr 1e-4, 4 windows per step) for one epoch: 959 steps in 4.3 h on one H200 spot box (15.9 s/step, 88.6 GiB peak). Trainer eval loss on 16 val windows fell from 0.623 to 0.562.

On `sft-v3` val (200 windows, request-anchored like training), served by one vLLM bf16 server with all arms loaded; deltas are paired by turn against base with 95% window-bootstrap intervals:

| Metric | Base | epoch1 | v3 |
| --- | --- | --- | --- |
| Held-out NLL, 197 val windows (token mean) | 0.638 | 0.581 | 0.581 |
| Turns with only valid calls, general slice (726 turns) | 97.1% | 98.9% (+1.8 [+0.3, +3.3]) | 99.3% (+2.2 [+0.9, +3.6]) |
| Invalid calls, general slice | 2.5% | 1.1% | 0.6% (-1.9 [-3.1, -0.7]) |
| Ungrounded edits, general slice (37 base edit turns) | 24.3% | 2.0% | 4.2% (-20.2 [-34.9, -7.4]) |
| Same tool as teacher, general slice | 58.8% | 61.4% | 61.3% (+2.5 [-1.1, +6.1]) |
| Output tokens per turn, general slice | 439 | 299 | 301 (-138 [-186, -90]) |
| Cut at max tokens, general slice (738 turns) | 0 | 1 | 0 |
| Turns with only valid calls, edit slice (178 turns) | 92.1% | 99.4% | 98.9% (+6.7 [+2.6, +11.3]) |
| Invalid edit calls, edit slice | 9.5% | 0.8% | 1.6% (-7.9 [-14.7, -2.0]) |
| Same tool as teacher, edit slice | 55.1% | 65.7% | 67.4% (+12.4 [+6.2, +18.7]) |
| Output tokens per turn, edit slice | 381 | 295 | 284 (-96 [-180, -27]) |

Checkpoints 300 and 600 reached NLL 0.589 and 0.583; 600 already matched the final adapter on the replay metrics. Paired against `epoch1`, `v3` shows no significant difference on any metric of either slice. 128 of the 200 val windows carry their request across a compaction; on their 484 turns `v3` made 2 ungrounded edits in 34 and base 3 in 21, with no cut-off replies. No session group of any val set appears in the `sft-v1` or `sft-v3` training sets.

Cross-check on the legacy `sft-v1` val (200 windows built by the old rule, so some start mid-task with no context), base rerun on the same server:

| Metric | Base | v3 |
| --- | --- | --- |
| Turns with only valid calls, general slice (796 turns) | 98.2% | 99.4% (+1.1 [+0.1, +2.2]) |
| Invalid calls, general slice | 1.6% | 0.6% (-1.0 [-2.0, -0.1]) |
| Ungrounded edits, general slice (28 base edit turns) | 7.1% | 15.8% (+8.6 [-0.5, +20.0]) |
| Output tokens per turn, general slice | 439 | 311 |
| Cut at max tokens, general slice (820 turns) | 0 | 3 |
| Same tool as teacher, edit slice (166 turns) | 55.4% | 63.3% (+7.8 [+2.4, +13.7]) |
| Output tokens per turn, edit slice | 463 | 329 |

The three cut-off replies (16,384 tokens of text, no call) all come on windows whose trained turn follows the system prompt and first user turn directly, a shape `sft-v3` no longer trains on or produces. The six ungrounded `v3` edits (base: two) sit on windows with zero to six context messages, where the reads that would supply tags were cut off.

Runs: `data/runs/v3/` (metrics, log, checkpoints 300, 600, 959), `data/eval/replay-vllm-v3val-{base,epoch1,ck300,ck600,v3}{,-edit}`, `data/eval/replay-vllm-v1val-{base,v3}{,-edit}`. Serving the adapter on the Mac: `data/mac-lora/REPORT.md`.

### Mac on-device check of v3 (2026-12-05)

**Verdict: serve v3 at half strength, or 0.4 when multi-clause requests matter.** At scale 0.5 it matches base's pass rate on both suites (92/96 against 93/96 over three rounds each) and cuts output tokens by about half and wall time by about 40%. Its one known weakness is that it sometimes skips reasoning and drops part of a multi-clause request (below); scale 0.4 kept that task in 6 of 6 runs at about 30% fewer tokens than base (one round per suite, see the sweep below). At full strength it regresses live agentic runs, which replay did not predict. These are llama.cpp Q4_K_M + MTP numbers only; oMLX has short-context speed and a tool-call smoke test so far.

```sh
llama-server ... --lora data/mac-lora/gguf/lora-v3-merged-f16-s0.5.gguf   # scale baked in; the qwen4-eval command otherwise unchanged
llama-server ... --lora-scaled data/mac-lora/gguf/lora-v3-merged-f16.gguf:0.5   # same model, runtime scale
```

The baked adapters come from `tools/lora_adapters.py`: `merge-qkv-gate` turns the stock converter's output into a GGUF llama.cpp accepts (see `data/mac-lora/REPORT.md`, Blocker 1), and `bake-scale` multiplies the GGUF `adapter.lora.alpha` or the PEFT `lora_alpha` by the scale (`data/runs/v3/ckpt-00959-s0.5` has `lora_alpha` 16 for rank 16), so every engine serves the tested strength with no scale flag. A 200-token greedy sample from the s0.5 GGUF at scale 1 matched the original at runtime scale 0.5 exactly and differed from base. The llama.cpp converter gap is [ggml-org/llama.cpp#33843](https://github.com/ggml-org/llama.cpp/issues/33843).

Setup: the `qwen4-eval` llama-server (llama.cpp b12973, `Qwen4-35B-A3B-Q4_K_M` plus the MTP draft, `-c 98304 -np 1`) with the adapters converted to GGUF (`data/mac-lora/gguf/lora-{v3,epoch1}-merged-f16.gguf`, see `data/mac-lora/REPORT.md`). Every arm runs on one server process; `POST /lora-adapters` sets each adapter's scale, 0 for base. Hard suite, full harness, rounds alternating arms so arms see similar background load.

| Metric, hard suite per round (12 tasks) | Base (4 rounds) | v3 scale 1 (3 rounds) | v3 scale 0.5 (3 rounds) | epoch1 scale 1 (1 round) |
| --- | --- | --- | --- | --- |
| Tasks passed | 47/48 | 27/36 | 35/36 | 11/12 |
| Assistant turns | 79 | 189 | 88 (+11% [-3, +26]) | 105 |
| Tool calls / tool errors | 84 / 7.5 | 203 / 68 | 91 / 12 | 113 / 29 |
| Output tokens | 37.9k | 43.9k | 19.7k (-48% [-67, -30]) | 25.0k |
| Wall time | 18.1 min | 29.1 min | 10.7 min (-41% [-63, -16]) | 19.1 min |
| MTP draft acceptance | 45% | 51-54% | 44-48% | 47% |

Intervals for scale 0.5 are 95% bootstraps over the 12 tasks of the change in per-task means against base; output tokens fell on 11 of 12 tasks, and so did wall time. Wall time compares runs made at different hours (base rounds 0-2 earlier in the day), so the time-matched base round 3 (14.3 min, between the scale 0.5 rounds at 9.6 and 6.1 min) is the cleaner reference. Decode speed was 36-53 tok/s across all arms, so wall time follows output tokens and turns.

| Metric, core suite per round (20 tasks, 3 rounds each) | Base | v3 scale 0.5 |
| --- | --- | --- |
| Tasks passed | 58/60 | 57/60 |
| Assistant turns | 99 | 115 (+16% [+3, +32]) |
| Tool errors | 3.7 | 5.0 |
| Output tokens | 20.2k | 10.4k (-49% [-54, -41]) |
| Wall time | 7.3 min | 4.4 min (-40% [-47, -29]) |

Output tokens fell on all 20 core tasks and wall time on 19. Core rounds alternated arms within one hour, so wall time is time-matched. Base's two core failures were on different tasks (`regex-validator`, `multi-edit-one-file`); all three scale 0.5 failures were `nested-indent-fix`, where it implemented "delete at zero" but not "raise KeyError when removing more than in stock", in 490-650 output tokens against base's 1.8-2.9k. Twice it reported its own check as passing; in round 2 that check never exercised the missing clause. A follow-up probe of that task, 5 runs per scale: scale 0.5 passed 4/5 (failure again at 544 tokens), scale 0.25 5/5, base 5/5. Combined, 4/8 at 0.5 against 8/8 for base (Fisher p = 0.08).

| Edit-slice replay, 50 v3 val windows (78 turns) | Base | v3 scale 1 | v3 scale 0.5 |
| --- | --- | --- | --- |
| Turns with only valid calls | 97.4% | 97.4% (+0.0 [-5.1, +5.2]) | 97.4% (+0.0 [-5.1, +5.3]) |
| Same tool as teacher | 59.0% | 75.6% (+16.7 [+7.2, +26.3]) | 75.6% (+16.7 [+6.9, +27.8]) |
| Ungrounded edits | 4.2% | 0.0% | 4.5% |
| Output tokens per turn | 357 | 308 | 343 |

At 4 bits base already makes valid calls on 97.4% of these turns, so the bf16 validity gain has no room here; tool choice still moves toward the teacher's.

At full strength v3 lost `hard-ini-parser` (0/3 against 2/3 in the same rounds), `hard-root-cause` and `hard-write-tests` (1/3 each), `hard-distant-bug` and `hard-perf-dedupe` (2/3 each); failing runs ran 30 to 61 turns. It imitates the teachers' process and environment: `eval` 111 times (base 9 in three rounds), `todo` 52 (base 0), and calls shaped like the training sessions' environment: 9 writes to a made-up `ssh://` host, 3 reads of `skill://` paths, 17 paths under an `agent/scratchpad` directory. The host name appears in no training window; the habit of writing to `ssh://` hosts does (623 of 4,000 windows), so the adapter learned the pattern rather than a literal. At scale 0.5 none of those environment calls appear (`todo` 7, `eval` 21 in three rounds). The adapter is intact: `llama-perplexity` on three detokenized v3 val windows gives 23.1 for base, 9.9 for v3, and 7.7 for epoch1.

Teacher-forced replay scores one turn on the teacher's own history, so it cannot see how errors compound once the model follows its own trajectory. The live suites gate any adapter or scale from here on.

Scale sweep (one hard round, one core round, and a 5-run `nested-indent-fix` probe per scale; scale 0.5 and base are the per-round means above):

| Per round | Base | 0.35 | 0.4 | 0.5 |
| --- | --- | --- | --- | --- |
| Hard tasks passed | 11.75/12 | 12/12 | 12/12 | 11.7/12 |
| Hard output tokens | 37.9k | 35.0k | 27.0k | 19.7k |
| Hard assistant turns | 79 | 92 | 104 | 88 |
| Core tasks passed | 19.3/20 | 19/20 | 19/20 | 19/20 |
| Core output tokens | 20.2k | 16.4k | 13.8k | 10.4k |
| `nested-indent-fix`, probe plus core round | 8/8 | 4/6 | 6/6 | 4/8 |

Scale 0.4 is the first scale that both keeps the two-clause task (6/6) and cuts tokens (-29% hard, -32% core); 0.5 cuts the most and drops that task half the time. 0.35 sits closer to base than to 0.4 in one round each, so differences between neighbouring scales are within round-to-round noise; only the trend from 0.4 to 0.5 (fewer tokens, more skipped clauses) is consistent with the earlier rounds. Serve 0.5 for the largest savings, 0.4 when multi-clause requests matter more than tokens. Wall times for 0.35 and 0.4 are not comparable: those rounds ran while the RFT task pool's test suites were building on the same machine. The 0.35 and 0.4 GGUFs with the scale baked in are `data/mac-lora/gguf/lora-v3-merged-f16-s{0.35,0.4}.gguf`.

Runs: `data/eval/mac-hard-{base-r0..r3,v3-r0..r2,v3half-r0..r2,epoch1-r0,v3s0.35-r0,v3s0.4-r0}`, `data/eval/mac-core-{base,v3half}-r{0,1,2}`, `data/eval/mac-core-v3s{0.35,0.4}-r0`, `data/eval/mac-probe-nif-s{0.5,0.4,0.35,0.25,0}`, `data/eval/replay-mac-v3val-{base,v3,v3half}-edit`; server logs, phase marks (log line offsets per arm), and the driver scripts in `data/eval/mac-logs/`.

### Long context on the Mac (2026-12-05)

`tools/bench_context.py llama omlx` measures prefill and decode at 4k, 16k, 32k, and 64k prompt tokens for base and the baked v3 adapter at scale 0.5, MTP on, greedy, 256 new tokens, no prompt cache, 2 rounds per cell. The prompt is public source text (llama.cpp's `gguf-py`) plus one question. Ranges are the two rounds.

| Engine, arm | Prefill tok/s 4k | 16k | 32k | 64k | Decode tok/s 4k | 64k |
| --- | --- | --- | --- | --- | --- | --- |
| llama.cpp Q4_K_M, base | 979–1,008 | 724–781 | 521–592 | 475–629 | 68 | 36–39 |
| llama.cpp Q4_K_M, v3 s0.5 | 675–681 | 646–648 | 623–625 | 604–607 | 42–48 | 42–46 |
| oMLX oQ4e, base | 1,971–2,241 | 1,680–1,805 | 1,717–1,733 | 1,696–1,732 | 50–58 | 43–62 |
| oMLX oQ4e, v3 s0.5 | 2,180–2,914 | 1,840–1,905 | 1,807–1,818 | 1,635–1,701 | 48–58 | 25–36 |

- oMLX prefills about 3 times faster than llama.cpp at 32k and 64k, so it reaches the first token of a 64k prompt in about 38 s against 105 to 140 s.
- llama.cpp prefill with the adapter is flat near 600–680 tok/s at every length, about a third below base at 4k and level with base from 32k. Its MTP draft acceptance stays at 0.46–0.57 at every length, with or without the adapter.
- Decode varies by up to 2x between the two rounds of one cell, so it supports no arm or engine ordering. The laptop was in normal use during the run.

Results: `data/mac-lora/results/context-{llama,omlx}.json` with server logs.

## MTP draft head (`mtp/`)

Qwen4 ships a multi-token-prediction head that llama.cpp and oMLX use as a speculative draft. `mtp/` fine-tunes that head on the model's own OMP agent outputs so its drafts agree with the trunk more often; the trunk and its output are unchanged (greedy text matched the shipped-draft runs on every replayed turn).

```sh
uv run mtp/data.py eval --out data/mtp/seqs.jsonl                                          # OMP session turns -> scrubbed token sequences, split by task
uv run mtp/scan_seqs.py                                                                    # privacy gate: decodes every sequence, exits 1 on any marker hit
/work/venv-train/bin/python mtp/extract_h.py --out /work/mtp-h --model /models/Qwen4-35B-A3B   # on the box: frozen trunk states
/work/venv-train/bin/python mtp/train.py train --cache /work/mtp-h --train nonexpert --out /work/mtp-runs/RUN
/work/venv-train/bin/python mtp/train.py eval --cache /work/mtp-h --splits val,test --out RESULT.json --head HEAD
python3 mtp/measure_live.py run llama --tag scrubbed --draft data/mtp/gguf/tuned-scrubbed/mtp-tuned-Q4_K_M.gguf   # on the Mac
```

Exact arguments are in `mtp/FEASIBILITY.md` and `mtp/MEASURE.md`. Training data: 389 OMP sessions (207 train sequences) rendered from privacy-scrubbed text (`mtp/scrub.py`: home path, username, private hosts, custom agent names, emails and paths outside the repo are rewritten before tokenizing), and `mtp/scan_seqs.py` finds no marker in any decoded training target or context. The first tuned head was trained on unscrubbed sequences, carried the owner's home path in its training targets, and is not published; the numbers below are the scrubbed retrain with the same recipe. 6 epochs on one H200 (1.42 h of box time with weights download and extraction); the best checkpoint is epoch 6.

| Held-out agent turns | Shipped head | Tuned head (scrubbed) |
| --- | --- | --- |
| Offline acceptance (122 sequences, 10 tasks) | 0.478 | 0.657 (+0.160 to +0.190, 95% CI over tasks) |
| Offline tokens per draft round | 2.44 | 2.97 (+22%) |
| llama.cpp b12973 live acceptance, `--spec-draft-n-max 3` (60 turns) | 0.513 | 0.747 |
| llama.cpp decode tok/s | 48.8, 45.0 (two runs) | 57.9, 57.3 (+19% and +27%) |
| oMLX 0.8.5 tokens per verify cycle (30 turns) | 2.07 | 2.51 (+21%) |
| oMLX decode tok/s | 60.3 | 60.5 (+0.2%, CI -2.6% to +3.1%) |

- All of the gain is at draft steps 2 and 3; step 1 agreement does not move (-0.002 offline). In oMLX, step 2 acceptance goes from 0.61 to 0.82 and step 3 from 0.31 to 0.78.
- Draft depth 3 (`--spec-draft-n-max 3`, as in every measurement above) was the fastest with the first tuned head on llama.cpp: depth 2 decoded 10% slower, depth 4 7% slower, and depth 5 12% slower. Table in `mtp/MEASURE.md` section 3; the sweep was not repeated for the scrubbed head.
- The two shipped runs on llama.cpp differ by 8% in speed (14% in the earlier session), so the llama.cpp speedup is about +19% to +27%. Acceptance is deterministic and matched to the token across reruns. The oMLX decode gain measured with the first tuned head (+10%) did not reproduce in this session: shipped decoded 60.3 tok/s against 55.7 before, and neither tuned head separates from it (58.8 and 60.5, CI spans zero) while tokens per cycle rise 21% to 26%. Other processes were running on the Mac, so treat oMLX decode speed as unresolved.
- The val split has 5 tasks and the test split 10, and the live check above replays prompts greedily. Greedy text matched the shipped-draft runs on 60/60 llama.cpp turns and 30/30 oMLX turns for the scrubbed head.
- **End-to-end on oMLX (2026-12-06).** The full OMP harness ran the core suite (20 tasks) on oMLX 0.8.5 with `Qwen4-35B-A3B-oQ4e`, 3 rounds alternating the tuned (scrubbed) and shipped heads, one fresh server per run, prefix cache on (profile `qwen4-eval-omlx`, port 18091). This is the first live agent eval on oMLX in this repo.

  | Core suite, 3 rounds | Shipped head | Tuned head |
  | --- | --- | --- |
  | Passed | 58 / 60 | 56 / 60 |
  | Tokens per verify cycle | 2.15, 2.25, 2.20 | 2.58, 2.61, 2.65 (+19%) |
  | Draft acceptance, steps 2 / 3 | 0.53 / 0.27 | 0.77 / 0.71 |
  | Decode tok/s, per round | 46.9, 37.8, 50.9 | 47.0, 37.1, 54.4 |
  | Wall time, 60 runs | 1,546 s | 1,496 s |

  The gap is `answer-callers`, which the tuned arm failed twice; `regex-validator` failed twice in each arm. The harness samples rather than decoding greedily, and pass counts move by a task or two between rounds of the same arm, so the two-task gap is within noise. Tokens per cycle rise as in the replay, but decode speed moved 37 to 54 tok/s between rounds of the same head, so a few percent of speed is not resolvable here; on oMLX the tuned head is a draft-agreement gain without a demonstrated speed gain. Decode tok/s is completion tokens over request time minus time to first token, from the server log. Summary: `data/eval/omlx-core-summary.json`; runs `data/eval/omlx-core-{tuned,shipped}-r{0,1,2}`.
- **Published.** GGUF draft for llama.cpp: [wolfiesch/Qwen4-35B-A3B-mtp-tuned-GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-mtp-tuned-GGUF). oMLX model with the tuned head: [wolfiesch/Qwen4-35B-A3B-oQ4e-mtp-tuned](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-oQ4e-mtp-tuned). Both are the scrubbed retrain.
- A head tuned against base must be retrained against base plus a LoRA before serving them together: rerun `extract_h.py` with the merged model as `--trunk` (about 7 min), then `train.py` (about 1 h).
