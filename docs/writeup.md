# Teaching a local model to drive OMP: what a LoRA on real agent sessions did and did not do

Qwen4-35B-A3B already completes small OMP coding tasks: base passes 93 of 96 live runs in this repo's eval. What it lacks is economy. Per task it takes 5.3 turns and about 1,900 output tokens where a stronger hosted model takes 3.3 turns and about 400. This project trained a LoRA on real OMP sessions to close that gap, measured it two ways, and found that the cheap measurement and the expensive one disagree.

| Result | Number | Scope |
| --- | --- | --- |
| Live hard suite, adapter at half strength vs base | 35/36 vs 47/48 passed; output tokens -48%, wall time -41% | llama.cpp Q4_K_M + MTP draft, M5 Pro 64 GB, 3 to 4 rounds of 12 tasks |
| Live core suite, same | 57/60 vs 58/60 passed; output tokens -49%, wall time -40% | same, 3 rounds of 20 tasks |
| Live hard suite, adapter at full strength | 27/36 passed (base 47/48) | same |
| Teacher-forced replay, full strength | invalid calls 2.5% to 0.6%, output tokens per turn 439 to 301 | vLLM bf16, 726 turns of held-out sessions |
| Training cost | 4.3 h on one H200 spot box | one epoch, 3,834 windows |
| Public RFT adapter on 3 unseen repos | 184/240 vs 178/240 passed (+2.5 points, CI -2.1 to +7.5) | vLLM bf16, 60 held-out bug-repair tasks x 4 |
| Public RFT adapter, Mac core suite | 59/60 vs 57/60 passed, every JavaScript, TypeScript, and Go run included | llama.cpp Q4_K_M, 3 rounds of 20 tasks |
| Tuned MTP draft head | live draft acceptance 0.513 to 0.754; decode +7% to +27% (llama.cpp), +10% (oMLX) | M5 Pro 64 GB, 60 held-out agent turns |

## 1. The pipeline

1. `extract.py` turns OMP session logs into tool-calling segments: active branch only, compactions split into segments that replay the kept tail as context, secrets scrubbed, home directories replaced with `~`, sessions that touch personal-account tools dropped whole.
2. `tools/capture_prompts.py` records the system prompt and tool schemas the installed OMP actually sends, per agent type, so training windows carry current prompts instead of whatever a months-old log kept.
3. `build_sft.py` cuts 16k to 24k-token windows around turns worth training: only turns from the stronger models get loss weight, calls must validate against the current schema and OMP's own `edit` parser, an edit whose anchors never appeared earlier in the window gets weight 0, and every window opens on the user request it serves.
4. `train/format.py` encodes windows with Qwen4's own chat encoder; `train/train.py` trains a rank-16 PEFT LoRA (19M parameters) on attention, linear-attention, and shared-expert projections with loss on trained tokens only.
5. Two evals: teacher-forced replay of held-out turns (`eval/replay.py`), and live agentic suites that run headless OMP end to end on fixture repos with hidden tests (`eval/run.py`).

## 2. Replay said yes

On 200 held-out windows the adapter made fewer invalid calls (2.5% to 0.6%), chose the teacher's tool more often on edit turns (55% to 67%), almost eliminated edits anchored to tags it had never seen (24% to 4%), and wrote a third fewer tokens per turn. Every interval excluded zero. A second adapter trained on 1.5 times more windows tied the first on every metric, so more of the same data was not going to help.

## 3. Live runs said not at full strength

Served on a laptop at 4 bits, the full-strength adapter passed 27 of 36 hard-suite runs where base passed 47 of 48. Failing runs went 30 to 61 turns. The adapter had learned the teachers' working environment along with their habits: it called `eval` 111 times in three rounds (base 9), kept todo lists base never keeps, and wrote to a made-up `ssh://` host because a sixth of the training windows show writes to remote hosts. Replay could not see this. It scores one turn on the teacher's own history, so a model that drifts into an unfamiliar loop never gets the chance to.

At half strength the environment calls disappeared and the efficiency stayed: pass rate matched base within one run on both suites, while output tokens and wall time fell by about 40 to 50%. Decode speed was the same for every arm, so the time saved is tokens and turns not generated.

The half-strength adapter has one recurring weakness. On a task with a two-clause requirement it implemented the first clause and skipped the second in 4 of 8 runs (base 8 of 8), each time in about 500 tokens where base spent 2,000 to 3,000. It thinks less, and occasionally too little.

Strength is a dial between economy and care. One round per suite at other scales:

| Scale | Hard output tokens | Core output tokens | Two-clause task kept |
| --- | --- | --- | --- |
| 0 (base) | 37.9k | 20.2k | 8/8 |
| 0.4 | 27.0k (-29%) | 13.8k (-32%) | 6/6 |
| 0.5 | 19.7k (-48%) | 10.4k (-49%) | 4/8 |

Pass rates stayed within one task of base at every scale tried between 0.35 and 0.5. Scale 0.4 is the safe setting, 0.5 the cheap one.

## 4. Privacy: personal sessions make a personal adapter

An audit of the training windows (`tools/privacy_audit.py`) counted how often private material appears, and where:

| Marker | Windows containing it | In trained turns |
| --- | --- | --- |
| Private project names | 93% | 77% |
| Home directory paths | 99% | 45% |
| Private host names | 58% | 24% |
| Custom agent names | 99% | 6% |
| `skill://` paths | 4% | 3% |

These adapter weights stay private. The pipeline itself is safe to share: everything owner-specific moved into a gitignored `privacy.local.json`, and `tools/public_export.py` checks an export of the tracked tree against those markers and fails on any hit.

## 5. Making an adapter portable across engines

- **llama.cpp.** The stock `convert_lora_to_gguf.py` emits separate LoRA tensors for the linear-attention `qkv` and `gate` projections, but the Qwen4 GGUF stores them as one merged tensor, so llama.cpp refuses the adapter. `tools/lora_adapters.py merge-qkv-gate` combines each pair into one rank-2r LoRA: `A = [A_qkv; A_gate]`, `B = blockdiag(B_qkv, B_gate)`, scaled for llama.cpp's `alpha / rank`. The converter gap is reported upstream.
- **Scale.** Serving at half strength needs a flag every engine spells differently. `tools/lora_adapters.py bake-scale` writes the scale into the adapter itself (`lora_alpha` 32 to 16 for rank 16 in PEFT, the `alpha` field in GGUF), so the same files serve at the tested strength on vLLM, oMLX, and llama.cpp with no extra flags. On llama.cpp, a 200-token greedy sample from the baked GGUF at scale 1 is identical to the original at runtime scale 0.5, and differs from base.
- **oMLX** loads the PEFT directory directly; **mlx-lm** needs a key rename and transpose.

## 6. Public RFT: the model's own trajectories in a clean environment

Section 3's diagnosis points at the fix: train on what Qwen4 itself does when it succeeds, in an environment with nothing personal to copy. `rft/` builds that loop on public code.

- **Tasks.** Ten MIT or BSD Python libraries pinned at exact commits. Each task injects one mutation the library's own test suite catches and asks the agent to fix the library without touching tests. Seven repos (213 tasks) train; three disjoint repos (60 tasks) are held out.
- **Rollouts.** Stock OMP (the pinned release binary, default profile, fresh home per run) inside a deny-by-default macOS sandbox: the workdir is the only writable path, the network reaches only the local inference relay, and the owner's sessions are unreadable. 852 rollouts against base on one H200 passed 74.5%.
- **Selection and training.** Keep up to two passing rollouts per task with zero tool errors, no loops, and every edit anchored to tags the run had seen; 231 windows, 1.18M trained tokens, including Qwen4's own `<think>` blocks. Two epochs took 59 minutes. Validation loss barely moved (0.3857 to 0.3786), as expected for data the model already generates.
- **Held-out.** On the three unseen repos, 4 reps per task, the adapter passed 184 of 240 runs against base's 178. The paired difference is +2.5 points with a 95% interval of -2.1 to +7.5: no overfit to the training repos, and no measurable gain either. Almost every failure in both arms was a run cut off at the 300 s budget.
- **Other languages.** The training tasks are all Python. On the Mac core suite (llama.cpp Q4_K_M, 3 rounds of 20 tasks) the adapter passed 59 of 60 runs against base's 57, including every JavaScript, TypeScript, and Go run, with 7% fewer output tokens.

The public adapter carries no private material by construction and costs nothing in held-out pass rate. One round of rejection sampling on 213 tasks does not lift pass rate; the next steps are more rounds on the adapter's own rollouts, harder tasks where base passes less often, and preference training on the 205 pass/fail pairs already exported.

## 7. A better draft head instead of a second adapter

Qwen4's multi-token-prediction head drafts tokens for speculative decoding in llama.cpp and oMLX; the trunk verifies them, so output is unchanged and only speed depends on the head. `mtp/` fine-tunes that head (51.5M of its 858.6M parameters, the non-expert ones) to predict the trunk's own next tokens on recorded OMP sessions, from cached trunk hidden states, in 2.24 h of H200 time.

| Held-out agent turns | Shipped head | Tuned head |
| --- | --- | --- |
| Offline acceptance | 0.478 | 0.657 |
| llama.cpp live acceptance, draft depth 3 | 0.513 | 0.754 |
| llama.cpp decode tok/s | 46 to 54 | 58 |
| oMLX tokens per verify cycle | 2.06 | 2.68 |
| oMLX decode tok/s | 55.7 | 61.4 |

All of the gain is at draft steps 2 and 3. Raising the draft depth with the better head does not help: on llama.cpp, depth 3 decodes faster than 2, 4, or 5. Unlike an adapter, the head cannot change what the agent does, so it needs no live-suite gate.

## 8. Long context on the Mac

At 32k to 64k prompt tokens oMLX prefills about 3 times faster than llama.cpp (about 1,700 against 475 to 625 tok/s), so a 64k-token agent context reaches its first token in about 38 s against 105 to 140 s. A LoRA on llama.cpp holds prefill flat near 600 to 680 tok/s at every length, a third below base at 4k and level with it from 32k. MTP acceptance stays between 0.46 and 0.57 at every length. Decode speed varied up to 2x between identical rounds on a laptop in normal use, so it supports no ordering.

## 9. Lessons

- Teacher-forced replay is a fine filter and a poor gate. It ranks data and checkpoints cheaply, but only live multi-turn runs catch compounding errors. Gate every adapter and scale on the live suites.
- Off-policy SFT copies the teacher's environment, not just its skill. Down-weighting the adapter is a blunt fix. Training on the model's own successful trajectories in a clean environment removes the leak (section 6), but one round of rejection sampling kept pass rate level rather than raising it.
- A saturated benchmark hides capability changes. With base at 97%, only cost metrics can move; a harder task pool is needed to show pass-rate gains.
- Speed work on the inference side pays without a behavior gate. A tuned draft head changes no output token, so its gain needs only a speed measurement, not a live-suite pass-rate check.

## Notes

Engine scope: the live multi-turn numbers in sections 3 and the top table come from llama.cpp b12973 with `Qwen4-35B-A3B-Q4_K_M` and its MTP draft, one slot, 98,304-token context, on an M5 Pro with 64 GB, except the public RFT held-out runs (section 6), which ran stock OMP against vLLM bf16 on one H200 with 32 concurrent agents. oMLX and mlx-lm adapter results are short-context decode speed and a tool-call smoke test only. Replay numbers come from vLLM bf16 on one H200.

The MTP head numbers replay recorded agent prompts greedily on one server process per arm, 60 turns from 10 held-out tasks; an end-to-end agent run with the tuned head was not measured.

Wall-time comparisons for the hard suite mix runs made at different hours; the time-matched base round gives a smaller but still clear saving (14.3 min against 6.1 to 9.6 min). Core-suite rounds alternated arms within one hour.

The two-clause failure rate (4 of 8 against 8 of 8) has Fisher p = 0.08; it is a warning, not an established effect.

Baked scale on vLLM and oMLX: both derive the LoRA scale from `lora_alpha / r` in `adapter_config.json` (checked in their loaders); no generation test was run on those engines with the baked adapter.

Raw runs, logs, and per-task results are listed in the README sections they come from.
