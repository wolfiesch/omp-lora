# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.8", "transformers==5.26.*", "peft>=0.17", "safetensors"]
# ///
"""Sigmoid DPO on top of a LoRA adapter for Qwen4-35B-A3B, on pairs from train/dpo_pairs.py.

Policy: the base model plus the LoRA adapter in `--init-adapter` (trainable). Reference: the same
adapter, frozen: its sequence log-probabilities are computed once before training and cached in
`OUT/ref.jsonl` (no second copy of the model). A sequence's log-probability is the sum over its
trained tokens (the assistant turns, think blocks included), computed with train/train.py's
chunked LM head and activation checkpointing, so no full-vocabulary logits tensor is built.

Loss per pair: -log sigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r))), averaged over the
`--grad-accum` pairs of a step. The two sequences of a pair are never in memory together:
a no-grad pass gives the current pi_c and pi_r, which fix the per-pair coefficient
beta * sigmoid(-z), and then each side runs forward and backward on its own, weighted by that
coefficient. The gradient is the exact gradient of the DPO loss.

Checkpoints: `OUT/ckpt-NNNNN/` (adapter + optimizer), `OUT/latest`; a rerun with the same `--out`
resumes. `--adapter-out` receives the final adapter alone (adapter_config.json +
adapter_model.safetensors), in the same PEFT layout and target modules as the init adapter.

Usage:
  python train/dpo.py --pairs data/rft/dpo/pairs.tokens.jsonl --model /models/Qwen4-35B-A3B \\
      --init-adapter /vol/runs/rft-public/ckpt-00114 --out /vol/track2/dpo-run --adapter-out /vol/track2/rft-dpo
  uv run train/dpo.py --tiny --pairs ... --out /tmp/dpo-tiny --crop 256   # CPU smoke
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as base  # train/train.py

IGNORE = base.IGNORE


@dataclass
class Pair:
    id: str
    task: str
    split: str
    chosen: base.Window
    rejected: base.Window

    @property
    def longest(self) -> int:
        return max(self.chosen.ids.numel(), self.rejected.ids.numel())


def window(
    id_: str, ids: list[int], labels: list[int], crop: int
) -> base.Window | None:
    if (
        crop and len(ids) > crop
    ):  # test-only: keep the tail, where the trained turns are
        ids, labels = ids[-crop:], labels[-crop:]
    lab = torch.tensor(labels[1:], dtype=torch.long)
    pos = (lab != IGNORE).nonzero().squeeze(1)
    if pos.numel() == 0:
        return None
    return base.Window(id_, torch.tensor(ids, dtype=torch.long), pos, lab[pos])


def load_pairs(path: str, max_len: int, crop: int) -> tuple[list[Pair], int]:
    pairs, dropped = [], 0
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            if (
                max_len
                and max(len(rec["chosen_ids"]), len(rec["rejected_ids"])) > max_len
            ):
                dropped += 1
                continue
            c = window(rec["id"] + "/c", rec["chosen_ids"], rec["chosen_labels"], crop)
            r = window(
                rec["id"] + "/r", rec["rejected_ids"], rec["rejected_labels"], crop
            )
            if c is None or r is None:
                dropped += 1
                continue
            pairs.append(Pair(rec["id"], rec["task"], rec["split"], c, r))
    return pairs, dropped


@torch.no_grad()
def logp(core, win: base.Window, device, chunk: int) -> float:
    """Sum of log-probabilities of the window's trained tokens, no gradient."""
    ce, _ = base.window_loss(core, win, device, chunk)
    return -float(ce)


def dpo_stats(beta: float, pc: float, pr: float, rc: float, rr: float) -> dict:
    z = beta * ((pc - rc) - (pr - rr))
    return {
        "z": z,
        "loss": -F.logsigmoid(torch.tensor(z, dtype=torch.float64)).item(),
        "coef": beta * torch.sigmoid(torch.tensor(-z, dtype=torch.float64)).item(),
        "chosen_reward": beta * (pc - rc),
        "rejected_reward": beta * (pr - rr),
    }


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "loss": sum(r["loss"] for r in rows) / n,
        "reward_acc": sum(r["z"] > 0 for r in rows) / n,
        "margin": sum(r["z"] for r in rows) / n,
        "chosen_reward": sum(r["chosen_reward"] for r in rows) / n,
        "rejected_reward": sum(r["rejected_reward"] for r in rows) / n,
        "pairs": n,
    }


def reference(
    core, pairs: list[Pair], device, chunk: int, path: Path
) -> dict[str, tuple[float, float]]:
    """Cached reference log-probs: {pair id: (chosen, rejected)}; computes only what is missing."""
    ref: dict[str, tuple[float, float]] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            ref[rec["id"]] = (rec["chosen"], rec["rejected"])
    todo = [p for p in pairs if p.id not in ref]
    t0 = time.time()
    with path.open("a") as fh:
        for i, p in enumerate(todo):
            ref[p.id] = (
                logp(core, p.chosen, device, chunk),
                logp(core, p.rejected, device, chunk),
            )
            fh.write(
                json.dumps(
                    {"id": p.id, "chosen": ref[p.id][0], "rejected": ref[p.id][1]}
                )
                + "\n"
            )
            fh.flush()
            if i % 10 == 0:
                print(
                    f"reference {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)",
                    flush=True,
                )
    return ref


def evaluate(core, pairs: list[Pair], ref, beta: float, device, chunk: int) -> dict:
    rows = []
    for p in pairs:
        pc, pr = (
            logp(core, p.chosen, device, chunk),
            logp(core, p.rejected, device, chunk),
        )
        rows.append(dpo_stats(beta, pc, pr, *ref[p.id]))
    return summarize(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--adapter-out",
        help="receives the final adapter (adapter_config.json + adapter_model.safetensors)",
    )
    ap.add_argument(
        "--model", default="Qwen/Qwen4-35B-A3B", help="HF id or local directory"
    )
    ap.add_argument("--revision", default=None)
    ap.add_argument(
        "--init-adapter",
        help="PEFT adapter directory the policy and reference start from",
    )
    ap.add_argument(
        "--tiny", action="store_true", help="random tiny model on CPU (pipeline test)"
    )
    ap.add_argument(
        "--max-len", type=int, default=49152, help="drop pairs with a longer side"
    )
    ap.add_argument(
        "--crop",
        type=int,
        default=0,
        help="test only: keep the last N tokens of each side",
    )
    ap.add_argument("--limit", type=int, default=0, help="train pairs to use (0: all)")
    ap.add_argument(
        "--val-limit", type=int, default=0, help="val pairs to use (0: all)"
    )
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument(
        "--grad-accum", type=int, default=4, help="pairs per optimizer step"
    )
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument(
        "--time-budget-min",
        type=float,
        default=0,
        help="checkpoint and stop after this long",
    )
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=3, help="optimizer steps")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument(
        "--chunk", type=int, default=2048, help="LM-head rows per loss chunk"
    )
    ap.add_argument(
        "--save-every", type=int, default=8, help="optimizer steps between checkpoints"
    )
    ap.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="optimizer steps between val evals (0: end only)",
    )
    ap.add_argument("--no-ngram-on-cpu", dest="ngram_on_cpu", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.tiny else "cpu"
    )
    cuda = device.type == "cuda"

    t0 = time.time()
    pairs, dropped = load_pairs(args.pairs, args.max_len, args.crop)
    train = [p for p in pairs if p.split == "train"]
    val = [p for p in pairs if p.split == "val"]
    if args.limit:
        train = train[: args.limit]
    if args.val_limit:
        val = val[: args.val_limit]
    if {p.task for p in train} & {p.task for p in val}:
        raise SystemExit("a task appears in both train and val")
    print(
        f"data: {len(train)} train pairs, {len(val)} val pairs, {dropped} dropped; "
        f"{sum(p.chosen.ids.numel() + p.rejected.ids.numel() for p in train):,} train tokens ({time.time() - t0:.0f}s)",
        flush=True,
    )

    t0 = time.time()
    model = base.load_model(args, device)
    load_s = time.time() - t0
    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=base.TARGETS,
        bias="none",
    )
    peft_model = get_peft_model(model, lora)
    core = peft_model.get_base_model()
    if args.init_adapter:
        init = Path(args.init_adapter)
        cfg = json.loads((init / "adapter_config.json").read_text())
        if cfg["r"] != args.rank or cfg["lora_alpha"] != args.alpha:
            raise SystemExit(
                f"init adapter is rank {cfg['r']} alpha {cfg['lora_alpha']}, not {args.rank}/{args.alpha}"
            )
        state = load_file(str(init / "adapter_model.safetensors"))
        res = set_peft_model_state_dict(peft_model, state)
        if res.unexpected_keys:
            raise SystemExit(
                f"adapter keys not in the model: {res.unexpected_keys[:3]}"
            )
        loaded_b = sum(
            float(p.float().abs().sum())
            for n, p in peft_model.named_parameters()
            if "lora_B" in n
        )
        if loaded_b == 0:
            raise SystemExit("init adapter loaded but every lora_B is zero")
        print(
            f"init adapter {init}: {len(state)} tensors, sum |lora_B| = {loaded_b:.3f}",
            flush=True,
        )
    params = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(
        params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=cuda
    )
    core.train()

    order = []
    for epoch in range(args.epochs):
        shuffled = list(train)
        random.Random(args.seed + epoch).shuffle(shuffled)
        order += shuffled
    groups = [
        order[i : i + args.grad_accum] for i in range(0, len(order), args.grad_accum)
    ]
    total_steps = min(len(groups), args.max_steps) if args.max_steps else len(groups)

    metrics = open(out / "metrics.jsonl", "a")  # noqa: SIM115 - open for the whole run

    def log(rec: dict) -> None:
        rec["time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()
        print(json.dumps(rec), flush=True)

    t0 = time.time()
    ref = reference(core, train + val, device, args.chunk, out / "ref.jsonl")
    ref_s = time.time() - t0
    print(f"reference log-probs for {len(ref)} pairs ({ref_s:.0f}s)", flush=True)

    step = 0
    latest = out / "latest"
    if latest.exists():
        d = out / latest.read_text().strip()
        set_peft_model_state_dict(
            peft_model, load_file(str(d / "adapter_model.safetensors"))
        )
        state = torch.load(d / "trainer.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed from {d.name} at step {step}", flush=True)

    import peft
    import transformers

    meta = {
        "args": vars(args),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resumed_step": step,
        "train_pairs": len(train),
        "val_pairs": len(val),
        "dropped_pairs": dropped,
        "total_steps": total_steps,
        "train_tasks": len({p.task for p in train}),
        "val_tasks": len({p.task for p in val}),
        "trainable_params": n_trainable,
        "model_load_s": round(load_s, 1),
        "reference_s": round(ref_s, 1),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
    }
    (out / f"meta-step{step}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "args"}), flush=True)

    def run_eval(at: int) -> dict:
        t = time.time()
        rec = evaluate(core, val, ref, args.beta, device, args.chunk)
        log(
            {
                "eval_step": at,
                **{f"val_{k}": v for k, v in rec.items()},
                "eval_s": round(time.time() - t, 1),
            }
        )
        return rec

    started = time.time()
    while step < total_steps:
        group = groups[step]
        t = time.time()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        rows = []
        for p in group:
            pc, pr = (
                logp(core, p.chosen, device, args.chunk),
                logp(core, p.rejected, device, args.chunk),
            )
            s = dpo_stats(args.beta, pc, pr, *ref[p.id])
            rows.append(s | {"chosen_logp_per_tok": pc / p.chosen.n})
            # d loss / d CE_chosen = +coef and d loss / d CE_rejected = -coef (CE is minus the log-prob).
            (
                s["coef"]
                / len(group)
                * base.window_loss(core, p.chosen, device, args.chunk)[0]
            ).backward()
            (
                -s["coef"]
                / len(group)
                * base.window_loss(core, p.rejected, device, args.chunk)[0]
            ).backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
        lr = base.lr_at(step, total_steps, args)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        step += 1
        tokens = sum(p.chosen.ids.numel() + p.rejected.ids.numel() for p in group)
        log(
            {
                "step": step,
                **{f"train_{k}": v for k, v in summarize(rows).items()},
                "chosen_logp_per_tok": sum(r["chosen_logp_per_tok"] for r in rows)
                / len(rows),
                "lr": lr,
                "grad_norm": grad_norm,
                "pairs": len(group),
                "tokens": tokens,
                "max_side": max(p.longest for p in group),
                "step_s": round(time.time() - t, 1),
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)
                if cuda
                else None,
            }
        )
        over_budget = (
            args.time_budget_min and time.time() - started > args.time_budget_min * 60
        )
        if step % args.save_every == 0 or step == total_steps or over_budget:
            d = base.save(out, step, peft_model, opt, args, step * args.grad_accum)
            print(f"saved {d}", flush=True)
        if (
            args.eval_every
            and step % args.eval_every == 0
            and step != total_steps
            and val
        ):
            run_eval(step)
        if over_budget:
            print(
                f"time budget of {args.time_budget_min} min reached at step {step}",
                flush=True,
            )
            break
    final = run_eval(step) if val else {}
    if args.adapter_out:
        dest = Path(args.adapter_out)
        dest.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(dest))
        print(
            f"adapter saved to {dest}: {sorted(p.name for p in dest.iterdir())}",
            flush=True,
        )
    log(
        {
            "done": step == total_steps,
            "final_step": step,
            "train_s": round(time.time() - started, 1),
            **{f"val_{k}": v for k, v in final.items()},
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
