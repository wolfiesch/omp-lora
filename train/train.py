# /// script
# requires-python = ">=3.11"
# dependencies = ["torch>=2.8", "transformers==5.26.*", "peft>=0.17", "safetensors"]
# ///
"""LoRA SFT for Qwen4-35B-A3B on token windows from train/format.py.

Loss: cross-entropy on the trained tokens only (labels != -100). The trainer takes the
final hidden states, gathers the positions that predict a trained token, and runs the
LM head on those rows in checkpointed chunks, so no full-vocabulary logits tensor is
ever built (a 20k-token window would need 10-20 GB for it).

A step accumulates `--grad-accum` windows; its loss is the mean over every trained token
in the step, so long and short windows weigh by their trained tokens.

Memory: the PLE n-gram embedding table of layer 2 (about 41 GB) is a frozen lookup, so it
stays in host memory; the rest of the model (about 71 GB) sits on the GPU.

Checkpoints: `OUT/ckpt-NNNNN/` holds the PEFT adapter plus optimizer state; `OUT/latest`
names the newest one and a rerun with the same `--out` resumes from it.

Usage:
  python train/train.py --train data/sft-v1/train.tokens.jsonl --val data/sft-v1/val.tokens.jsonl \\
      --model /path/to/Qwen4-35B-A3B --out runs/trial --limit 200 --grad-accum 4
  uv run train/train.py --tiny --train ... --val ... --out data/runs/tiny --crop 512   # CPU smoke
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Triton 3.9 warns when this is unset and flips its default to 0 in 3.10; 1 keeps the fused
# floating-point math the validated runs used.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

IGNORE = -100
ROOT = Path(__file__).resolve().parent.parent
TARGETS = (
    r"model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))"
)


@dataclass
class Window:
    id: str
    ids: torch.Tensor  # int64 [T]
    pos: torch.Tensor  # int64 [n]: positions whose next token is trained
    tgt: torch.Tensor  # int64 [n]: the trained tokens

    @property
    def n(self) -> int:
        return self.pos.numel()


def load_windows(path: str, max_len: int, limit: int, crop: int, order: str) -> list[Window]:
    out: list[Window] = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            ids, labels = rec["input_ids"], rec["labels"]
            if crop and len(ids) > crop:  # test-only: keep the tail, where the trained turns are
                ids, labels = ids[-crop:], labels[-crop:]
            if max_len and len(ids) > max_len:
                continue
            lab = torch.tensor(labels[1:], dtype=torch.long)
            pos = (lab != IGNORE).nonzero().squeeze(1)
            if pos.numel() == 0:
                continue
            out.append(Window(rec["id"], torch.tensor(ids, dtype=torch.long), pos, lab[pos]))
            if limit and order == "file" and len(out) == limit:
                break
    if order == "longest":
        out.sort(key=lambda w: -w.ids.numel())
    return out[:limit] if limit else out


def tiny_model():
    """Random-weight Qwen4 MoE with the real layout and vocabulary, small enough for a CPU test."""
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration

    raw = json.loads((ROOT / "data/qwen4-tokenizer/config.json").read_text())
    t = raw["text_config"]
    t.update(
        hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_lowrank=8, ple_embed_dim=64, ngram_vocab_size_base=1000, indexer_budget=64, indexer_head_dim=16,
    )
    t["rope_parameters"]["mrope_section"] = [2, 1, 1]  # head_dim 32 * partial 0.25 / 2
    raw["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    torch.manual_seed(0)
    return Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(**raw)).float()


def load_model(args, device: torch.device):
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding

    if args.tiny:
        model = tiny_model().to(device)
    else:
        model = Qwen4MoeForConditionalGeneration.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, device_map={"": str(device)}
        )
    if args.ngram_on_cpu and device.type == "cuda":
        for m in model.modules():
            if isinstance(m, Qwen4MoeTextNGramEmbedding):
                m.ngram_embedding.to("cpu")  # its forward moves the ids to the table's device
        torch.cuda.empty_cache()
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    return model


def _ce_sum(h: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(F.linear(h, w).float(), y, reduction="sum")


def window_loss(core, win: Window, device: torch.device, chunk: int, with_acc: bool = False):
    """Summed CE over the window's trained tokens (and the count of argmax hits when `with_acc`)."""
    ids = win.ids.to(device, non_blocking=True)[None]
    pos, tgt = win.pos.to(device, non_blocking=True), win.tgt.to(device, non_blocking=True)
    hidden = core.model(input_ids=ids, use_cache=False)[0][0]
    h = hidden.index_select(0, pos)
    w = core.lm_head.weight
    total = h.new_zeros((), dtype=torch.float32)
    hits = 0
    for i in range(0, h.shape[0], chunk):
        hc, yc = h[i : i + chunk], tgt[i : i + chunk]
        if with_acc:
            logits = F.linear(hc, w).float()
            total = total + F.cross_entropy(logits, yc, reduction="sum")
            hits += int((logits.argmax(-1) == yc).sum())
        elif torch.is_grad_enabled():
            total = total + checkpoint(_ce_sum, hc, yc, w, use_reentrant=False)
        else:
            total = total + _ce_sum(hc, yc, w)
    return total, hits


@torch.no_grad()
def evaluate(core, wins: list[Window], device, chunk) -> dict:
    core.eval()
    loss = hits = n = 0
    for w in wins:
        l, h = window_loss(core, w, device, chunk, with_acc=True)
        loss += float(l)
        hits += h
        n += w.n
    core.train()
    return {"val_loss": loss / max(n, 1), "val_acc": hits / max(n, 1), "val_tokens": n, "val_windows": len(wins)}


def lr_at(step: int, total: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, total - args.warmup)
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def save(out: Path, step: int, peft_model, opt, args, windows_done: int) -> Path:
    d = out / f"ckpt-{step:05d}"
    peft_model.save_pretrained(str(d))
    torch.save({"step": step, "windows_done": windows_done, "optimizer": opt.state_dict(), "args": vars(args)},
               d / "trainer.pt")
    tmp = out / "latest.tmp"
    tmp.write_text(d.name)
    tmp.replace(out / "latest")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B", help="HF id or local directory")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tiny", action="store_true", help="random tiny model on CPU (pipeline test)")
    ap.add_argument("--max-len", type=int, default=20480, help="drop longer windows")
    ap.add_argument("--crop", type=int, default=0, help="test only: keep the last N tokens of each window")
    ap.add_argument("--limit", type=int, default=0, help="train windows to use (0: all)")
    ap.add_argument("--order", choices=["file", "longest"], default="file",
                    help="longest: longest windows first (memory smoke test)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4, help="windows per optimizer step")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimizer steps")
    ap.add_argument("--time-budget-min", type=float, default=0, help="checkpoint and stop after this long")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=5, help="optimizer steps")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", "--lora-dropout", dest="dropout", type=float, default=0.0, help="LoRA dropout on the adapter input")
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW decoupled weight decay on the LoRA weights")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--chunk", type=int, default=2048, help="LM-head rows per loss chunk")
    ap.add_argument("--save-every", type=int, default=10, help="optimizer steps between checkpoints")
    ap.add_argument("--eval-windows", type=int, default=16)
    ap.add_argument("--eval-every", type=int, default=0, help="optimizer steps between evals (0: start and end)")
    ap.add_argument("--no-ngram-on-cpu", dest="ngram_on_cpu", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.tiny else "cpu")
    cuda = device.type == "cuda"

    t0 = time.time()
    train = load_windows(args.train, args.max_len, args.limit, args.crop, args.order)
    val = load_windows(args.val, args.max_len, args.eval_windows, args.crop, "file")
    print(f"data: {len(train)} train windows, {sum(w.ids.numel() for w in train):,} tokens, "
          f"{sum(w.n for w in train):,} trained; {len(val)} val windows ({time.time() - t0:.0f}s)", flush=True)

    t0 = time.time()
    model = load_model(args, device)
    load_s = time.time() - t0
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout, target_modules=TARGETS,
                      bias="none")
    peft_model = get_peft_model(model, lora)
    core = peft_model.get_base_model()
    params = [p for p in peft_model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay, fused=cuda)

    groups = [train[i : i + args.grad_accum] for i in range(0, len(train), args.grad_accum)]
    total_steps = len(groups) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)

    step = 0
    latest = out / "latest"
    if latest.exists():
        d = out / latest.read_text().strip()
        set_peft_model_state_dict(peft_model, load_file(str(d / "adapter_model.safetensors")))
        state = torch.load(d / "trainer.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        step = state["step"]
        print(f"resumed from {d.name} at step {step}", flush=True)

    import peft
    import transformers

    meta = {
        "args": vars(args), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resumed_step": step, "train_windows": len(train), "train_tokens": sum(w.ids.numel() for w in train),
        "train_trained_tokens": sum(w.n for w in train), "total_steps": total_steps,
        "trainable_params": n_trainable, "model_load_s": round(load_s, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "peft": peft.__version__},
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "attn_implementation": core.config.text_config._attn_implementation,
        "experts_implementation": getattr(core.config.text_config, "_experts_implementation", None),
        "fla_installed": __import__("importlib").util.find_spec("fla") is not None,
        "gpu_mem_after_load_gb": round(torch.cuda.memory_allocated() / 2**30, 1) if cuda else None,
    }
    (out / f"meta-step{step}.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "args"}), flush=True)

    metrics = open(out / "metrics.jsonl", "a")

    def log(rec: dict) -> None:
        rec["time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()
        print(json.dumps(rec), flush=True)

    def run_eval(at: int) -> None:
        if not val:
            return
        t = time.time()
        rec = evaluate(core, val, device, args.chunk)
        log({"eval_step": at, **rec, "eval_s": round(time.time() - t, 1)})

    if step == 0:
        run_eval(0)
    started = time.time()
    core.train()
    while step < total_steps:
        group = groups[step % len(groups)]
        n_tok = sum(w.n for w in group)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t = time.time()
        loss_sum = 0.0
        for w in group:
            loss, _ = window_loss(core, w, device, args.chunk)
            (loss / n_tok).backward()
            loss_sum += float(loss.detach())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
        lr = lr_at(step, total_steps, args)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        opt.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.synchronize()
        dt = time.time() - t
        step += 1
        in_tok = sum(w.ids.numel() for w in group)
        log({"step": step, "loss": loss_sum / n_tok, "lr": lr, "grad_norm": grad_norm, "windows": len(group),
             "tokens": in_tok, "trained_tokens": n_tok, "max_window": max(w.ids.numel() for w in group),
             "step_s": round(dt, 2), "tok_per_s": round(in_tok / dt), "trained_tok_per_s": round(n_tok / dt),
             "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if cuda else None})
        over_budget = args.time_budget_min and time.time() - started > args.time_budget_min * 60
        if step % args.save_every == 0 or step == total_steps or over_budget:
            d = save(out, step, peft_model, opt, args, step * args.grad_accum)
            print(f"saved {d}", flush=True)
        if args.eval_every and step % args.eval_every == 0 and step != total_steps:
            run_eval(step)
        if over_budget:
            print(f"time budget of {args.time_budget_min} min reached at step {step}", flush=True)
            break
    if step == total_steps:
        run_eval(step)
    log({"done": step == total_steps, "final_step": step, "train_s": round(time.time() - started, 1)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
