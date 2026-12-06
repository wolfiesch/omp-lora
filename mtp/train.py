#!/usr/bin/env python3
"""Offline metric and fine-tuning of Qwen4's MTP head on cached trunk states (see extract_h.py).

  train.py eval  --cache DIR --splits val,test --out RESULT.json [--head PATH]   baseline or tuned head
  train.py train --cache DIR --out RUN_DIR                                       fine-tune, early-stop on val
  train.py compare BASE.json TUNED.json                                          paired bootstrap of the deltas

The metric is what draft acceptance depends on: does the head's argmax equal the token the model actually
produced? For a head step s anchored at generated position q (inputs: x_q and the trunk state before it, then the
head's own state for s > 1), the target is x_{q+s}, restricted to model-generated tokens of one assistant turn
(the first token of a turn is sampled by the target and never drafted). Reported per step with a bootstrap CI over
held-out sequences, next to the trunk's own argmax on the same targets (the ceiling for a draft), and as a
simulated draft process: rounds of n_max=3 drafts from the last emitted token, accepted up to the first miss,
the target adds one token per round, so the next anchor is the last accepted draft + 1.

Training: the head's parameters (bf16 weights, fp32 masters) on cross-entropy against the generated tokens
plus KL to the trunk's own distribution at the target position, steps 1..3 weighted 1, .5, .25. The QSA indexer and
the router stay frozen (top-k selections have no gradient and a moving router destabilises a small fine-tune).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_mtp as Q

ROOT = Q.ROOT
TINY_VOCAB = 8192
STEPS = 3
STEP_W = (1.0, 0.5, 0.25)


# ---------------------------------------------------------------------- data


class Cache:
    """Trunk states written by extract_h.py."""

    def __init__(self, root: Path, dim: int = 8192):
        idx = [
            json.loads(line) for line in (root / "index.jsonl").read_text().splitlines()
        ]
        self.prefix = {r["pkey"]: r for r in idx if r["kind"] == "prefix"}
        self.seq = {r["id"]: r for r in idx if r["kind"] == "seq"}
        rows = max(r["row"] + r["n"] for r in idx)
        self.h = np.memmap(root / "h.bin", dtype=np.int16, mode="r", shape=(rows, dim))
        self.top1 = np.memmap(
            root / "top1.bin", dtype=np.int32, mode="r", shape=(rows,)
        )

    def load(self, sid: str, device) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.seq[sid]
        p = self.prefix[r["pkey"]]
        a, b = p["row"], p["row"] + r["prefix_len"]
        c, d = r["row"], r["row"] + r["n"]
        h = torch.from_numpy(np.concatenate([self.h[a:b], self.h[c:d]])).view(
            torch.bfloat16
        )
        t = torch.from_numpy(np.concatenate([self.top1[a:b], self.top1[c:d]]))
        return h.to(device, non_blocking=True), t.to(device, non_blocking=True)


def read_seqs(
    path: Path,
    splits: list[str],
    cache: Cache,
    label: str | None = None,
    vocab: int | None = None,
) -> list[dict]:
    """vocab: fold token ids into a smaller vocabulary (only for the --tiny CPU test)."""
    out = []
    for line in path.read_text().splitlines():
        s = json.loads(line)
        if (
            s["split"] in splits
            and s["id"] in cache.seq
            and (label is None or s["label"] == label)
        ):
            rec = {
                k: s[k]
                for k in ("id", "task", "split", "ids", "turn", "agent", "label")
            }
            if vocab:
                rec["ids"] = [t % vocab for t in rec["ids"]]
            out.append(rec)
    return out


def valid_masks(turn: torch.Tensor) -> list[torch.Tensor]:
    """valid[s-1][q]: q is generated and x_{q+s} lies in the same assistant turn."""
    T = turn.shape[0]
    out = []
    for s in range(1, STEPS + 1):
        v = torch.zeros(T, dtype=torch.bool, device=turn.device)
        if T > s:
            v[: T - s] = (turn[: T - s] >= 0) & (turn[s:] == turn[: T - s])
        v[:s] = False
        out.append(v)
    return out


# ---------------------------------------------------------------------- model setup


class Ctx:
    """Everything a pass needs besides the data: head, shared embedding / lm_head, trunk mixer for the KL teacher."""

    def __init__(self, args, device, state=None):
        self.device = device
        self.cfg = Q.text_config(args.config, tiny=args.tiny)
        if device.type == "cuda":
            self.cfg._experts_implementation = "grouped_mm"
        if args.tiny:
            torch.manual_seed(0)
            head = Q.MTPHead(self.cfg)
            Q.init_random(head)
            V, D = TINY_VOCAB, self.cfg.hidden_size
            trunk = {
                "embed_tokens": torch.randn(V, D) * 0.1,
                "lm_head": torch.randn(V, D) * 0.1,
            }
            mixer = Q.hf().Qwen4MoeTextGatedResidual(self.cfg, use_combine=False)
            self.head = head.to(device, torch.bfloat16)
            self.mixer = mixer.to(device, torch.bfloat16).eval()
        else:
            state = (
                state if state is not None else Q.load_mtp_state(args.head or args.mtp)
            )
            trunk = Q.load_trunk_head(args.trunk)
            self.head = Q.build_head(self.cfg, state, torch.bfloat16, device)
            self.mixer = (
                Q.mixer_logits(trunk, self.cfg)[0].to(device, torch.bfloat16).eval()
            )
        self.embed_w = trunk["embed_tokens"].to(device, torch.bfloat16)
        self.lm_w = trunk["lm_head"].to(device, torch.bfloat16)
        for p in self.mixer.parameters():
            p.requires_grad_(False)
        self.dim = self.cfg.hidden_size * self.cfg.hc_count


# ---------------------------------------------------------------------- loss


def _chunk_loss(head_mixer, mixer, lm_w, res, tgt, th, kl_w: float):
    x = head_mixer(res)
    logits = F.linear(x, lm_w).float()
    ce = F.cross_entropy(logits, tgt, reduction="sum")
    if kl_w == 0:
        return ce, ce.new_zeros(())
    with torch.no_grad():
        t = F.linear(mixer(th), lm_w).float()
        tl = F.log_softmax(t, -1)
    kl = (tl.exp() * (tl - F.log_softmax(logits, -1))).sum()
    return ce, kl


def seq_loss(ctx: Ctx, outs, ids, h, valid, kl_w: float, chunk: int = 1024):
    """Summed (weighted CE, weighted KL) over the sequence's anchors, and the step-1 anchor count."""
    ce_t = h.new_zeros((), dtype=torch.float32)
    kl_t = h.new_zeros((), dtype=torch.float32)
    n1 = 0
    for s in range(1, STEPS + 1):
        q = valid[s - 1].nonzero().squeeze(1)
        if s == 1:
            n1 = int(q.numel())
        for i in range(0, q.numel(), chunk):
            qi = q[i : i + chunk]
            ce, kl = checkpoint(
                _chunk_loss, ctx.head.hyper_connection_mixer, ctx.mixer, ctx.lm_w,
                outs[s - 1][qi + s - 1], ids[qi + s], h[qi + s - 1], kl_w, use_reentrant=False,
            )  # fmt: skip
            ce_t = ce_t + STEP_W[s - 1] * ce
            kl_t = kl_t + STEP_W[s - 1] * kl
    return ce_t, kl_t, n1


# ---------------------------------------------------------------------- evaluation


@torch.no_grad()
def predictions(ctx: Ctx, outs, turn, chunk: int = 2048):
    """argmax token of every head step at every generated position: [STEPS, T] (-1 elsewhere)."""
    T = turn.shape[0]
    gen = (turn >= 0).nonzero().squeeze(1)
    pred = torch.full((STEPS, T), -1, dtype=torch.long, device=turn.device)
    for s in range(STEPS):
        for i in range(0, gen.numel(), chunk):
            q = gen[i : i + chunk]
            x = ctx.head.hyper_connection_mixer(outs[s][(q + s).clamp_max(T - 1)])
            pred[s, q] = F.linear(x, ctx.lm_w).argmax(-1)
    return pred


def simulate(hit: np.ndarray, turn: np.ndarray, n_max: int = STEPS):
    """Draft rounds over every assistant turn. hit[s, q]: step s+1 from anchor q predicts x_{q+s+1} (False if out of turn)."""
    starts = np.flatnonzero((turn >= 0) & np.r_[True, turn[1:] != turn[:-1]])
    rounds = drafted = accepted = emitted = 0
    for a0 in starts:
        end = a0 + int(np.sum(turn[a0:] == turn[a0])) - 1
        a = int(a0)
        while a < end:
            k = 0
            while k < n_max and hit[k, a]:
                k += 1
            rounds += 1
            drafted += n_max
            accepted += k
            emitted += k + 1
            a += k + 1
    return rounds, drafted, accepted, emitted


@torch.no_grad()
def evaluate(
    ctx: Ctx, cache: Cache, seqs: list[dict], qchunk: int = 512, log=None
) -> list[dict]:
    ctx.head.eval()
    recs = []
    for i, s in enumerate(seqs):
        ids = torch.tensor(s["ids"], device=ctx.device)
        turn = torch.tensor(s["turn"], device=ctx.device)
        h, top1 = cache.load(s["id"], ctx.device)
        outs = ctx.head.passes(ids, h, ctx.embed_w, STEPS, qchunk=qchunk)
        valid = valid_masks(turn)
        pred = predictions(ctx, outs, turn)
        T = ids.shape[0]
        rec = {
            "id": s["id"],
            "task": s["task"],
            "split": s["split"],
            "agent": s["agent"],
            "label": s["label"],
        }
        hit = np.zeros((STEPS, T), dtype=bool)
        for st in range(STEPS):
            v = valid[st]
            tgt = torch.full_like(ids, -2)
            tgt[: T - st - 1] = ids[st + 1 :]
            hh = (pred[st] == tgt) & v
            # trunk's own argmax from position q+st (its step 1) against the same target x_{q+st+1}
            tt = torch.full_like(ids, -2)
            tt[: T - st - 1] = top1[st : T - 1]
            trh = (tt == tgt) & v
            rec[f"n{st + 1}"] = int(v.sum())
            rec[f"h{st + 1}"] = int(hh.sum())
            rec[f"t{st + 1}"] = int(trh.sum())
            hit[st] = hh.cpu().numpy()
        r, d, a, e = simulate(hit, turn.cpu().numpy())
        rec.update(rounds=r, drafted=d, accepted=a, emitted=e)
        recs.append(rec)
        if log and (i % 20 == 0 or i == len(seqs) - 1):
            log(
                f"  eval [{i + 1}/{len(seqs)}] "
                + json.dumps(
                    {k: rec[k] for k in ("n1", "h1", "t1", "rounds", "accepted")}
                )
            )
    return recs


def pooled(recs: list[dict]) -> dict:
    sums = {k: sum(r[k] for r in recs) for k in recs[0] if isinstance(recs[0][k], int)}
    out = {"sequences": len(recs)}
    for s in (1, 2, 3):
        out[f"agree{s}"] = sums[f"h{s}"] / max(sums[f"n{s}"], 1)
        out[f"trunk{s}"] = sums[f"t{s}"] / max(sums[f"n{s}"], 1)
        out[f"n{s}"] = sums[f"n{s}"]
    out["acceptance"] = sums["accepted"] / max(sums["drafted"], 1)
    out["tokens_per_round"] = sums["emitted"] / max(sums["rounds"], 1)
    return out


METRICS = (
    "agree1",
    "agree2",
    "agree3",
    "trunk1",
    "trunk2",
    "trunk3",
    "acceptance",
    "tokens_per_round",
)


def _ratios(arr: np.ndarray, cols: dict, idx: np.ndarray) -> dict:
    sums = {k: arr[idx][:, i].sum() for k, i in cols.items()}
    out = {}
    for s in (1, 2, 3):
        out[f"agree{s}"] = sums[f"h{s}"] / max(sums[f"n{s}"], 1)
        out[f"trunk{s}"] = sums[f"t{s}"] / max(sums[f"n{s}"], 1)
    out["acceptance"] = sums["accepted"] / max(sums["drafted"], 1)
    out["tokens_per_round"] = sums["emitted"] / max(sums["rounds"], 1)
    return out


def bootstrap(
    recs: list[dict],
    by: str = "seq",
    reps: int = 2000,
    seed: int = 0,
    others: list[list[dict]] | None = None,
):
    """Percentile 95% CI of the pooled metrics, resampling sequences (by='seq') or tasks (by='task').

    With `others` (the same sequences, another head), returns paired differences others[i] - recs as well.
    """
    keys = [k for k in recs[0] if isinstance(recs[0][k], int)]
    cols = {k: i for i, k in enumerate(keys)}
    mats = [
        np.array([[r[k] for k in keys] for r in rr], dtype=np.float64)
        for rr in [recs, *(others or [])]
    ]
    n = len(recs)
    if by == "task":
        tasks = sorted({r["task"] for r in recs})
        members = [
            np.array([i for i, r in enumerate(recs) if r["task"] == t]) for t in tasks
        ]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        if by == "task":
            pick = rng.integers(0, len(members), len(members))
            idx = np.concatenate([members[j] for j in pick])
        else:
            idx = rng.integers(0, n, n)
        draws.append([_ratios(m, cols, idx) for m in mats])
    full = [_ratios(m, cols, np.arange(n)) for m in mats]
    res = {}
    for j, tag in enumerate(["base"] + [f"other{j}" for j in range(len(others or []))]):
        res[tag] = {
            k: {
                "value": full[j][k],
                "lo": float(np.percentile([d[j][k] for d in draws], 2.5)),
                "hi": float(np.percentile([d[j][k] for d in draws], 97.5)),
            }
            for k in METRICS
        }
    for j in range(1, len(mats)):
        res[f"delta{j - 1}"] = {
            k: {
                "value": full[j][k] - full[0][k],
                "lo": float(np.percentile([d[j][k] - d[0][k] for d in draws], 2.5)),
                "hi": float(np.percentile([d[j][k] - d[0][k] for d in draws], 97.5)),
            }
            for k in METRICS
        }
    return res


def fmt_ci(d: dict) -> str:
    return f"{d['value']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"


# ---------------------------------------------------------------------- training


def trainable(name: str, mode: str) -> bool:
    if ".indexer." in name or name.endswith("mlp.gate.weight"):
        return False
    if mode == "nonexpert":
        return not name.startswith("layers.0.mlp.experts.")
    return True


def train(args, ctx: Ctx, cache: Cache, log) -> dict:
    device = ctx.device
    head = ctx.head
    for n, p in head.named_parameters():
        p.requires_grad_(trainable(n, args.train))
    params = [(n, p) for n, p in head.named_parameters() if p.requires_grad]
    log(
        f"trainable {sum(p.numel() for _, p in params) / 1e6:.1f}M of {sum(p.numel() for _, p in head.named_parameters()) / 1e6:.1f}M ({args.train})"
    )
    masters = [p.detach().float().clone() for _, p in params]
    groups = [
        {
            "params": [m for (n, _), m in zip(params, masters) if "experts" not in n],
            "lr": args.lr,
        },
        {
            "params": [m for (n, _), m in zip(params, masters) if "experts" in n],
            "lr": args.lr * args.expert_lr_scale,
        },
    ]
    groups = [g for g in groups if g["params"]]
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0)

    train_seqs = read_seqs(
        args.seqs, ["train"], cache, args.label, TINY_VOCAB if args.tiny else None
    )
    val_seqs = read_seqs(
        args.seqs, ["val"], cache, args.label, TINY_VOCAB if args.tiny else None
    )
    if args.limit:
        train_seqs, val_seqs = train_seqs[: args.limit], val_seqs[: args.limit]
    total_updates = args.epochs * math.ceil(len(train_seqs) / args.accum)
    log(
        f"{len(train_seqs)} train / {len(val_seqs)} val sequences; {total_updates} updates"
    )

    def score(recs):
        p = pooled(recs)
        return p["tokens_per_round"], p

    args.out.mkdir(parents=True, exist_ok=True)
    hist = []
    recs = evaluate(ctx, cache, val_seqs, args.qchunk)
    best, p0 = score(recs)
    hist.append({"epoch": 0, "val": p0})
    log(
        f"epoch 0 (baseline) val tokens/round {best:.4f} agree {[round(p0[f'agree{s}'], 4) for s in (1, 2, 3)]} acceptance {p0['acceptance']:.4f}"
    )
    bad = 0
    update = 0
    rng = random.Random(args.seed)
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_seqs)))
        rng.shuffle(order)
        head.train()
        loss_acc = [0.0, 0.0, 0]
        for g0 in range(0, len(order), args.accum):
            batch = [train_seqs[i] for i in order[g0 : g0 + args.accum]]
            lr_scale = min(1.0, (update + 1) / args.warmup) * (
                args.min_lr_ratio
                + (1 - args.min_lr_ratio)
                * 0.5
                * (1 + math.cos(math.pi * update / max(total_updates, 1)))
            )
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_scale
            # token-weighted accumulation: normalise by the group's step-1 anchors
            n_group = 0
            for s in batch:
                t = torch.tensor(s["turn"], device=device)
                n_group += int(valid_masks(t)[0].sum())
            for s in batch:
                ids = torch.tensor(s["ids"], device=device)
                turn = torch.tensor(s["turn"], device=device)
                h, _ = cache.load(s["id"], device)
                outs = head.passes(
                    ids, h, ctx.embed_w, STEPS, ckpt=True, qchunk=args.qchunk
                )
                ce, kl, n1 = seq_loss(ctx, outs, ids, h, valid_masks(turn), args.kl)
                loss = (ce + args.kl * kl) / max(n_group, 1)
                loss.backward()
                loss_acc[0] += float(ce)
                loss_acc[1] += float(kl)
                loss_acc[2] += n1
                for (_, p), m in zip(params, masters):
                    m.grad = (
                        p.grad.float() if m.grad is None else m.grad + p.grad.float()
                    )
                    p.grad = None
            gn = torch.nn.utils.clip_grad_norm_(masters, args.clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for (_, p), m in zip(params, masters):
                    p.copy_(m)
            update += 1
            if update % 5 == 0 or update == 1:
                log(
                    f"  update {update}/{total_updates} ce/anchor(step1+) {loss_acc[0] / max(loss_acc[2], 1):.4f} kl {loss_acc[1] / max(loss_acc[2], 1):.4f} gnorm {float(gn):.2f} lr {opt.param_groups[0]['lr']:.2e} [{time.time() - t0:.0f}s]"
                )
        recs = evaluate(ctx, cache, val_seqs, args.qchunk)
        sc, p = score(recs)
        hist.append(
            {
                "epoch": epoch,
                "val": p,
                "train_ce": loss_acc[0] / max(loss_acc[2], 1),
                "train_kl": loss_acc[1] / max(loss_acc[2], 1),
            }
        )
        log(
            f"epoch {epoch} val tokens/round {sc:.4f} agree {[round(p[f'agree{s}'], 4) for s in (1, 2, 3)]} acceptance {p['acceptance']:.4f} [{time.time() - t0:.0f}s]"
        )
        if sc > best:
            best, bad = sc, 0
            Q.save_mtp_state(head.state_dict(), args.out / "best.safetensors")
            log("  new best saved")
        else:
            bad += 1
        Q.save_mtp_state(head.state_dict(), args.out / "last.safetensors")
        (args.out / "history.json").write_text(json.dumps(hist, indent=1))
        if bad >= args.patience:
            log(f"early stop: no val improvement in {bad} epochs")
            break
    return {"history": hist, "best_val_tokens_per_round": best}


# ---------------------------------------------------------------------- CLI


def add_common(ap):
    ap.add_argument("--cache", type=Path, required=True, help="extract_h.py output dir")
    ap.add_argument("--seqs", type=Path, default=ROOT / "data/mtp/seqs.jsonl")
    ap.add_argument(
        "--mtp",
        default=str(ROOT / "data/mtp/hf/mtp.safetensors"),
        help="shipped head: file from `qwen4_mtp.py fetch` or HF model dir",
    )
    ap.add_argument(
        "--trunk",
        default=str(ROOT / "data/mtp/hf/trunk_head.safetensors"),
        help="embedding/lm_head/mixer: fetch output or HF model dir",
    )
    ap.add_argument(
        "--head",
        default=None,
        help="tuned head safetensors (mtp.* names) instead of --mtp",
    )
    ap.add_argument("--config", default=None)
    ap.add_argument(
        "--label",
        default=None,
        help="only sequences with this label (base | lora | <rollout label>)",
    )
    ap.add_argument("--qchunk", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--tiny", action="store_true", help="random tiny head (CPU smoke test)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    add_common(e)
    e.add_argument("--splits", default="val,test")
    e.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    add_common(t)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--train", choices=["nonexpert", "all"], default="nonexpert")
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--expert-lr-scale", type=float, default=0.25)
    t.add_argument("--min-lr-ratio", type=float, default=0.1)
    t.add_argument("--warmup", type=int, default=10)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--patience", type=int, default=2)
    t.add_argument(
        "--kl",
        type=float,
        default=0.5,
        help="weight of KL to the trunk's distribution (0 = CE only)",
    )
    t.add_argument("--clip", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument(
        "--eval-splits",
        default="val,test",
        help="splits scored for best vs shipped head at the end",
    )
    c = sub.add_parser("compare")
    c.add_argument("base", type=Path)
    c.add_argument("others", type=Path, nargs="+")
    c.add_argument("--by", choices=["seq", "task"], default="seq")
    c.add_argument("--reps", type=int, default=2000)
    c.add_argument("--split", default="test")
    a = ap.parse_args()

    if a.cmd == "compare":
        runs = [json.loads(p.read_text())["per_seq"] for p in [a.base, *a.others]]
        sel = [{r["id"]: r for r in rr if r["split"] == a.split} for rr in runs]
        ids = sorted(set.intersection(*(set(s) for s in sel)))
        res = bootstrap(
            [sel[0][i] for i in ids],
            a.by,
            a.reps,
            others=[[s[i] for i in ids] for s in sel[1:]],
        )
        print(
            f"split {a.split}: {len(ids)} sequences, bootstrap over {a.by}s, {a.reps} reps"
        )
        for k in METRICS:
            row = f"{k:17s} base {fmt_ci(res['base'][k])}"
            for j in range(len(a.others)):
                row += f" | {a.others[j].stem} {fmt_ci(res[f'other{j}'][k])} delta {fmt_ci(res[f'delta{j}'][k])}"
            print(row)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)

    ctx = Ctx(a, device)
    cache = Cache(a.cache, ctx.dim)
    if a.cmd == "eval":
        splits = a.splits.split(",")
        seqs = read_seqs(a.seqs, splits, cache, a.label, TINY_VOCAB if a.tiny else None)
        if a.limit:
            seqs = seqs[: a.limit]
        log(f"evaluating {len(seqs)} sequences ({a.head or a.mtp})")
        recs = evaluate(ctx, cache, seqs, a.qchunk, log)
        out = {
            "head": str(a.head or a.mtp),
            "per_seq": recs,
            "summary": {
                sp: pooled([r for r in recs if r["split"] == sp])
                for sp in splits
                if any(r["split"] == sp for r in recs)
            },
        }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out))
        for sp, p in out["summary"].items():
            log(f"{sp}: " + json.dumps({k: round(v, 4) for k, v in p.items()}))
        return

    result = train(a, ctx, cache, log)
    # final: shipped head and best head on the held-out splits, same sequences
    splits = a.eval_splits.split(",")
    seqs = read_seqs(a.seqs, splits, cache, a.label, TINY_VOCAB if a.tiny else None)
    if a.limit:
        seqs = seqs[: a.limit]
    shipped = Ctx(a, device, state=None)
    log("final eval: shipped head")
    base = evaluate(shipped, cache, seqs, a.qchunk, log)
    del shipped
    best_path = a.out / "best.safetensors"
    if not best_path.exists():
        log("no epoch improved on the shipped head; best == shipped")
        best_path = a.out / "last.safetensors"
    a.head = str(best_path)
    tuned = evaluate(Ctx(a, device), cache, seqs, a.qchunk, log)
    (a.out / "eval-shipped.json").write_text(
        json.dumps({"head": str(a.mtp), "per_seq": base})
    )
    (a.out / "eval-tuned.json").write_text(
        json.dumps({"head": str(best_path), "per_seq": tuned})
    )
    for split in splits:
        b = [r for r in base if r["split"] == split]
        t = [r for r in tuned if r["split"] == split]
        if not b:
            continue
        for by in ("seq", "task"):
            res = bootstrap(b, by, 2000, others=[t])
            log(f"{split} (bootstrap over {by}s)")
            for k in METRICS:
                log(
                    f"  {k:17s} shipped {fmt_ci(res['base'][k])}  tuned {fmt_ci(res['other0'][k])}  delta {fmt_ci(res['delta0'][k])}"
                )
    (a.out / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
