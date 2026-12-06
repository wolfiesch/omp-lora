#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["torch>=2.8", "transformers==5.26.*", "safetensors", "numpy"]
# ///
"""Qwen4's multi-token-prediction (MTP) head as a stand-alone, trainable PyTorch module.

transformers 5.26 drops every `mtp.*` tensor at load, so the head is rebuilt here from the checkpoint's own
pieces: parameter names are exactly the checkpoint's minus the `mtp.` prefix (31 tensors, 0.86B parameters),
and the single transformer block is `Qwen4MoeTextDecoderLayer(cfg, 3)` (a full-attention layer).

What it computes (llama.cpp src/models/qwen4exp.cpp `graph_mtp`, HF `Qwen4MoeTextDecoderLayer`):

    pass at position q takes the token x_q and a hidden state h of 4 x 2048 (the trunk's decoder-stack output
    BEFORE its final hyper-connection mixer at q-1, or, for chained draft steps, this module's own `h_next`)
      res    = fc_embedding(rms(embed(x_q))) tiled over the 4 streams + fc_hidden(rms_group(h))      [4 x 2048]
      res    = block(res)            attention (QSA top-k indexer) and MoE, each in a hyper-connection
      h_next = res                   fed to the next draft step
      logits = lm_head(hyper_connection_mixer(res))                        -> distribution of x_{q+1}

Attention gathers the keys the QSA indexer selects (2048-token budget in groups of 4, plus the unfinished group)
instead of materialising a dense T x T mask, which is what makes 30K-token sequences cheap. `passes` runs the
chain teacher-forced in parallel: pass s at position q reads (x_q, h_next of pass s-1 at q-1) and sees the
pass-1 keys of positions <= q-s+1 (chosen by the indexer) plus the chain keys of passes 2..s at q-(s-j),
which are the KV cells llama.cpp's MTP context holds while it drafts.

CLI:
  qwen4_mtp.py fetch --out data/mtp/hf     # mtp.safetensors + trunk_head.safetensors via HTTP range requests
  qwen4_mtp.py selftest                    # tiny-config equivalence against transformers' own decoder layer
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "849378c8db0d4537b7c6731738147378729d8920"
LAYER_IDX = 3  # first full-attention layer: the layer type the MTP block was trained as
TRUNK_KEYS = {  # trunk tensors the head shares / that give the trunk's own prediction
    "embed_tokens": "model.language_model.embed_tokens.weight",
    "lm_head": "lm_head.weight",
    "mixer.hc_norm.weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "mixer.input_mix_weight_down.weight": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "mixer.input_mix_weight_up.weight": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
}


def hf():
    from transformers.models.qwen4_moe import modeling_qwen4_moe

    return modeling_qwen4_moe


def text_config(path: str | Path | None = None, tiny: bool = False):
    """Qwen4MoeTextConfig from a config.json (default: the tokenizer dir's copy of the real one)."""
    from transformers import Qwen4MoeConfig

    raw = json.loads(
        Path(path or ROOT / "data/qwen4-tokenizer/config.json").read_text()
    )
    if tiny:  # same shrink as train/train.py tiny_model, CPU-sized
        t = raw["text_config"]
        t.update(
            hidden_size=64,
            num_hidden_layers=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            hc_lowrank=8,
            ple_embed_dim=64,
            ngram_vocab_size_base=1000,
            indexer_budget=16,
            indexer_head_dim=16,
        )
        t["rope_parameters"]["mrope_section"] = [2, 1, 1]
        raw["vision_config"].update(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=64,
        )
    cfg = Qwen4MoeConfig(**raw).text_config
    cfg._experts_implementation = "eager"
    return cfg


def rope_tables(cfg, T: int, device, dtype, offset: int = 0):
    """cos/sin [1, T, rope_dim] for text positions offset..offset+T-1 (all three M-RoPE axes carry the same position)."""
    params = cfg.rope_parameters
    dim = int(cfg.head_dim * params.get("partial_rotary_factor", 1.0))
    inv = 1.0 / (
        params["rope_theta"]
        ** (torch.arange(0, dim, 2, dtype=torch.float, device=device) / dim)
    )
    freqs = (
        torch.arange(offset, offset + T, device=device, dtype=torch.float)[:, None]
        * inv
    )
    emb = torch.cat((freqs, freqs), dim=-1)[None]
    return emb.cos().to(dtype), emb.sin().to(dtype)


class MTPHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = hf()
        self.cfg = cfg
        d, hc = cfg.hidden_size, cfg.hc_count
        self.pre_fc_norm_embedding = m.Qwen4MoeTextRMSNorm(d, eps=cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = m.Qwen4MoeTextRMSNorm(
            hc * d, group_size=d, eps=cfg.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(d, d, bias=False)
        self.fc_hidden = nn.Linear(d, d, bias=False)
        self.layers = nn.ModuleList([m.Qwen4MoeTextDecoderLayer(cfg, LAYER_IDX)])
        self.hyper_connection_mixer = m.Qwen4MoeTextGatedResidual(
            cfg, use_combine=False
        )
        # the QSA indexer picks keys with a top-k, which has no gradient: its weights stay as shipped
        for p in self.layers[0].self_attn.indexer.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------------ pieces

    def fuse(self, emb: torch.Tensor, hprev: torch.Tensor) -> torch.Tensor:
        """[B,T,D] raw embedding rows, [B,T,hc*D] hidden -> [B,T,hc*D] block input."""
        hc = self.cfg.hc_count
        e = self.fc_embedding(self.pre_fc_norm_embedding(emb)).repeat(1, 1, hc)
        hn = self.pre_fc_norm_hidden(hprev).unflatten(-1, (hc, -1))
        return e + self.fc_hidden(hn).flatten(-2)

    def index_keys(
        self, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """Group keys [B,G,dh] of the indexer: mean of 4 tokens -> norm -> rope at the group start."""
        m = hf()
        ind = self.layers[0].self_attn.indexer
        B, T, _ = hs.shape
        nq = ind.index_n_heads * ind.index_head_dim
        k = ind.index_qk_proj(hs)[..., nq:]
        g = ind.compress_ratio
        pad = (-T) % g
        kp = F.pad(k, (0, 0, 0, pad)).view(B, (T + pad) // g, g, -1)
        kg = ind.k_layernorm(kp.float().mean(dim=2).to(k.dtype))
        return m.apply_rotary_pos_emb(
            kg.unsqueeze(2), cos=cos[:, ::g], sin=sin[:, ::g], unsqueeze_dim=2
        ).squeeze(2)

    def index_queries(
        self, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        """[B,T,heads,dh] indexer queries."""
        m = hf()
        ind = self.layers[0].self_attn.indexer
        B, T, _ = hs.shape
        nq = ind.index_n_heads * ind.index_head_dim
        q = ind.q_layernorm(
            ind.index_qk_proj(hs)[..., :nq].reshape(
                B, T, ind.index_n_heads, ind.index_head_dim
            )
        )
        return m.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)

    @torch.no_grad()
    def select(
        self, iq: torch.Tensor, ik: torch.Tensor, vis: torch.Tensor
    ) -> torch.Tensor:
        """Selected pass-1 token positions [Qc, budget+group-1] (-1 = none) for queries with `vis` visible tokens.

        Mirrors `select_compression_indices`: complete groups only, top budget//group by the indexer score, then the
        unfinished group's tokens outside the budget.
        """
        ind = self.layers[0].self_attn.indexer
        g, budget = ind.compress_ratio, ind.token_budget
        scores = torch.einsum("qhd,gd->qhg", iq.float(), ik.float()).relu_().sum(
            1
        ) / math.sqrt(ind.index_head_dim)
        vis = vis.clamp_min(0)
        complete = vis // g
        cand = torch.arange(scores.shape[-1], device=scores.device)
        scores.masked_fill_(cand[None] >= complete[:, None], float("-inf"))
        top, gi = scores.topk(min(budget // g, scores.shape[-1]), dim=-1)
        gi = gi.masked_fill(top == float("-inf"), -1)
        off = torch.arange(g, device=scores.device)
        tok = (gi[..., None] * g + off).flatten(-2).clamp_min(-1)
        if tok.shape[-1] < budget:
            tok = F.pad(tok, (0, budget - tok.shape[-1]), value=-1)
        tail = complete[:, None] * g + off[:-1]
        return torch.cat((tok, tail.masked_fill(tail >= vis[:, None], -1)), dim=-1)

    def attention(self, hs, cos, sin, s: int, ik, banks_k, banks_v, qchunk: int):
        """Self-attention of pass s; returns (out [B,T,D], k, v [B,kv,T,hd], ik)."""
        m = hf()
        sa = self.layers[0].self_attn
        B, T, _ = hs.shape
        assert B == 1, "one sequence per call"
        hd = sa.head_dim
        q, gate = torch.chunk(sa.q_proj(hs).view(B, T, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = sa.q_norm(q).transpose(1, 2)
        k = sa.k_norm(sa.k_proj(hs).view(B, T, -1, hd)).transpose(1, 2)
        v = sa.v_proj(hs).view(B, T, -1, hd).transpose(1, 2)
        q, k = m.apply_rotary_pos_emb(q, k, cos, sin)
        with (
            torch.no_grad()
        ):  # the top-k has no gradient: keep the indexer out of the graph
            if ik is None:
                ik = self.index_keys(hs, cos, sin)
            iq = self.index_queries(hs, cos, sin)
        kcat = torch.cat([*banks_k, k], dim=2)[0]  # [kv, s*T, hd]
        vcat = torch.cat([*banks_v, v], dim=2)[0]
        nh, nkv = q.shape[1], k.shape[1]
        outs = []
        pos = torch.arange(T, device=hs.device)
        for c0 in range(0, T, qchunk):
            c1 = min(T, c0 + qchunk)
            qpos = pos[c0:c1]
            sel = self.select(iq[0, c0:c1], ik[0], qpos - (s - 1) + 1)
            extra = []
            for j in range(
                2, s + 1
            ):  # chain keys: pass j at position q-(s-j), bank j-1
                p = qpos - (s - j)
                extra.append(torch.where(p >= 0, (j - 1) * T + p, -1)[:, None])
            idx = torch.cat([sel, *extra], dim=-1) if extra else sel
            outs.append(
                checkpoint(
                    _gather_attention,
                    q[0, :, c0:c1],
                    kcat,
                    vcat,
                    idx,
                    nkv,
                    use_reentrant=False,
                )
            )
        out = torch.cat(outs, dim=0).reshape(B, T, nh * hd)
        out = sa.o_proj(out * torch.sigmoid(gate))
        return out, k, v, ik

    def one_pass(self, emb, hprev, cos, sin, s, ik, qchunk, *banks):
        n = s - 1
        banks_k, banks_v = list(banks[:n]), list(banks[n:])
        layer = self.layers[0]
        res = self.fuse(emb, hprev)
        hs, hyper_in, inj = layer.attn_hyper_connection(res)
        out, k, v, ik = self.attention(hs, cos, sin, s, ik, banks_k, banks_v, qchunk)
        res = hyper_in + (out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        hs, hyper_in, inj = layer.mlp_hyper_connection(res)
        out = layer.mlp(hs)
        res = hyper_in + (out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        return res, k, v, ik

    # ------------------------------------------------------------------ chain

    def passes(
        self, ids, h, embed_w, n_steps: int = 3, ckpt: bool = False, qchunk: int = 512
    ):
        """Teacher-forced chain over one sequence.

        ids [T], h [T, hc*D] trunk hidden states (pre final mixer). Returns a list of n_steps `h_next` tensors
        [T, hc*D]; entry s-1 at position p is pass s run at p (inputs x_p and the previous pass's h_next at p-1) and
        predicts x_{p+1}. It is the s-th draft of the chain anchored at q = p-s+1, so anchor q's step s lives at
        position q+s-1 and predicts x_{q+s}. Position 0 has no previous hidden state and is not meaningful.
        """
        T = ids.shape[0]
        emb = F.embedding(ids, embed_w)[None]
        dtype = emb.dtype
        cos, sin = rope_tables(self.cfg, T, emb.device, dtype)
        hprev = F.pad(h, (0, 0, 1, 0))[:-1][None].to(dtype)
        banks_k: list[torch.Tensor] = []
        banks_v: list[torch.Tensor] = []
        ik = None
        outs = []
        for s in range(1, n_steps + 1):
            args = (emb, hprev, cos, sin, s, ik, qchunk, *banks_k, *banks_v)
            if ckpt and torch.is_grad_enabled():
                res, k, v, ik = checkpoint(self.one_pass, *args, use_reentrant=False)
            else:
                res, k, v, ik = self.one_pass(*args)
            banks_k.append(k)
            banks_v.append(v)
            outs.append(res[0])
            hprev = F.pad(res, (0, 0, 1, 0))[:, :-1]
        return outs

    def head_input(self, res: torch.Tensor) -> torch.Tensor:
        """Final mixer before the output projection: [N, hc*D] -> [N, D]."""
        return self.hyper_connection_mixer(res)


class _Rows(torch.autograd.Function):
    """x.index_select(1, idx) whose backward is an atomic `index_add_` (autograd's advanced-indexing backward sorts the
    ~10^6 indices per chunk and is ~30x slower)."""

    @staticmethod
    def forward(ctx, x, idx):
        ctx.save_for_backward(idx)
        ctx.shape = x.shape
        return x.index_select(1, idx)

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        gx = torch.zeros(ctx.shape, dtype=torch.float32, device=g.device)
        gx.index_add_(1, idx, g.float())
        return gx.to(g.dtype), None


def _gather_attention(q, kcat, vcat, idx, nkv):
    """q [nh, Qc, hd], kcat/vcat [nkv, S, hd], idx [Qc, N] (-1 = none) -> [Qc, nh*hd]."""
    nh, Qc, hd = q.shape
    N = idx.shape[1]
    valid = idx >= 0
    safe = idx.clamp_min(0).flatten()
    kk = (
        _Rows.apply(kcat, safe).view(nkv, Qc, N, hd).transpose(0, 1)
    )  # [Qc, nkv, N, hd]
    vv = _Rows.apply(vcat, safe).view(nkv, Qc, N, hd).transpose(0, 1)
    qq = q.transpose(0, 1).reshape(Qc, nkv, nh // nkv, hd)
    o = F.scaled_dot_product_attention(
        qq, kk, vv, attn_mask=valid[:, None, None, :], scale=hd**-0.5
    )
    return o.reshape(Qc, nh * hd)


# ---------------------------------------------------------------------- weights


def read_tensors(
    src: str | Path, names: dict[str, str], device="cpu"
) -> dict[str, torch.Tensor]:
    """{out_name: tensor} for checkpoint names, from a consolidated .safetensors file or an HF dir (index.json)."""
    from safetensors import safe_open

    src = Path(src)
    if src.is_file():
        files = {n: src for n in names.values()}
    else:
        wm = json.loads((src / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        files = {n: src / wm[n] for n in names.values()}
    out = {}
    for path in sorted(set(files.values())):
        with safe_open(str(path), framework="pt", device=device) as f:
            keys = set(f.keys())
            for o, n in names.items():
                if files[n] == path:
                    key = n if n in keys else o
                    if key in keys:
                        out[o] = f.get_tensor(key)
    missing = set(names) - set(out)
    if missing:
        raise KeyError(f"{src}: missing {sorted(missing)[:5]} ({len(missing)})")
    return out


def mtp_names(src: str | Path) -> list[str]:
    from safetensors import safe_open

    src = Path(src)
    if src.is_file():
        with safe_open(str(src), framework="pt") as f:
            return sorted(k for k in f.keys() if k.startswith("mtp."))
    wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    return sorted(k for k in wm if k.startswith("mtp."))


def load_mtp_state(src: str | Path, device="cpu") -> dict[str, torch.Tensor]:
    """Head tensors keyed as MTPHead's state_dict (the checkpoint's `mtp.` prefix removed)."""
    return read_tensors(src, {n[4:]: n for n in mtp_names(src)}, device)


def load_trunk_head(src: str | Path, device="cpu") -> dict[str, torch.Tensor]:
    return read_tensors(src, TRUNK_KEYS, device)


def save_mtp_state(state: dict[str, torch.Tensor], path: str | Path) -> None:
    from safetensors.torch import save_file

    save_file(
        {f"mtp.{k}": v.detach().to("cpu").contiguous() for k, v in state.items()},
        str(path),
        metadata={"format": "pt"},
    )


def build_head(
    cfg, state: dict[str, torch.Tensor] | None, dtype=torch.bfloat16, device="cpu"
) -> MTPHead:
    head = MTPHead(cfg)
    if state is not None:
        head.load_state_dict(
            state, strict=True
        )  # names are the checkpoint's minus `mtp.`
    head.to(device=device, dtype=dtype)
    return head


def mixer_logits(trunk: dict[str, torch.Tensor], cfg):
    """Callable h[N,hc*D] (trunk residual) -> trunk logits [N,V]: the trunk's own final mixer + lm_head."""
    m = hf()
    mixer = m.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict(
        {k[len("mixer.") :]: v for k, v in trunk.items() if k.startswith("mixer.")}
    )
    return mixer, trunk["lm_head"]


# ---------------------------------------------------------------------- HTTP range fetch


def _get(url: str, start: int, end: int, tries: int = 6) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as exc:
            if i == tries - 1:
                raise
            print(f"retry {i + 1}: {exc}", file=sys.stderr)
            time.sleep(2 * (i + 1))
    raise AssertionError


def fetch(out: Path, repo: str = REPO, rev: str = REVISION) -> None:
    """mtp.safetensors (31 tensors) and trunk_head.safetensors (embedding, lm_head, final mixer) by range requests."""
    from safetensors.torch import save_file

    base = f"https://huggingface.co/{repo}/resolve/{rev}"
    index = json.loads(_get(f"{base}/model.safetensors.index.json", 0, 10_000_000))
    wm = index["weight_map"]
    want = {
        "mtp.safetensors": [n for n in wm if n.startswith("mtp.")],
        "trunk_head.safetensors": list(TRUNK_KEYS.values()),
    }
    dt = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    headers: dict[str, tuple[int, dict]] = {}
    out.mkdir(parents=True, exist_ok=True)
    for fname, names in want.items():
        tensors = {}
        for n in names:
            shard = wm[n]
            if shard not in headers:
                url = f"{base}/{shard}"
                (n_hdr,) = struct.unpack("<Q", _get(url, 0, 7))
                headers[shard] = (8 + n_hdr, json.loads(_get(url, 8, 8 + n_hdr - 1)))
            data_start, hdr = headers[shard]
            meta = hdr[n]
            a, b = meta["data_offsets"]
            raw = bytearray(b - a)
            step = 256 * 2**20
            for o in range(0, b - a, step):
                e = min(b - a, o + step)
                raw[o:e] = _get(
                    f"{base}/{shard}", data_start + a + o, data_start + a + e - 1
                )
            t = (
                torch.frombuffer(raw, dtype=dt[meta["dtype"]])
                .reshape(meta["shape"])
                .clone()
            )
            key = (
                n
                if fname == "mtp.safetensors"
                else next(k for k, v in TRUNK_KEYS.items() if v == n)
            )
            tensors[key] = t
            print(f"{fname}: {key} {tuple(t.shape)} {b - a} B", flush=True)
        save_file(
            tensors,
            str(out / fname),
            metadata={"format": "pt", "repo": repo, "revision": rev},
        )


# ---------------------------------------------------------------------- selftest


def init_random(head: nn.Module) -> None:
    """Random weights for CPU tests (the module's own parameters are uninitialised until a checkpoint is loaded)."""
    with torch.no_grad():
        for n, p in head.named_parameters():
            if "norm" in n:
                p.copy_(torch.randn_like(p) * (0.5 if p.ndim == 1 else 0.1))
            else:
                p.normal_(0, 0.08)
        head.layers[0].self_attn.indexer.index_qk_proj.weight.mul_(
            4
        )  # a decisive top-k


def selftest() -> None:
    """Chain passes equal transformers' own decoder layer (full dense sequence, its indexer + mask) where the two coincide."""
    m = hf()
    torch.manual_seed(0)
    cfg = text_config(tiny=True)
    head = MTPHead(cfg).float()
    init_random(head)
    head.eval()
    T, D = 150, cfg.hidden_size
    V = 97
    embed_w = torch.randn(V, D) * 0.5
    ids = torch.randint(0, V, (T,))
    h = torch.randn(T, cfg.hc_count * D) * 0.7
    layer = head.layers[0]
    cos, sin = rope_tables(cfg, T, "cpu", torch.float32)
    # rope tables == transformers'
    rot = m.Qwen4MoeTextRotaryEmbedding(cfg)
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    rc, rs = rot(torch.zeros(1, T, D), pos)
    assert torch.allclose(cos, rc, atol=1e-6) and torch.allclose(sin, rs, atol=1e-6), (
        "rope tables differ"
    )
    counts = torch.arange(0, T + 1)

    def ref_layer(res):  # transformers' decoder layer over a full sequence
        return layer(res, position_embeddings=(cos, sin), attention_mask=counts)

    with torch.no_grad():
        outs = head.passes(ids, h, embed_w, n_steps=3, qchunk=64)
        emb = F.embedding(ids, embed_w)[None]
        hprev1 = F.pad(h, (0, 0, 1, 0))[:-1][None]
        res1 = head.fuse(emb, hprev1)
        ref1 = ref_layer(res1)[0]
        err1 = (outs[0] - ref1).abs().max().item()
        print(
            f"step 1 vs transformers decoder layer: max abs err {err1:.2e} (ref scale {ref1.abs().mean():.2f})"
        )
        assert err1 < 2e-4

        # step 2 at q: replace position q's input with the chain input, read the layer output at q
        h1 = outs[0]
        worst2 = 0.0
        qs2 = [q for q in range(8, T) if q % 4 != 3]
        for q in qs2[::5]:
            x = res1.clone()
            x[0, q] = head.fuse(emb[:, q : q + 1], h1[q - 1][None, None])[0, 0]
            worst2 = max(worst2, (ref_layer(x)[0, q] - outs[1][q]).abs().max().item())
        print(f"step 2 vs transformers (positions q%4!=3): max abs err {worst2:.2e}")
        assert worst2 < 2e-4

        # step 3 at q: positions q-1 (pass 2) and q (pass 3) replaced
        worst3 = 0.0
        for q in [q for q in range(10, T) if q % 4 in (1, 2)][::5]:
            x2 = res1.clone()
            x2[0, q - 1] = head.fuse(emb[:, q - 1 : q], h1[q - 2][None, None])[0, 0]
            h2_prev = ref_layer(x2)[0, q - 1]
            x3 = x2.clone()
            x3[0, q] = head.fuse(emb[:, q : q + 1], h2_prev[None, None])[0, 0]
            worst3 = max(worst3, (ref_layer(x3)[0, q] - outs[2][q]).abs().max().item())
        print(
            f"step 3 vs transformers (positions q%4 in 1,2): max abs err {worst3:.2e}"
        )
        assert worst3 < 2e-4

        # sparsity really bites: dense causal attention differs
        G = (T + 3) // 4
        assert G > cfg.indexer_budget // 4, (
            "selftest config must make the top-k binding"
        )

    # gradients flow to the trainable weights through the chain, not to the indexer
    head.train()
    outs = head.passes(ids, h, embed_w, n_steps=3, ckpt=True, qchunk=64)
    sum(o[8:].pow(2).mean() for o in outs).backward()
    assert (
        head.fc_hidden.weight.grad is not None
        and head.layers[0].mlp.experts.down_proj.grad is not None
    )
    assert head.layers[0].self_attn.indexer.index_qk_proj.weight.grad is None
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", type=Path, default=ROOT / "data/mtp/hf")
    f.add_argument("--repo", default=REPO)
    f.add_argument("--rev", default=REVISION)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.out, a.repo, a.rev)
    else:
        selftest()


if __name__ == "__main__":
    main()
