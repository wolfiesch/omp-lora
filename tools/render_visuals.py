# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright>=1.48"]
# ///
"""Render the README and model-card charts in docs/assets/ from the numbers below.

    uv run tools/render_visuals.py            # every chart, rendered by the installed Google Chrome
    uv run tools/render_visuals.py --html     # also keep the HTML next to each PNG
    uv run tools/render_visuals.py --video    # MP4s for X in dist/video/ instead: animate in, then hold
    uv run tools/render_visuals.py --gif      # the MP4s plus looping GIFs (1280 px, 30 fps) beside them

Every number comes from a README results table; the source table is named beside it. The style follows
omp.sh and Tern: black surface, Geist and Geist Mono, ink grays, and the omp magenta-to-violet gradient
for the published adapter. Base and other comparison arms stay gray.

Video mode plays CHOREOGRAPHY in the chart page, steps its paused animations frame by frame, and encodes
the screenshots with ffmpeg: H.264 High, yuv420p BT.709, 60 fps, 1920 px wide, which X accepts as is.
Markup hooks: .rv fades in as one block, .count counts up, .bar and .seg grow from the left, .vbar grows
upward, and .dot-m slides from its data-from position.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"
VIDEO_DIR = ROOT / "dist" / "video"
VIDEO_W, FPS = 1920, 60

# README "Full 500/500 SWE-bench Verified" table and the paragraph under it.
SWE500 = {
    "base": (299, 500),
    "mask": (372, 500),
    "delta_pts": 14.6,
    "ci": (10.8, 18.4),
    "only_mask": 87,
    "only_base": 14,
    "shards": [
        ("tasks-100", 61, 76),
        ("shard 0", 59, 71),
        ("shard 1", 62, 78),
        ("shard 2", 52, 67),
        ("shard 3", 65, 80),
    ],
    "cost": [
        ("Output tokens per task", 34666, 13765, "{:,}"),
        ("Wall time per task", 436.7, 189.0, "{:.0f} s"),
        ("Tasks that hit the 600 s limit", 211, 33, "{:,}"),
        ("Tasks with an empty patch", 124, 5, "{:,}"),
    ],
    "difficulty": [
        ("< 15 min", 194, 144, 160),
        ("15 min – 1 h", 261, 146, 193),
        ("1 – 4 h", 42, 8, 19),
    ],
}

# README "Public LoRA v3" 100-task table, the pv2/pv2.1 table, and the matched MTP head table;
# per-step agreement from data/mtp/v3t-mask/eval-{shipped,tuned}.json (148 test sequences).
ABLATION = [
    ("Base, no adapter", "Qwen4-35B-A3B, fused bf16", 61, False),
    ("pv2.1", "Self-distilled from base's own passing rollouts", 58, False),
    ("v3t-think", "Teacher actions and reasoning, both trained", 68, False),
    ("v3t-mask", "Teacher actions trained, reasoning masked", 76, True),
]
MTP_STEPS = [("Step 1", 85.2, 85.3), ("Step 2", 53.8, 80.9), ("Step 3", 29.9, 75.4)]

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700'
    '&family=Geist+Mono:wght@400;500&display=block" rel="stylesheet">'
)

CSS = """
:root {
  --bg: #000; --elev: #0a0a0c;
  --fg: oklch(97% 0 0); --dim: oklch(82% .005 280); --faint: oklch(58% .008 280); --ghost: oklch(42% .008 280);
  --rule: oklch(100% 0 0 / .08); --rule-strong: oklch(100% 0 0 / .14);
  --magenta: oklch(70% .24 340); --violet: #9b4dff; --cyan: oklch(81% .14 200);
  --brand: linear-gradient(90deg, #ed4abf 0%, #9b4dff 100%);
  --base: oklch(100% 0 0 / .2);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: transparent; }
body { font-family: "Geist", ui-sans-serif, system-ui, sans-serif; color: var(--fg);
  font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased; }
.card { position: relative; overflow: hidden; border-radius: 24px; border: 1px solid var(--rule-strong);
  background:
    radial-gradient(ellipse 60% 55% at 100% 100%, oklch(70% .24 340 / .16), transparent 70%),
    radial-gradient(ellipse 45% 45% at 0% 0%, oklch(55% .2 295 / .10), transparent 70%),
    var(--bg); }
.card::before { content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(var(--rule) 1px, transparent 1px), linear-gradient(90deg, var(--rule) 1px, transparent 1px);
  background-size: 48px 48px; opacity: .22;
  mask-image: radial-gradient(ellipse 80% 80% at 50% 40%, #000 20%, transparent 90%); }
.inner { position: relative; height: 100%; display: flex; flex-direction: column; }
.eyebrow { font-family: "Geist Mono", ui-monospace, monospace; font-size: 12px; letter-spacing: .16em;
  text-transform: uppercase; color: var(--faint); display: flex; align-items: center; gap: 10px; }
.eyebrow b { color: var(--magenta); font-weight: 500; }
.eyebrow .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--magenta); box-shadow: 0 0 12px var(--magenta); }
h1 { font-weight: 600; letter-spacing: -.03em; line-height: 1.05; }
.sub { color: var(--faint); font-size: 16px; }
.grad { background: var(--brand); -webkit-background-clip: text; background-clip: text; color: transparent; }
.legend { display: flex; gap: 22px; font-size: 14px; color: var(--dim); }
.legend span { display: inline-flex; align-items: center; gap: 8px; }
.sw { width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
.sw.base { background: var(--base); } .sw.mask { background: var(--brand); }
.cols { display: grid; flex: 1; min-height: 0; }
.col { display: flex; flex-direction: column; min-width: 0; }
.col + .col { border-left: 1px solid var(--rule); }
.sec { font-family: "Geist Mono", monospace; font-size: 12px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--faint); display: flex; align-items: center; gap: 12px; }
.sec i { font-style: normal; color: var(--magenta); }
.sec::after { content: ""; flex: 1; height: 1px; background: var(--rule); }
.track { position: relative; height: 10px; border-radius: 999px; background: oklch(100% 0 0 / .05); }
.bar { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 999px; }
.bar.base { background: var(--base); } .bar.mask { background: var(--brand); box-shadow: 0 0 18px oklch(70% .24 340 / .35); }
.num { font-family: "Geist Mono", monospace; font-size: 14px; color: var(--dim); }
.delta { font-family: "Geist Mono", monospace; font-size: 14px; color: var(--magenta); text-align: right; }
.foot { font-family: "Geist Mono", monospace; font-size: 11.5px; letter-spacing: .06em; color: var(--ghost);
  display: flex; justify-content: space-between; }
"""


def page(body: str, w: int, h: int) -> str:
    return (
        f"<!doctype html><html><head><meta charset='utf-8'>{FONTS}<style>{CSS}"
        f".card{{width:{w}px;height:{h}px}}</style></head><body>{body}</body></html>"
    )


def pct(n: int, d: int) -> float:
    return 100 * n / d


def overview() -> str:
    s = SWE500
    b, m = pct(*s["base"]), pct(*s["mask"])
    lo, hi = 45, 85  # shard axis, percent

    def x(v: float) -> float:
        return 100 * (v - lo) / (hi - lo)

    ticks = (50, 60, 70, 80)
    lines = "".join(
        f"<div style='position:absolute;left:{x(t)}%;top:-18px;bottom:-18px;width:1px;background:var(--rule)'></div>"
        for t in ticks
    )
    labels = "".join(
        f"<div class='num' style='position:absolute;left:{x(t)}%;top:30px;transform:translateX(-50%);"
        f"font-size:11px;color:var(--ghost)'>{t}%</div>"
        for t in ticks
    )
    shard_rows = ""
    for i, (name, bv, mv) in enumerate(s["shards"]):
        axis = lines + (labels if i == len(s["shards"]) - 1 else "")
        shard_rows += f"""
        <div class="rv" style="display:grid;grid-template-columns:96px 1fr 120px 52px;align-items:center;gap:18px;height:50px">
          <div style="font-size:15px;color:var(--dim)">{name}</div>
          <div style="position:relative;height:14px">{axis}
            <div class="seg" style="position:absolute;top:6px;height:2px;left:{x(bv)}%;width:{x(mv) - x(bv)}%;background:linear-gradient(90deg,oklch(100% 0 0/.25),#ed4abf)"></div>
            <div style="position:absolute;top:0;left:calc({x(bv)}% - 7px);width:14px;height:14px;border-radius:50%;background:#000;border:2px solid oklch(100% 0 0/.45)"></div>
            <div class="dot-m" data-from="calc({x(bv)}% - 7px)" style="position:absolute;top:0;left:calc({x(mv)}% - 7px);width:14px;height:14px;border-radius:50%;background:var(--brand);box-shadow:0 0 14px oklch(70% .24 340/.6)"></div>
          </div>
          <div class="num" style="text-align:right"><span style="color:var(--faint)">{bv}</span> → <span style="color:var(--fg)">{mv}</span> / 100</div>
          <div class="delta">+{mv - bv}</div>
        </div>"""

    cost_rows = ""
    for label, bv, mv, fmt in s["cost"]:
        ratio = 100 * mv / bv
        change = 100 * (mv - bv) / bv
        cost_rows += f"""
        <div class="rv" style="display:grid;grid-template-columns:1fr 72px;column-gap:18px;row-gap:9px;align-items:center">
          <div style="display:flex;justify-content:space-between;align-items:baseline">
            <span style="font-size:15px;color:var(--dim)">{label}</span>
            <span class="num"><span style="color:var(--faint)">{fmt.format(bv)}</span> → <span style="color:var(--fg)">{fmt.format(mv)}</span></span>
          </div>
          <div class="delta" style="grid-row:span 2;font-size:20px;font-family:Geist;font-weight:600;letter-spacing:-.02em">−{abs(change):.0f}%</div>
          <div style="display:flex;flex-direction:column;gap:5px">
            <div class="track" style="height:7px"><div class="bar base" style="width:100%"></div></div>
            <div class="track" style="height:7px"><div class="bar mask" style="width:{ratio}%"></div></div>
          </div>
        </div>"""

    diff_rows = ""
    for label, n, bv, mv in s["difficulty"]:
        bp, mp = pct(bv, n), pct(mv, n)
        diff_rows += f"""
        <div class="rv" style="display:grid;grid-template-columns:128px 1fr 150px;gap:18px;align-items:center">
          <div><div style="font-size:15px;color:var(--dim)">{label}</div><div class="num" style="font-size:11.5px;color:var(--ghost)">{n} tasks</div></div>
          <div style="display:flex;flex-direction:column;gap:5px">
            <div class="track" style="height:7px"><div class="bar base" style="width:{bp}%"></div></div>
            <div class="track" style="height:7px"><div class="bar mask" style="width:{mp}%"></div></div>
          </div>
          <div class="num" style="text-align:right"><span style="color:var(--faint)">{bp:.0f}%</span> → <span style="color:var(--fg)">{mp:.0f}%</span></div>
        </div>"""

    body = f"""
<div class="card"><div class="inner" style="padding:52px 60px 34px">
  <div style="display:flex;justify-content:space-between;align-items:flex-end">
    <div>
      <div class="eyebrow"><span class="dot"></span>omp-lora v3 <span style="color:var(--ghost)">/</span> SWE-bench Verified, all 500 tasks</div>
      <h1 style="font-size:42px;margin-top:16px">Qwen4-35B-A3B <span style="color:var(--faint)">+</span> <span class="grad">omp v3 LoRA</span></h1>
      <div class="sub" style="margin-top:10px">Merged bf16 on vLLM · stock oh-my-pi 19.4.5 · 600 s per task</div>
    </div>
    <div class="legend"><span><i class="sw base"></i>Base model</span><span><i class="sw mask"></i>v3t-mask adapter</span></div>
  </div>
  <div class="cols" style="grid-template-columns:1fr 1fr;margin-top:38px">
    <div class="col" style="padding-right:52px">
      <div class="sec"><i>01</i>Resolved</div>
      <div class="rv" style="display:flex;align-items:flex-end;gap:30px;margin-top:20px">
        <div>
          <div class="grad count" style="font-size:104px;font-weight:600;letter-spacing:-.05em;line-height:.9">{m:.1f}%</div>
          <div class="num" style="margin-top:12px">{s["mask"][0]} / {s["mask"][1]} tasks</div>
        </div>
        <div style="padding-bottom:4px">
          <div class="count" style="font-size:40px;font-weight:500;letter-spacing:-.04em;color:var(--faint);line-height:1">{b:.1f}%</div>
          <div class="num" style="margin-top:12px;color:var(--faint)">base, {s["base"][0]} / {s["base"][1]}</div>
        </div>
      </div>
      <div class="rv" style="margin-top:22px;font-size:15px;color:var(--dim);line-height:1.6">
        <span style="color:var(--magenta);font-weight:600">+{s["delta_pts"]} points</span>, 95% CI +{s["ci"][0]} to +{s["ci"][1]}.
        {s["only_mask"]} tasks solved only with the adapter, {s["only_base"]} only by base.
      </div>
      <div class="sec" style="margin-top:34px">Every 100-task shard improves</div>
      <div style="margin-top:10px">{shard_rows}</div>
    </div>
    <div class="col" style="padding-left:52px">
      <div class="sec"><i>02</i>Cost per task</div>
      <div style="display:flex;flex-direction:column;gap:22px;margin-top:24px">{cost_rows}</div>
      <div class="sec" style="margin-top:36px"><i>03</i>Resolved by estimated fix time</div>
      <div style="display:flex;flex-direction:column;gap:18px;margin-top:22px">{diff_rows}</div>
    </div>
  </div>
  <div class="foot" style="margin-top:20px"><span>Paired bootstrap over 500 tasks, 10,000 draws</span><span>omp-lora</span></div>
</div></div>"""
    return page(body, 1600, 840)


def bar_rows(
    rows: list[tuple[str, str, float, str, bool]], label_w: int, num_w: int
) -> str:
    """Labeled horizontal bars on a 0-100 scale: (name, description, value, value text, published)."""
    out = ""
    for name, desc, v, text, ours in rows:
        cls = "mask" if ours else "base"
        color = "var(--fg)" if ours else "var(--dim)"
        val = f"<span class='{'grad ' if ours else ''}count'>{text}</span>"
        out += f"""
        <div class="rv" style="display:grid;grid-template-columns:{label_w}px 1fr {num_w}px;gap:22px;align-items:center">
          <div><div style="font-size:16px;font-weight:{600 if ours else 500};color:{color}">{name}</div>
               <div style="font-size:13px;color:var(--faint);margin-top:3px">{desc}</div></div>
          <div class="track" style="height:12px"><div class="bar {cls}" style="width:{v}%"></div></div>
          <div style="font-size:26px;font-weight:600;letter-spacing:-.03em;text-align:right;color:{color}">{val}</div>
        </div>"""
    return out


def stat_row(items: list[tuple[str, str]]) -> str:
    return "".join(
        f"""<div class="rv" style="flex:1;padding:0 28px;border-left:1px solid var(--rule)">
              <div style="font-size:30px;font-weight:600;letter-spacing:-.03em">{big}</div>
              <div style="font-size:13.5px;color:var(--faint);margin-top:6px;line-height:1.45">{small}</div></div>"""
        for big, small in items
    )


def mtp_plot() -> str:
    """Per-step draft agreement, shipped against matched head, on a 0-100% axis."""
    plot_h = 300  # pixels for 100% agreement

    def column(v: float, ours: bool) -> str:
        fill = (
            "background:linear-gradient(180deg,#ed4abf,#9b4dff);box-shadow:0 0 22px oklch(70% .24 340/.35)"
            if ours
            else "background:var(--base)"
        )
        color = "var(--fg)" if ours else "var(--faint)"
        return (
            f"<div class='vbar' style='position:relative;width:58px;height:{plot_h * v / 100:.1f}px;border-radius:8px 8px 2px 2px;{fill}'>"
            f"<div class='num count' style='position:absolute;bottom:calc(100% + 8px);left:50%;transform:translateX(-50%);color:{color}'>{v:.1f}</div></div>"
        )

    bars = "".join(
        f"<div style='flex:1;display:flex;justify-content:center;align-items:flex-end;gap:12px'>{column(sv, False)}{column(tv, True)}</div>"
        for _, sv, tv in MTP_STEPS
    )
    steps = "".join(
        f"<div style='flex:1;text-align:center;font-size:15px;color:var(--dim)'>{step}</div>"
        for step, _, _ in MTP_STEPS
    )
    gridlines = "".join(
        f"<div style='position:absolute;left:-44px;right:0;bottom:{plot_h * t / 100}px;border-top:1px solid {'var(--rule-strong)' if t == 0 else 'var(--rule)'}'></div>"
        f"<div class='num' style='position:absolute;left:-44px;bottom:{plot_h * t / 100 + 4}px;font-size:11px;color:var(--ghost)'>{t}%</div>"
        for t in (0, 25, 50, 75, 100)
    )
    return f"""<div class="rv" style="position:relative;margin:44px 0 0 44px;height:{plot_h}px">{gridlines}
        <div style="position:absolute;inset:0;display:flex">{bars}</div>
      </div>
      <div class="rv" style="display:flex;margin:14px 0 0 44px">{steps}</div>"""


def mtp_head() -> str:
    """README chart: the matched MTP draft head alone.

    Live numbers are the README headline MTP row; tokens per draft round is the pipeline.md matched-head table.
    """
    metrics = "".join(
        f"""<div class="rv" style="padding:20px 0;border-top:1px solid var(--rule)">
              <div style="font-size:32px;font-weight:600;letter-spacing:-.03em">{big}</div>
              <div style="font-size:13.5px;color:var(--faint);margin-top:6px">{small}</div></div>"""
        for big, small in [
            (
                "<span style='color:var(--faint);font-weight:500'>0.511</span> → <span class='grad'>0.753</span>",
                "live draft acceptance, +24.15 pts (95% CI +22.1 to +26.3)",
            ),
            (
                "<span style='color:var(--faint);font-weight:500'>41.4</span> → <span class='grad'>51.5 tok/s</span>",
                "mean decode speed, +24.4%",
            ),
            (
                "<span style='color:var(--faint);font-weight:500'>2.42</span> → <span class='grad'>2.96</span>",
                "tokens per draft round, offline test set",
            ),
            ("60 / 60", "greedy replies identical to the shipped head's"),
        ]
    )
    body = f"""
<div class="card"><div class="inner" style="padding:52px 60px 34px">
  <div style="display:flex;justify-content:space-between;align-items:flex-end">
    <div>
      <div class="eyebrow"><span class="dot"></span>omp-lora v3 <span style="color:var(--ghost)">/</span> matched MTP draft head</div>
      <h1 style="font-size:40px;margin-top:16px">Same replies. <span class="grad">24% faster decode.</span></h1>
    </div>
    <div class="legend"><span><i class="sw base"></i>Shipped head</span><span><i class="sw mask"></i>Matched head</span></div>
  </div>
  <div class="cols" style="grid-template-columns:1.1fr 1fr;margin-top:40px">
    <div class="col" style="padding-right:52px">
      <div class="sec"><i>01</i>Draft agreement by step · 148 held-out sequences</div>
      {mtp_plot()}
    </div>
    <div class="col" style="padding-left:52px">
      <div class="sec"><i>02</i>Results · live: llama.cpp b12973, Q4_K_M + LoRA, 60 turns</div>
      <div style="margin-top:22px">{metrics}</div>
    </div>
  </div>
  <div class="foot" style="margin-top:26px"><span>Trunk: merged v3t-mask · head: non-expert mtp.* weights tuned on its hidden states · live runs A-B-A</span><span>omp-lora</span></div>
</div></div>"""
    return page(body, 1600, 760)


def masking_ablation() -> str:
    """Dataset-card chart: the training-data ablation alone, without the MTP head.

    Wall times are the README v3t 100-task table's "Mean turns / mean wall" row.
    """
    b, m = pct(*SWE500["base"]), pct(*SWE500["mask"])
    stats = stat_row(
        [
            (
                "<span class='grad'>+8 pts</span>",
                "masked over trained reasoning, 95% CI +1 to +16",
            ),
            (
                "<span style='color:var(--faint);font-weight:500'>231 s</span> → <span class='grad'>188 s</span>",
                "mean wall time per task, v3t-think to v3t-mask",
            ),
            (
                f"<span style='color:var(--faint);font-weight:500'>{b:.1f}%</span> → <span class='grad'>{m:.1f}%</span>",
                "all 500 SWE-bench Verified tasks, base to v3t-mask",
            ),
        ]
    )
    body = f"""
<div class="card"><div class="inner" style="padding:52px 60px 34px">
  <div style="display:flex;justify-content:space-between;align-items:flex-end">
    <div>
      <div class="eyebrow"><span class="dot"></span>omp-v3-sft-deepseek-flash <span style="color:var(--ghost)">/</span> training ablation</div>
      <h1 style="font-size:40px;margin-top:16px">Train the teacher's actions. <span class="grad">Mask its reasoning.</span></h1>
    </div>
    <div class="legend"><span><i class="sw base"></i>Comparison</span><span><i class="sw mask"></i>Published</span></div>
  </div>
  <div class="sec" style="margin-top:40px"><i>01</i>Training data · resolved of 100 SWE-bench Verified tasks</div>
  <div style="display:flex;flex-direction:column;gap:30px;margin-top:30px">{bar_rows([(n, d, v, str(v), o) for n, d, v, o in ABLATION], 380, 64)}</div>
  <div style="display:flex;margin-top:auto;margin-left:-28px">{stats}</div>
  <div class="foot" style="margin-top:30px"><span>v3t arms: Qwen4-35B-A3B LoRA trained on this dataset · merged bf16, stock oh-my-pi 19.4.5, 600 s per task</span><span>omp-lora</span></div>
</div></div>"""
    return page(body, 1600, 720)


def social() -> str:
    s = SWE500
    m, b = pct(*s["mask"]), pct(*s["base"])
    _, tok_base, tok_mask, _ = s["cost"][0]
    rows = bar_rows(
        [
            ("Base, no adapter", "Qwen4-35B-A3B, fused bf16", b, f"{b:.1f}%", False),
            (
                "v3t-mask",
                "Teacher actions trained, reasoning masked",
                m,
                f"{m:.1f}%",
                True,
            ),
        ],
        300,
        96,
    )
    # Decode speeds are the README headline MTP row.
    stats = stat_row(
        [
            (
                f"<span class='grad'>+{s['delta_pts']} pts</span>",
                f"over base, 95% CI +{s['ci'][0]} to +{s['ci'][1]}",
            ),
            (
                f"<span style='color:var(--faint);font-weight:500'>{tok_base / 1000:.1f}k</span> → <span class='grad'>{tok_mask / 1000:.1f}k</span>",
                f"output tokens per task, −{100 * (1 - tok_mask / tok_base):.0f}%",
            ),
            (
                "<span style='color:var(--faint);font-weight:500'>41.4</span> → <span class='grad'>51.5 tok/s</span>",
                "decode with the matched MTP head, +24%",
            ),
        ]
    )
    body = f"""
<div class="card"><div class="inner" style="padding:48px 60px 30px">
  <div style="display:flex;justify-content:space-between;align-items:center">
    <div class="eyebrow"><span class="dot"></span>omp-lora <span style="color:var(--ghost)">/</span> v3.0.0</div>
    <div class="legend"><span><i class="sw base"></i>Comparison</span><span><i class="sw mask"></i>Published</span></div>
  </div>
  <div class="rv" style="margin-top:34px;display:flex;align-items:flex-end;gap:34px">
    <div class="grad count" style="font-size:128px;font-weight:600;letter-spacing:-.055em;line-height:.85">{m:.1f}%</div>
    <div style="padding-bottom:8px">
      <h1 style="font-size:32px">SWE-bench Verified</h1>
      <div style="font-size:17px;color:var(--faint);margin-top:8px">Qwen4-35B-A3B + omp v3 LoRA, a coding-agent adapter for stock oh-my-pi</div>
    </div>
  </div>
  <div class="sec" style="margin-top:38px"><i>01</i>Resolved of all 500 tasks · merged bf16, 600 s per task</div>
  <div style="display:flex;flex-direction:column;gap:18px;margin-top:22px">{rows}</div>
  <div style="display:flex;margin-top:auto;margin-left:-28px">{stats}</div>
  <div class="foot" style="margin-top:24px"><span>Stock oh-my-pi 19.4.5 · MTP live: llama.cpp b12973, Q4_K_M + LoRA, 60 turns</span><span>omp-lora</span></div>
</div></div>"""
    return page(body, 1280, 640)


CHARTS = {
    "swe500-overview": overview,
    "masking-ablation": masking_ablation,
    "mtp-head": mtp_head,
    "social-preview": social,
}


async def render_png(browser, name: str, html: str) -> None:
    pg = await browser.new_page(
        device_scale_factor=2, viewport={"width": 1700, "height": 1000}
    )
    await pg.set_content(html, wait_until="networkidle")
    await pg.evaluate("document.fonts.ready")
    await pg.locator(".card").screenshot(
        path=str(ASSETS / f"{name}.png"), omit_background=True
    )
    await pg.close()
    print(f"wrote {ASSETS / f'{name}.png'}")


# Staggered fade-up for headings and .rv blocks in document order, then bars, dots, and counters
# start 150 ms into their block's reveal. Returns the intro length in ms; window.__seek(ms) poses it.
CHOREOGRAPHY = """() => {
  const ease = "cubic-bezier(.16,1,.3,1)", grow = 1100, anims = [], counters = [], at = new Map();
  const play = (el, frames, delay, duration) => {
    const a = el.animate(frames, { delay, duration, easing: ease, fill: "both" });
    a.pause();
    anims.push(a);
    return a;
  };
  const startOf = (el) => {
    for (let p = el; p; p = p.parentElement) if (at.has(p)) return at.get(p);
    return 300;
  };
  const blocks = [];
  for (const el of document.querySelectorAll(".eyebrow, h1, .sub, .legend, .sec, .rv, .foot"))
    if (!blocks.some((b) => b.contains(el))) blocks.push(el);
  blocks.forEach((el, i) => {
    const delay = 200 + 60 * i;
    at.set(el, delay + 150);
    play(el, [{ opacity: 0, transform: "translateY(14px)", filter: "blur(6px)" }, { opacity: 1, transform: "none", filter: "blur(0)" }], delay, 800);
  });
  // Bars keep 40 px of room for their glow; shard segments end exactly where their sliding dot is.
  for (const el of document.querySelectorAll(".bar"))
    play(el, [{ clipPath: "inset(-40px 100% -40px -40px)" }, { clipPath: "inset(-40px)" }], startOf(el), grow);
  for (const el of document.querySelectorAll(".seg"))
    play(el, [{ clipPath: "inset(-40px 100% -40px -40px)" }, { clipPath: "inset(-40px 0px -40px -40px)" }], startOf(el), grow);
  for (const el of document.querySelectorAll(".dot-m"))
    play(el, [{ left: el.dataset.from }, { left: el.style.left }], startOf(el), grow);
  document.querySelectorAll(".vbar").forEach((el, i) => {
    at.set(el, startOf(el) + 90 * i);
    play(el, [{ height: "0px" }, { height: el.style.height }], at.get(el), grow);
  });
  for (const el of document.querySelectorAll(".count")) {
    const [, pre, num, post] = el.textContent.match(/^(\\D*)([\\d.,]+)(.*)$/s);
    const target = parseFloat(num.replaceAll(",", "")), places = (num.split(".")[1] || "").length;
    el.style.minWidth = `${el.getBoundingClientRect().width}px`;
    el.style.textAlign = "right";
    if (getComputedStyle(el).display === "inline") el.style.display = "inline-block";
    counters.push({ el, pre, post, target, places, grouped: num.includes(","), clock: play(el, [], startOf(el), grow) });
  }
  window.__seek = (t) => {
    for (const a of anims) a.currentTime = t;
    for (const c of counters) {
      const v = c.target * (c.clock.effect.getComputedTiming().progress ?? 0);
      c.el.textContent = c.pre + v.toLocaleString("en-US", { minimumFractionDigits: c.places, maximumFractionDigits: c.places, useGrouping: c.grouped }) + c.post;
    }
  };
  return Math.max(...anims.map((a) => a.effect.getComputedTiming().endTime));
}"""


async def render_video(browser, name: str, html: str, hold: float, gif: bool) -> None:
    w, h = map(int, re.search(r"\.card\{width:(\d+)px;height:(\d+)px\}", html).groups())
    pg = await browser.new_page(
        device_scale_factor=VIDEO_W / w, viewport={"width": w, "height": h}
    )
    await pg.set_content(
        html.replace("</style>", "html,body{background:#000}</style>", 1),
        wait_until="networkidle",
    )
    await pg.evaluate("document.fonts.ready")
    intro_ms = await pg.evaluate(CHOREOGRAPHY)
    out = VIDEO_DIR / f"{name}.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        # Frame 0 is the finished card, so X's thumbnail (the first frame) is never the empty card.
        times = [intro_ms] + [
            i * 1000 / FPS for i in range(math.ceil((intro_ms + 250) * FPS / 1000))
        ]
        for i, t in enumerate(times):
            await pg.evaluate("t => window.__seek(t)", t)
            await pg.screenshot(path=f"{tmp}/{i:05d}.png")
        # The last frame is cloned for the hold; bitrate caps keep the intro inside X's upload limits.
        vf = (
            "scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            f"tpad=stop_mode=clone:stop_duration={hold}"
        )
        ffmpeg = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%05d.png",
            "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "14", "-profile:v", "high",
            "-maxrate", "20M", "-bufsize", "40M",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-movflags", "+faststart", str(out),
        )  # fmt: skip
        if await ffmpeg.wait():
            raise SystemExit(f"ffmpeg failed for {out}")
    await pg.close()
    print(f"wrote {out} ({intro_ms / 1000:.1f} s intro + {hold:g} s hold)")
    if gif:
        # One palette for the whole clip; the hold ends on the poster frame, so the loop is seamless.
        gif_out = out.with_suffix(".gif")
        ffmpeg = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
            "-vf", "fps=30,scale=1280:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=diff[p];"
                   "[b][p]paletteuse=dither=sierra2_4a",
            "-loop", "0", str(gif_out),
        )  # fmt: skip
        if await ffmpeg.wait():
            raise SystemExit(f"ffmpeg failed for {gif_out}")
        print(f"wrote {gif_out}")


async def render(keep_html: bool, video: bool, gif: bool, hold: float) -> None:
    from playwright.async_api import async_playwright

    if video:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome")
        for name, build in CHARTS.items():
            html = build()
            if keep_html:
                (ASSETS / f"{name}.html").write_text(html)
            if video:
                await render_video(browser, name, html, hold, gif)
            else:
                await render_png(browser, name, html)
        await browser.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--html", action="store_true", help="keep the rendered HTML next to each PNG"
    )
    ap.add_argument(
        "--video", action="store_true", help="write animated MP4s to dist/video/"
    )
    ap.add_argument(
        "--gif", action="store_true", help="also write looping GIFs; implies --video"
    )
    ap.add_argument(
        "--hold", type=float, default=15, help="seconds to hold the finished card"
    )
    args = ap.parse_args()
    asyncio.run(render(args.html, args.video or args.gif, args.gif, args.hold))
