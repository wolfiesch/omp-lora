#!/usr/bin/env python3
"""Count how many SFT windows carry private markers.

Input: an SFT JSONL (records with messages / tools / meta), an extract.py segment
shard, or a directory of shards. For every marker in the privacy config it counts
the records whose text matches: any match, a match inside trained text
(weight-1 assistant content and tool calls), and a match only in context
(system prompt, tool definitions, user turns, tool results, masked reasoning,
weight-0 assistant turns).

    uv run tools/privacy_audit.py data/sft-v3/train.jsonl data/sft-v3/val.jsonl \
        --json data/report/privacy-sft-v3.json --max-rate email=0 --max-rate home_path=0

Markers come from privacy.local.json (fallback privacy.example.json); see the example
file for the schema. `--max-rate MARKER=FRACTION` fails (exit 1) when the share of
records containing MARKER is above FRACTION; `MARKER:trained=FRACTION` limits the
trained share instead; `MARKER/LABEL=FRACTION` limits one matched string.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_NAMES = ("privacy.local.json", "privacy.example.json")
WORD_L, WORD_R = r"(?<![A-Za-z0-9_-])", r"(?![A-Za-z0-9_-])"
LOOPBACK = re.compile(r"127\.|0\.0\.0\.0|localhost")
BATCH = 40


def load_config(path: str | None = None) -> tuple[dict, Path]:
    """Load the privacy config: an explicit path, else privacy.local.json, else privacy.example.json."""
    candidates = [Path(path)] if path else [ROOT / n for n in CONFIG_NAMES]
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text()), p
    raise SystemExit(
        f"no privacy config found (tried {', '.join(str(c) for c in candidates)})"
    )


# --- auto seeds from the machine's own configuration ---------------------------------------------


def _frontmatter_name(path: Path) -> str | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    m = re.match(r"---\s*\n(.*?)\n---", text, re.DOTALL)
    if not m:
        return None
    n = re.search(r"^name:\s*(\S+)\s*$", m.group(1), re.MULTILINE)
    return n.group(1).strip("'\"") if n else None


def _host_like(name: str) -> bool:
    """Aliases worth matching as text: long enough, not loopback, not a plain word (`pc`, `m4`, `devbox`)."""
    return (
        len(name) >= 5 and bool(re.search(r"[-.\d]", name)) and not LOOPBACK.match(name)
    )


def auto_seeds(cfg: dict) -> dict[str, list[str]]:
    """Names read from this machine: ssh hosts, custom agents, custom skills. Each `auto_seed` value is a path."""
    seed = cfg.get("auto_seed") or {}
    out: dict[str, set[str]] = {
        "private_host": set(),
        "custom_agent": set(),
        "custom_skill": set(),
    }
    if seed.get("ssh_config"):
        p = Path(os.path.expanduser(seed["ssh_config"]))
        if p.is_file():
            for line in p.read_text(errors="replace").splitlines():
                m = re.match(r"\s*(Host|HostName)\s+(.+)", line, re.IGNORECASE)
                if not m:
                    continue
                for tok in m.group(2).split():
                    if not re.search(r"[*?!]", tok) and _host_like(tok):
                        out["private_host"].add(tok)
    if seed.get("ssh_json"):
        p = Path(os.path.expanduser(seed["ssh_json"]))
        if p.is_file():
            for name, h in (json.loads(p.read_text()).get("hosts") or {}).items():
                for tok in (name, h.get("host", "")):
                    if _host_like(tok):
                        out["private_host"].add(tok)
    if seed.get("agents_dir"):
        ignore = set(seed.get("agents_ignore") or [])
        for f in sorted(Path(os.path.expanduser(seed["agents_dir"])).glob("*.md")):
            name = _frontmatter_name(f)
            if name and name not in ignore:
                out["custom_agent"].add(name)
    if seed.get("skills_dir"):
        ignore = set(seed.get("skills_ignore") or [])
        for f in sorted(
            Path(os.path.expanduser(seed["skills_dir"])).glob("*/SKILL.md")
        ):
            name = _frontmatter_name(f) or f.parent.name
            if len(name) >= 6 and name not in ignore:
                out["custom_skill"].add(name)
    return {k: sorted(v) for k, v in out.items() if v}


def resolve_markers(cfg: dict, extra_groups: tuple[str, ...] = ()) -> dict[str, dict]:
    """Merge config markers (plus optional extra groups such as public_markers) with auto seeds."""
    markers: dict[str, dict] = {}
    for group in ("markers", *extra_groups):
        for name, spec in (cfg.get(group) or {}).items():
            markers[name] = {
                **spec,
                "literals": list(spec.get("literals") or []),
                "regexes": list(spec.get("regexes") or []),
            }
    for name, lits in auto_seeds(cfg).items():
        markers.setdefault(name, {"literals": [], "regexes": [], "word": True})
        markers[name]["literals"] = sorted(set(markers[name]["literals"]) | set(lits))
    return markers


def compile_markers(markers: dict[str, dict]) -> dict[str, dict]:
    """One compiled alternation per marker; the matched text is the label."""
    out = {}
    for name, spec in markers.items():
        alts = []
        lits = sorted(set(spec.get("literals") or []), key=len, reverse=True)
        if lits:
            body = "|".join(re.escape(x) for x in lits)
            alts.append(
                f"{WORD_L}(?:{body}){WORD_R}" if spec.get("word") else f"(?:{body})"
            )
        alts.extend(spec.get("regexes") or [])
        if not alts:
            continue
        out[name] = {
            "re": re.compile(
                "|".join(alts), re.IGNORECASE if spec.get("ignore_case") else 0
            ),
            "ignore": re.compile(spec["ignore_re"], re.IGNORECASE)
            if spec.get("ignore_re")
            else None,
            "ignore_case": bool(spec.get("ignore_case")),
            "breakdown": spec.get("breakdown", True),
        }
    return out


def iter_matches(text: str, c: dict):
    """Yield re.Match objects of one compiled marker, minus the marker's ignore pattern."""
    for m in c["re"].finditer(text):
        if c["ignore"] and c["ignore"].search(m.group(0)):
            continue
        yield m


def scan_text(text: str, compiled: dict[str, dict]) -> dict[str, Counter]:
    """marker -> Counter(label -> occurrences) for one string."""
    hits: dict[str, Counter] = {}
    for name, c in compiled.items():
        counter: Counter = Counter()
        for m in iter_matches(text, c):
            s = m.group(0)
            counter[
                (s.lower() if c["ignore_case"] else s) if c["breakdown"] else ""
            ] += 1
        if counter:
            hits[name] = counter
    return hits


# --- record walking ------------------------------------------------------------------------------


def _flatten(x) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        return "\n".join(_flatten(i) for i in x)
    if isinstance(x, dict):
        if isinstance(x.get("text"), str):
            return x["text"]
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def _args_text(args) -> str:
    """Tool-call arguments as the strings they carry; JSON escapes (`\\n`) would otherwise leak into matches."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return args
    out: list[str] = []

    def walk(v) -> None:
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            for k, x in v.items():
                out.append(str(k))
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif v is not None:
            out.append(str(v))

    walk(args)
    return "\n".join(out)


def _is_trained(m: dict) -> bool:
    if "weight" in m:
        return (m["weight"] or 0) > 0
    return bool(m.get("train", True))


def record_parts(rec: dict):
    """Yield (bucket, source, text); bucket is `trained` or `context`."""
    tools = rec.get("tools")
    if tools:
        yield "context", "tools", json.dumps(tools, ensure_ascii=False)
    for m in rec.get("messages", []):
        role = m.get("role")
        if role == "assistant":
            bucket = "trained" if _is_trained(m) else "context"
            if m.get("content"):
                yield bucket, "assistant_text", _flatten(m["content"])
            if m.get("reasoning_content"):
                yield "context", "reasoning_masked", _flatten(m["reasoning_content"])
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                yield (
                    bucket,
                    "assistant_toolcall",
                    f"{fn.get('name', '')}\n{_args_text(fn.get('arguments'))}",
                )
        else:
            source = {"system": "system", "user": "user", "tool": "tool_result"}.get(
                role, role or "unknown"
            )
            yield "context", source, _flatten(m.get("content"))


_COMPILED: dict[str, dict] = {}
_CACHE: dict[str, dict[str, Counter]] = {}


def _init_worker(markers: dict[str, dict]) -> None:
    _COMPILED.update(compile_markers(markers))


def scan_record(
    rec: dict, compiled: dict[str, dict], cache: dict | None = None
) -> dict[str, dict]:
    """marker -> {"labels": {label: {"trained": n, "context": n}}, "sources": {bucket:source}}."""
    out: dict[str, dict] = {}
    for bucket, source, text in record_parts(rec):
        if not text:
            continue
        hits = None
        big = cache is not None and source in ("system", "tools") and len(text) > 2000
        if big:
            hits = cache.get(text)
        if hits is None:
            hits = scan_text(text, compiled)
            if big:
                cache[text] = hits
        for name, counter in hits.items():
            e = out.setdefault(name, {"labels": {}, "sources": set()})
            e["sources"].add(f"{bucket}:{source}")
            for label, n in counter.items():
                e["labels"].setdefault(label, {"trained": 0, "context": 0})[bucket] += n
    return out


def _scan_batch(lines: list[str]) -> list[dict]:
    res = []
    for line in lines:
        found = scan_record(json.loads(line), _COMPILED, _CACHE)
        res.append(
            {
                k: {"labels": v["labels"], "sources": sorted(v["sources"])}
                for k, v in found.items()
            }
        )
    return res


def iter_lines(path: Path):
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    for f in files:
        if f.name.endswith(".tokens.jsonl"):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield line


def _empty() -> dict:
    return {
        "any": 0,
        "trained": 0,
        "context_any": 0,
        "context_only": 0,
        "matches_trained": 0,
        "matches_context": 0,
        "labels": {},
        "sources": Counter(),
    }


def audit(path: Path, markers: dict[str, dict], workers: int) -> dict:
    n = 0
    agg: dict[str, dict] = {name: _empty() for name in markers}

    def fold(results: list[dict]) -> None:
        nonlocal n
        for r in results:
            n += 1
            for name, e in r.items():
                a = agg[name]
                t = sum(v["trained"] for v in e["labels"].values())
                c = sum(v["context"] for v in e["labels"].values())
                a["any"] += 1
                a["trained"] += t > 0
                a["context_any"] += c > 0
                a["context_only"] += t == 0 and c > 0
                a["matches_trained"] += t
                a["matches_context"] += c
                a["sources"].update(e["sources"])
                for label, v in e["labels"].items():
                    la = a["labels"].setdefault(
                        label, {"any": 0, "trained": 0, "context_only": 0}
                    )
                    la["any"] += 1
                    la["trained"] += v["trained"] > 0
                    la["context_only"] += v["trained"] == 0 and v["context"] > 0

    def batches():
        buf: list[str] = []
        for line in iter_lines(path):
            buf.append(line)
            if len(buf) == BATCH:
                yield buf
                buf = []
        if buf:
            yield buf

    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(markers,)
    ) as pool:
        for results in pool.map(_scan_batch, batches()):
            fold(results)
    for a in agg.values():
        a["sources"] = dict(sorted(a["sources"].items()))
        a["labels"] = dict(sorted(a["labels"].items(), key=lambda kv: -kv[1]["any"]))
    return {"path": str(path), "records": n, "markers": agg}


# --- reporting -----------------------------------------------------------------------------------


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def print_table(res: dict, top: int) -> None:
    n = res["records"]
    print(f"\n{res['path']}  ({n} records)")
    print(
        f"{'marker':<44}{'any':>7}{'':>8}{'trained':>9}{'':>8}{'ctx-only':>10}{'':>8}"
    )
    for name, a in res["markers"].items():
        print(
            f"{name:<44}{a['any']:>7}{pct(a['any'], n):>8}{a['trained']:>9}{pct(a['trained'], n):>8}{a['context_only']:>10}{pct(a['context_only'], n):>8}"
        )
        for label, v in list(a["labels"].items())[:top]:
            if label:
                print(
                    f"  {label[:42]:<42}{v['any']:>7}{pct(v['any'], n):>8}{v['trained']:>9}{pct(v['trained'], n):>8}"
                )


def check_limits(results: list[dict], limits: list[str]) -> list[str]:
    failures = []
    for spec in limits:
        key, _, frac = spec.rpartition("=")
        if not key:
            raise SystemExit(f"--max-rate expects MARKER=FRACTION, got {spec!r}")
        metric = "any"
        if key.endswith(":trained"):
            key, metric = key[: -len(":trained")], "trained"
        marker, _, label = key.partition("/")
        for res in results:
            a = res["markers"].get(marker)
            if a is None:
                raise SystemExit(f"--max-rate: unknown marker {marker!r}")
            k = a["labels"].get(label, {}).get(metric, 0) if label else a[metric]
            n = res["records"]
            if n and k / n > float(frac):
                failures.append(
                    f"{res['path']}: {key} {metric} rate {k}/{n} = {k / n:.4f} > {frac}"
                )
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "paths",
        nargs="+",
        help="SFT JSONL files, segment shards, or directories of shards",
    )
    ap.add_argument(
        "--config",
        help="privacy config (default privacy.local.json, then privacy.example.json)",
    )
    ap.add_argument("--json", help="write the full report here")
    ap.add_argument(
        "--max-rate",
        action="append",
        default=[],
        metavar="MARKER=FRACTION",
        help="fail when exceeded; repeatable",
    )
    ap.add_argument(
        "--top", type=int, default=6, help="matched strings listed under each marker"
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    cfg, cfg_path = load_config(args.config)
    markers = resolve_markers(cfg)
    sizes = {
        k: {"literals": len(v["literals"]), "regexes": len(v["regexes"])}
        for k, v in markers.items()
    }
    print(
        f"config: {cfg_path.name}; markers: "
        + ", ".join(f"{k}({s['literals']}+{s['regexes']})" for k, s in sizes.items()),
        file=sys.stderr,
    )
    results = [audit(Path(p), markers, args.workers) for p in args.paths]
    for res in results:
        print_table(res, args.top)
    failures = check_limits(results, args.max_rate)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        report = {
            "config": cfg_path.name,
            "marker_sizes": sizes,
            "inputs": results,
            "failures": failures,
        }
        Path(args.json).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    for f in failures:
        print("FAIL:", f, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
