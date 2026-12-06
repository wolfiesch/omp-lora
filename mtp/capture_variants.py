#!/usr/bin/env python3
"""Capture OMP prompts for the eval harness variants `tools/capture_prompts.py` does not cover by default.

The eval runs behind data/eval/* used three prompt shapes:
  full     OMP's default tool set with the user's custom agents (data/prompts/omp-<ver>, already captured)
  noagents full tool set, bundled agents only (profile `qwen4-eval-noagents`: no agents/ directory)
  lean     `--no-lsp --tools read,grep,glob,edit,write,bash` (harness `lean` of eval/run.py)

This reuses the scripted-model capture of `tools/capture_prompts.py` (no model server is started: a fake
chat-completions endpoint on a local port answers OMP) and writes `data/mtp/prompts/<variant>/omp-<ver>/...`
in the same layout. `mtp/data.py` tries every captured variant per session and keeps the one whose token
count matches the server's prompt usage.

    uv run mtp/capture_variants.py noagents lean
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEAN_FLAGS = ["--no-lsp", "--tools", "read,grep,glob,edit,write,bash"]
VARIANTS = {
    "noagents": {"agents": False, "flags": []},
    "lean": {"agents": True, "flags": LEAN_FLAGS},
}


def load_capture():
    spec = importlib.util.spec_from_file_location(
        "omp_lora_capture_prompts", ROOT / "tools/capture_prompts.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def label_main_without_task(cp):
    """Without the `task` tool nothing spawns subagents and the capture cannot tell which request is the main agent's.

    The only request is the main agent's: write the session_init record `extract` looks for.
    """
    original = cp.extract

    def extract(log_dir, sess_dir, cwd, out_dir, version, intent):
        for f in sorted(log_dir.glob("req-*.json"))[:1]:
            msgs = json.loads(f.read_bytes()).get("messages", [])
            system = "\n\n".join(
                m["content"]
                if isinstance(m["content"], str)
                else "".join(p.get("text", "") for p in m["content"])
                for m in msgs
                if m.get("role") in ("system", "developer")
            )
            rec = {
                "type": "custom",
                "customType": "session_init",
                "systemPrompt": [system],
                "agent": "main",
            }
            (sess_dir / "main-init.jsonl").write_text(json.dumps(rec) + "\n")
        return original(log_dir, sess_dir, cwd, out_dir, version, intent)

    cp.extract = extract


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("variants", nargs="+", choices=sorted(VARIANTS))
    ap.add_argument("--out", default=str(ROOT / "data/mtp/prompts"))
    ap.add_argument("--port", type=int, default=18097)
    args = ap.parse_args()

    cp = load_capture()
    base_flags = list(cp.OMP_FLAGS)
    user_agents = cp.USER_AGENTS
    label_main_without_task(cp)
    for name in args.variants:
        spec = VARIANTS[name]
        cp.CAPTURE_PROFILE = f"omp-lora-capture-mtp-{name}"
        cp.OMP_FLAGS = base_flags + spec["flags"]
        no_agents = Path(tempfile.mkdtemp(prefix="omp-lora-noagents-"))
        cp.USER_AGENTS = user_agents if spec["agents"] else no_agents
        cap_args = argparse.Namespace(
            out=str(Path(args.out) / name), port=args.port, keep=False
        )
        cp.capture(cap_args)


if __name__ == "__main__":
    main()
