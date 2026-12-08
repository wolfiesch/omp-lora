"""Tests for trajectory quality and strict schema filtering in rft/export.py."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import rft.export as ex


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "read",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "glob",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "glob": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["glob"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def _context(cwd: str = "/tmp/work/demo"):
    return {
        "system": [{"role": "system", "content": "You are OMP."}],
        "user": {"role": "user", "content": "Fix the bug in a.py"},
        "tools": _tools(),
        "mutated_context": False,
    }


def _row(task: str = "task-1", rep: int = 0, passed: bool = True, tool_errors: int = 0):
    return {
        "task": task,
        "repo": "demo",
        "split": "train",
        "rep": rep,
        "model": "qwen4-35b-a3b",
        "passed": passed,
        "output_tokens": 300,
        "turns": 2,
        "tool_errors": tool_errors,
        "work": "/tmp/work",
        "cwd": "/tmp/work/demo",
        "omp_version": "19.4.5",
    }


def _ev_assistant(
    text: str = "", calls: list[tuple[str, dict]] = (), tokens: int = 120
):
    content = []
    if text:
        content.append({"type": "text", "text": text})
    for idx, (name, args) in enumerate(calls):
        content.append(
            {"type": "toolCall", "id": f"c{idx}", "name": name, "arguments": args}
        )
    return {
        "type": "message_end",
        "message": {
            "role": "assistant",
            "content": content,
            "usage": {"output": tokens},
        },
    }


def _ev_tool(call_id: str, name: str, text: str, is_error: bool = False):
    return {
        "type": "message_end",
        "message": {
            "role": "toolResult",
            "toolCallId": call_id,
            "toolName": name,
            "content": [{"type": "text", "text": text}],
            "isError": is_error,
        },
    }


class _StubSegment:
    def __init__(self, tag: str, text: str):
        self.tag = tag
        self.text = text
        self.allow_special = True


class _StubTokenizer:
    def tokenize_segment(self, text: str, allow_special: bool = True):
        return [1, 2]


class _StubEncoder:
    tok = _StubTokenizer()

    def encode(self, messages, tools, **_kw):
        segs = []
        for m in messages:
            if m["role"] == "assistant":
                segs.append(_StubSegment("asst/role", "<|im_start|>assistant\n"))
                segs.append(_StubSegment("asst/text", m.get("content") or "call"))
        return segs


def _clean_events(
    read_args: dict | None = None, turn_tokens: int = 150, extra_calls=()
):
    args = read_args if read_args is not None else {"path": "a.py:1-5"}
    calls = [("read", args), *extra_calls]
    events = [_ev_assistant(calls=calls, tokens=turn_tokens)]
    events.append(_ev_tool("c0", "read", "### a.py#AA11]\n[a.py#AA11]\n1|x = 1\n"))
    for idx, (name, _) in enumerate(extra_calls, start=1):
        events.append(_ev_tool(f"c{idx}", name, "ok"))
    events.append(
        _ev_assistant(
            calls=[("edit", {"input": "[a.py#AA11]\nPUT 1.:1:\nx = 2\n"})],
            tokens=100,
        )
    )
    events.append(_ev_tool("c0", "edit", "[a.py#BB22]\n1|x = 2\n"))
    events.append(_ev_assistant(text="Done.", tokens=50))
    return events


def test_schema_invalid_read_glob_and_numeric_key_rejected(tmp_path: Path):
    for bad_tool, bad_args in (
        ("read", {"path": "a.py", "offset": "28", "limit": "15"}),
        ("read", {"1": "50", "path": "a.py"}),
    ):
        assert bad_tool == "read"
        _, _, _, _, flags = ex.trajectory(_row(), _context(), _clean_events(bad_args))
        assert not flags["schema_ok"]

    _, _, _, _, glob_flags = ex.trajectory(
        _row(),
        _context(),
        _clean_events(extra_calls=[("glob", {"path": ".", "pattern": "**/*.py"})]),
    )
    assert not glob_flags["schema_ok"]

    inputs = [
        (_row("bad-read", 0), _context(), _clean_events({"1": "50", "path": "a.py"})),
        (
            _row("bad-glob", 0),
            _context(),
            _clean_events(extra_calls=[("glob", {"path": ".", "pattern": "**/*.py"})]),
        ),
        (
            _row("clean-read", 0),
            _context(),
            _clean_events(
                {"path": "a.py:10-50"},
                extra_calls=[("glob", {"path": ".", "glob": "**/*.py"})],
            ),
        ),
    ]
    counts = ex.export(
        inputs, _StubEncoder(), tmp_path / "out", keep=2, val_fraction=0.0
    )
    assert counts["drop_schema_invalid"] == 2
    assert counts["sft"] == 1
    exported = [
        json.loads(line)
        for line in (tmp_path / "out/sft.jsonl").read_text().splitlines()
    ]
    assert [r["meta"]["task"] for r in exported] == ["clean-read"]


def test_strip_ignored_args_keeps_rollout_with_executed_call(tmp_path: Path):
    inputs = [
        (
            _row("offset-read", 0),
            _context(),
            _clean_events({"path": "a.py", "offset": "28", "limit": "15"}),
        ),
        (
            _row("pattern-glob", 0),
            _context(),
            _clean_events(
                extra_calls=[("glob", {"glob": "**/*.py", "pattern": "**/*.py"})]
            ),
        ),
        # Stripping cannot repair a call that misses a required argument.
        (
            _row("missing-glob", 0),
            _context(),
            _clean_events(extra_calls=[("glob", {"path": ".", "pattern": "**/*.py"})]),
        ),
    ]
    counts = ex.export(
        inputs,
        _StubEncoder(),
        tmp_path / "out",
        keep=2,
        val_fraction=0.0,
        strip_ignored_args=True,
    )
    assert counts["drop_schema_invalid"] == 1
    assert counts["stripped_args"] == 4
    assert counts["sft"] == 2
    calls = sorted(
        tc["function"]["name"] + " " + tc["function"]["arguments"]
        for line in (tmp_path / "out/sft.jsonl").read_text().splitlines()
        for m in json.loads(line)["messages"]
        for tc in m.get("tool_calls") or []
        if tc["function"]["name"] in {"read", "glob"}
    )
    assert calls == [
        'glob {"glob": "**/*.py"}',
        'read {"path": "a.py"}',
        'read {"path": "a.py:1-5"}',
    ]


def test_xml_leak_web_search_and_turn_cap(tmp_path: Path):
    xml_events = _clean_events()
    xml_events[-1] = _ev_assistant(
        text="\n<function=read>\n<parameter=path>\na.py\n</parameter>\n<parameter=196-246\n</parameter>\n</function>\n</tool_call>",
        tokens=80,
    )
    ws_events = _clean_events(extra_calls=[("web_search", {"query": "django fix"})])
    long_turn_events = _clean_events(turn_tokens=5000)

    inputs = [
        (_row("xml-leak", 0), _context(), xml_events),
        (_row("web-search", 0), _context(), ws_events),
        (_row("long-turn", 0), _context(), long_turn_events),
        (_row("clean", 0), _context(), _clean_events(turn_tokens=4096)),
    ]
    counts = ex.export(
        inputs,
        _StubEncoder(),
        tmp_path / "strict",
        keep=2,
        val_fraction=0.0,
        max_turn_tokens=4096,
    )
    assert counts["drop_xml_leak"] == 1
    assert counts["drop_web_search"] == 1
    assert counts["drop_max_turn_tokens"] == 1
    assert counts["sft"] == 1
    exported = [
        json.loads(line)
        for line in (tmp_path / "strict/sft.jsonl").read_text().splitlines()
    ]
    assert [r["meta"]["task"] for r in exported] == ["clean"]

    # allow_web_search=True lets the web_search rollout in while still dropping xml/long turn
    counts_ws = ex.export(
        [(_row("web-search", 0), _context(), ws_events)],
        _StubEncoder(),
        tmp_path / "ws",
        keep=2,
        val_fraction=0.0,
        allow_web_search=True,
    )
    assert counts_ws["sft"] == 1


def test_swe_run_inputs_loader(tmp_path: Path):
    run = tmp_path / "swe-run"
    (run / "results").mkdir(parents=True)
    (run / "contexts").mkdir()
    (run / "events").mkdir()
    (run / "run.json").write_text(
        json.dumps({"serve_model": "qwen4-35b-a3b", "omp_version": "19.4.5"})
    )
    (run / "scores.json").write_text(json.dumps({"resolved_ids": ["repo__demo-1"]}))
    (run / "contexts" / "repo__demo-1.json").write_text(
        json.dumps(
            {
                "system": [{"role": "system", "content": "sys"}],
                "user": {"role": "user", "content": "Fix /testbed/a.py"},
                "tools": _tools(),
                "mutated_context": False,
            }
        )
    )
    (run / "results" / "repo__demo-1.json").write_text(
        json.dumps(
            {
                "instance_id": "repo__demo-1",
                "repo": "repo/demo",
                "status": "ok",
                "output_tokens": 250,
                "turns": 3,
                "tool_errors": 0,
            }
        )
    )
    evs = [
        _ev_assistant(calls=[("read", {"path": "/testbed/a.py:1-5"})], tokens=100),
        _ev_tool("c0", "read", "### a.py#AA11]\n[/testbed/a.py#AA11]\n1|x = 1\n"),
        _ev_assistant(
            calls=[("edit", {"input": "[/testbed/a.py#AA11]\nPUT 1.:1:\nx = 2\n"})],
            tokens=100,
        ),
        _ev_tool("c0", "edit", "[/testbed/a.py#BB22]\n1|x = 2\n"),
        _ev_assistant(text="Done.", tokens=50),
    ]
    (run / "events" / "repo__demo-1.jsonl").write_text(
        "\n".join(json.dumps(e) for e in evs) + "\n"
    )

    counts = ex.export(
        ex.swe_run_inputs(run),
        _StubEncoder(),
        tmp_path / "swe-out",
        keep=2,
        val_fraction=0.0,
    )
    assert counts["sft"] == 1


def test_swe_run_inputs_dotted_rollout_stems(tmp_path: Path):
    """SWE-smith ids contain dots and rollouts add `.r<k>`: each stem must load its own events and score."""
    run = tmp_path / "smith-run"
    for sub in ("results", "contexts", "events"):
        (run / sub).mkdir(parents=True)
    iid = "org__demo.1a2b3c4d.combine_file__abc123"
    (run / "run.json").write_text(json.dumps({"serve_model": "qwen4-35b-a3b"}))
    (run / "scores.json").write_text(
        json.dumps({"resolved": {f"{iid}.r0": True, f"{iid}.r1": False}})
    )
    evs = [
        _ev_assistant(calls=[("read", {"path": "/testbed/a.py:1-5"})], tokens=100),
        _ev_tool("c0", "read", "### a.py#AA11]\n[/testbed/a.py#AA11]\n1|x = 1\n"),
        _ev_assistant(
            calls=[("edit", {"input": "[/testbed/a.py#AA11]\nPUT 1.:1:\nx = 2\n"})],
            tokens=100,
        ),
        _ev_tool("c0", "edit", "[/testbed/a.py#BB22]\n1|x = 2\n"),
        _ev_assistant(text="Done.", tokens=50),
    ]
    body = "\n".join(json.dumps(e) for e in evs) + "\n"
    with gzip.open(run / "events" / f"{iid}.r0.jsonl.gz", "wt") as fh:
        fh.write(body)
    (run / "events" / f"{iid}.r1.jsonl").write_text(body)
    for rep in (0, 1):
        stem = f"{iid}.r{rep}"
        (run / "contexts" / f"{stem}.json").write_text(
            json.dumps(
                {
                    "system": [{"role": "system", "content": "sys"}],
                    "user": {"role": "user", "content": "Fix /testbed/a.py"},
                    "tools": _tools(),
                    "mutated_context": False,
                }
            )
        )
        (run / "results" / f"{stem}.json").write_text(
            json.dumps(
                {
                    "instance_id": iid,
                    "rep": rep,
                    "repo": "org/demo",
                    "status": "ok",
                    "output_tokens": 250,
                    "turns": 3,
                    "tool_errors": 0,
                }
            )
        )

    rows = list(ex.swe_run_inputs(run))
    assert [(r[0]["rep"], r[0]["passed"], len(r[2])) for r in rows] == [
        (0, True, len(evs)),
        (1, False, len(evs)),
    ]
    counts = ex.export(
        iter(rows), _StubEncoder(), tmp_path / "smith-out", keep=2, val_fraction=0.0
    )
    assert counts["sft"] == 1


def _bash_then_bad_turns_events():
    bad_read = {"path": "a.py", "offset": "28", "limit": "15"}
    return [
        _ev_assistant(calls=[("bash", {"command": "pytest -q"})], tokens=100),
        _ev_tool("c0", "bash", "1 failed\n", is_error=True),
        _ev_assistant(calls=[("read", bad_read)], tokens=100),
        _ev_tool("c0", "read", "### a.py#AA11]\n[a.py#AA11]\n1|x = 1\n"),
        _ev_assistant(
            calls=[("edit", {"input": "[b.py#CC33]\nPUT 1.:1:\nx = 3\n"})], tokens=100
        ),
        _ev_tool("c0", "edit", "no such anchor", is_error=True),
        _ev_assistant(
            calls=[("edit", {"input": "[a.py#AA11]\nPUT 1.:1:\nx = 2\n"})], tokens=100
        ),
        _ev_tool("c0", "edit", "[a.py#BB22]\n1|x = 2\n"),
        _ev_assistant(text="Done.", tokens=50),
    ]


def _weights(record):
    return [m["weight"] for m in record["messages"] if m["role"] == "assistant"]


def test_allow_bash_errors_ignores_failing_test_runs_only(tmp_path: Path):
    bash_only = [
        _ev_assistant(calls=[("bash", {"command": "pytest -q"})], tokens=100),
        _ev_tool("c0", "bash", "1 failed\n", is_error=True),
    ] + _clean_events()
    row = _row(tool_errors=1)

    def run(**kw):
        return ex.export(
            [(row, _context(), bash_only)],
            _StubEncoder(),
            tmp_path / str(sorted(kw)),
            keep=2,
            val_fraction=0.0,
            **kw,
        )

    assert run().get("sft", 0) == 0
    counts = run(allow_bash_errors=True)
    assert counts["sft"] == 1 and counts["rollouts_with_bash_errors"] == 1
    # a non-bash tool error still disqualifies without --mask-bad-turns
    counts = ex.export(
        [(_row(tool_errors=2), _context(), _bash_then_bad_turns_events())],
        _StubEncoder(),
        tmp_path / "mixed",
        keep=2,
        val_fraction=0.0,
        allow_bash_errors=True,
    )
    assert counts.get("sft", 0) == 0


def test_mask_bad_turns_zero_weights_only_the_offending_turns(tmp_path: Path):
    record, _, grounded, _, flags = ex.trajectory(
        _row(tool_errors=2),
        _context(),
        _bash_then_bad_turns_events(),
        mask_bad_turns=True,
        allow_bash_errors=True,
    )
    # turns: bash (clean), bad read args (schema), ungrounded+errored edit, good edit, final text
    assert _weights(record) == [1, 0, 0, 1, 1]
    assert grounded and flags["masked_turns"] == 2
    assert not flags["schema_ok"]
    counts = ex.export(
        [(_row(tool_errors=2), _context(), _bash_then_bad_turns_events())],
        _StubEncoder(),
        tmp_path / "out",
        keep=2,
        val_fraction=0.0,
        mask_bad_turns=True,
        allow_bash_errors=True,
    )
    assert counts["sft"] == 1 and counts["masked_turns"] == 2
    assert "drop_schema_invalid" not in counts

    # XML leaks are still rejected outright
    leak = _bash_then_bad_turns_events()
    leak[-1] = _ev_assistant(text="<function=read>\n<parameter=path>\na.py", tokens=50)
    counts = ex.export(
        [(_row(), _context(), leak)],
        _StubEncoder(),
        tmp_path / "leak",
        keep=2,
        val_fraction=0.0,
        mask_bad_turns=True,
    )
    assert counts.get("sft", 0) == 0 and counts["drop_xml_leak"] == 1


def test_window_record_splits_preserves_request_and_grounds_edits(tmp_path: Path):
    # Long trajectory: read(a.py#AA11), many padded reads pushing AA11 out of context, then edit using AA11, then final text.
    events = [
        _ev_assistant(calls=[("read", {"path": "a.py:1-5"})], tokens=100),
        _ev_tool("c0", "read", "### a.py#AA11]\n[a.py#AA11]\n1|x = 1\n" + ("p" * 200)),
    ]
    for i in range(4):
        events.append(_ev_assistant(calls=[("read", {"path": f"b{i}.py:1-5"})], tokens=100))
        events.append(_ev_tool("c0", "read", f"### b{i}.py#BB{i}0]\n1|y = {i}\n" + ("q" * 260)))
    events.append(_ev_assistant(calls=[("edit", {"input": "[a.py#AA11]\nPUT 1.:1:\nx = 2\n"})], tokens=100))
    events.append(_ev_tool("c0", "edit", "[a.py#CC33]\n1|x = 2\n"))
    events.append(_ev_assistant(text="Done.", tokens=50))

    rec, _, grounded, _, _ = ex.trajectory(_row("long-1", 0), _context(), events)
    assert grounded

    # Force window_tokens small enough to split across multiple windows but large enough for header + 1-2 blocks
    header_tok = sum(ex._msg_tokens(m) for m in rec["messages"][:2]) + len(json.dumps(rec["tools"])) // 3
    one_blk = ex._msg_tokens(rec["messages"][4]) + ex._msg_tokens(rec["messages"][5])
    limit = header_tok + int(one_blk * 2.5)
    windows, dropped = ex.window_record(rec, limit)
    assert len(windows) >= 2
    assert dropped == 0
    for idx, w in enumerate(windows):
        assert w["meta"]["id"] == f"long-1-0-w{idx}"
        assert w["messages"][:2] == rec["messages"][:2]
        assert w["meta"]["est_tokens"] <= limit + 20
        # No dangling tool_calls without matching tool responses
        pending_ids = set()
        for m in w["messages"][2:]:
            if m["role"] == "assistant":
                for tc in m.get("tool_calls") or []:
                    pending_ids.add(tc["id"])
            elif m["role"] == "tool":
                pending_ids.discard(m["tool_call_id"])
        assert not pending_ids

    # Export with window_tokens emits windowed rows without dropping the trajectory
    counts = ex.export(
        [(_row("long-1", 0), _context(), events)],
        _StubEncoder(),
        tmp_path / "win",
        keep=2,
        val_fraction=0.0,
        window_tokens=limit,
    )
    assert counts["windowed_records"] == 1
    assert counts["windows_emitted"] == len(windows)
    assert counts["sft"] == len(windows)
    # In the later window containing edit([a.py#AA11]), a.py#AA11 fell out of context so edit must be masked to weight=0
    edit_weights = [
        m["weight"]
        for line in (tmp_path / "win/sft.jsonl").read_text().splitlines()
        for m in json.loads(line)["messages"]
        if m["role"] == "assistant"
        and any(tc["function"]["name"] == "edit" for tc in (m.get("tool_calls") or []))
    ]
    assert edit_weights == [0]



def test_scrub_env_rewrites_tailnet_names_and_keeps_arguments_valid():
    # Built at runtime so no literal tailnet name or address appears in the public export scan.
    a, b = (f"{name}.ts" + ".net" for name in ("tail0example", "tail1example"))
    ip = "100." + "101.2.3"
    args = json.dumps({"command": f"cat /etc/resolv.conf\n{a} ping {ip}"})
    row = {
        "messages": [
            {"role": "tool", "content": f"search {a} {b}\n"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": args}}]},
        ]
    }
    out = ex.scrub_env(row)
    assert out["messages"][0]["content"] == "search <TAILNET_HOST> <TAILNET_HOST>\n"
    decoded = json.loads(out["messages"][1]["tool_calls"][0]["function"]["arguments"])
    assert decoded == {"command": "cat /etc/resolv.conf\n<TAILNET_HOST> ping <TAILNET_IP>"}
    clean = {"function": {"arguments": '{"path": "a.py"}'}}
    assert ex.scrub_env(clean) == clean
