# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["tiktoken>=0.9", "transformers==5.26.*", "xgrammar"]  # xgrammar: imported by tokenization_qwen4.py
# ///
"""Checks train/format.py on real SFT windows: uv run train/test_format.py [windows.jsonl]

Picks windows from the file (default data/sft-v1/val.jsonl): a trained turn with
reasoning, a window mixing weight-0 and weight-1 assistant turns, a trained edit, and
(when the file has one) a trained turn without reasoning. Each runs in both loss modes:
think block masked (default) and trained (`--train-thinking`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from format import IGNORE, ROOT, THINKING, encode_window, load  # noqa: E402

PICKS = {
    "reasoning": lambda r: any(
        m.get("weight") == 1 and m.get("reasoning_content") for m in r["messages"]
    ),
    "mixed_weights": lambda r: (
        {m.get("weight") for m in r["messages"] if m["role"] == "assistant"} == {0, 1}
    ),
    "trained_edit": lambda r: any(
        m.get("weight") == 1
        and any(c["function"]["name"] == "edit" for c in m.get("tool_calls", []))
        for m in r["messages"]
    ),
    "no_reasoning": lambda r: any(
        m.get("weight") == 1 and not (m.get("reasoning_content") or "").strip()
        for m in r["messages"]
        if m["role"] == "assistant"
    ),
}
OPTIONAL = {"no_reasoning"}


def pick(path: Path, all_trained: bool = False) -> dict[str, dict]:
    found = {}
    picks = {
        name: pred
        for name, pred in PICKS.items()
        if name != "mixed_weights" or not all_trained
    }
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            for name, pred in picks.items():
                if name not in found and r["meta"]["est_tokens"] < 30000 and pred(r):
                    found[name] = r
                    break  # one role per window
            if len(found) == len(picks):
                return found
    if missing := set(picks) - OPTIONAL - set(found):
        raise SystemExit(f"{path}: missing windows for {missing}")
    return found


def runs(labels: list[int]) -> list[list[int]]:
    out, cur = [], []
    for l in labels:
        if l == IGNORE:
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append(l)
    return out + ([cur] if cur else [])


def chat_ids(tok, msgs: list[dict], tools: list[dict], **kw) -> list[int]:
    ids = tok.apply_chat_template(
        msgs, tools=tools, tokenize=True, return_dict=True, **THINKING, **kw
    )["input_ids"]
    return list(
        ids[0] if ids and isinstance(ids[0], list) else ids
    )  # the Qwen4 tokenizer returns a batch of one


def check(name: str, rec: dict, tok, enc, train_thinking: bool = False) -> None:
    name = f"{name}{'+think' if train_thinking else ''}"
    ids, labels = encode_window(enc, rec, train_thinking)
    assert len(ids) == len(labels), name
    msgs = [{k: v for k, v in m.items() if k != "weight"} for m in rec["messages"]]

    # Same ids as the tokenizer's own chat path, which is what the server feeds the model.
    ref = chat_ids(tok, msgs, rec["tools"], add_generation_prompt=False)
    assert ids == ref, (
        f"{name}: ids differ from apply_chat_template ({len(ids)} vs {len(ref)} tokens)"
    )

    # Trained turns are exactly the weight-1 assistant turns. The think block is untrained by default;
    # with --train-thinking its reasoning and closing tag are trained, the opening tag never is.
    asst = [m for m in rec["messages"] if m["role"] == "assistant"]
    want = [m for m in asst if m.get("weight") == 1]
    spans = [tok.decode(r) for r in runs(labels)]
    assert len(spans) == len(want), (
        f"{name}: {len(spans)} trained spans for {len(want)} weight-1 turns"
    )
    for m, text in zip(want, spans):
        assert text.endswith("<|im_end|>"), (
            f"{name}: span does not end the turn: {text[-40:]!r}"
        )
        reasoning = (m.get("reasoning_content") or "").strip()
        assert "<think>" not in text, f"{name}: opening think tag trained"
        if train_thinking:
            assert text.count("</think>") == 1, (
                f"{name}: closing think tag not trained once"
            )
            assert reasoning[:60] in text.split("</think>")[0], (
                f"{name}: reasoning not trained"
            )
            if not reasoning:
                assert text.startswith("</think>"), (
                    f"{name}: empty think block does not lead the span"
                )
        else:
            assert "</think>" not in text, f"{name}: think tokens trained"
            if reasoning:
                assert reasoning[:60] not in text, f"{name}: reasoning trained"
        for c in m.get("tool_calls", []):
            assert f"<function={c['function']['name']}>" in text, (
                f"{name}: call {c['function']['name']} not trained"
            )
        content = (m.get("content") or "").strip()
        if content:
            assert content[:60] in text, f"{name}: content not trained"
    assert sum(l != IGNORE for l in labels) < len(labels), name

    # Each trained turn starts exactly where the server's generation prompt ends.
    k = next(i for i, m in enumerate(rec["messages"]) if m.get("weight") == 1)
    gen = chat_ids(tok, msgs[:k], rec["tools"], add_generation_prompt=True)
    assert ids[: len(gen)] == gen, (
        f"{name}: training prefix differs from the generation prompt"
    )
    first = next(i for i, l in enumerate(labels) if l != IGNORE)
    assert first >= len(gen), f"{name}: loss starts inside the generation prompt"
    if train_thinking:  # the opening <think> is the generation prompt's last token; loss starts right after it
        assert first == len(gen), (
            f"{name}: loss starts {first - len(gen)} tokens after the generation prompt"
        )
    print(
        f"ok {name}: {len(ids)} tokens, {sum(l != IGNORE for l in labels)} trained, {len(spans)} turns"
    )


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/sft-v1/val.jsonl"
    tok, enc = load()
    for name, rec in pick(path, all_trained="--all-trained" in sys.argv[2:]).items():
        for train_thinking in (False, True):
            check(name, rec, tok, enc, train_thinking)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
