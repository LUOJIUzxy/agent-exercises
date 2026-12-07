"""The small agent loop every exercise shares: tools, a model interface, and the loop.

Messages use the OpenAI chat format. Two models implement `complete(messages, tools)`:
`Scripted` replays fixed replies (tests, no network) and `OpenAIModel` calls the API.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tiktoken

_ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the arguments object
    fn: Callable[..., Any]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def tool(description: str, **properties: str | dict[str, Any]) -> Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a Tool. Each keyword is an argument: a JSON type name or a full schema."""

    def wrap(fn: Callable[..., Any]) -> Tool:
        props = {k: {"type": v} if isinstance(v, str) else v for k, v in properties.items()}
        schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
        return Tool(fn.__name__, description, schema, fn)

    return wrap


@dataclass
class Reply:
    text: str = ""
    calls: list[dict[str, Any]] = field(default_factory=list)  # {"id", "name", "args"}
    usage: dict[str, int] = field(default_factory=dict)  # prompt, cached, completion


def call(name: str, call_id: str = "", **args: Any) -> dict[str, Any]:
    return {"id": call_id or f"call_{name}", "name": name, "args": args}


class Scripted:
    """Replays replies in order. A turn is text, a Reply, or a function of (messages, tools)."""

    def __init__(self, *turns: Any) -> None:
        self.turns = list(turns)
        self.seen: list[list[dict[str, Any]]] = []  # the messages of every request

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[Tool] = ()) -> Reply:
        self.seen.append([dict(m) for m in messages])
        if not self.turns:
            raise AssertionError("Scripted model ran out of turns")
        turn = self.turns.pop(0)
        if callable(turn):
            turn = turn(messages, tools)
        return Reply(text=turn) if isinstance(turn, str) else turn


def _credentials() -> tuple[str, str]:
    """API key and model from the environment, else from the tax agent's .env next door."""
    from dotenv import dotenv_values

    neighbour = dotenv_values(Path(__file__).resolve().parent.parent / "tax-agent" / ".env")
    key = os.environ.get("OPENAI_API_KEY") or neighbour.get("OPENAI_API_KEY") or ""
    model = os.environ.get("EXERCISE_MODEL") or (neighbour.get("TAX_AGENT_MODEL") or "").removeprefix("openai:")
    if not key or not model:
        raise RuntimeError("Set OPENAI_API_KEY and EXERCISE_MODEL to run against a real model.")
    return key, model


def _as_response_items(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat-format history as Responses API input items."""
    items: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
            continue
        if m.get("content"):
            items.append({"role": m["role"], "content": m["content"]})
        for c in m.get("tool_calls", []):
            f = c["function"]
            items.append({"type": "function_call", "call_id": c["id"], "name": f["name"], "arguments": f["arguments"]})
    return items


class OpenAIModel:
    """The Responses API with function tools. `usage` collects token counts of every request.

    The exercises keep history in chat format and nothing is stored on the provider's side,
    so each request carries the whole (possibly pruned) history.
    """

    def __init__(self, model: str | None = None, effort: str = "low") -> None:
        from openai import OpenAI

        key, default = _credentials()
        self.model = model or default
        self.effort = effort
        self.client = OpenAI(api_key=key)
        self.usage: list[dict[str, int]] = []

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[Tool] = ()) -> Reply:
        response = self.client.responses.create(
            model=self.model,
            input=_as_response_items(messages),
            tools=[{"type": "function", **t.spec()["function"]} for t in tools],
            reasoning={"effort": self.effort},
            store=False,
        )
        used = response.usage
        usage = {
            "prompt": used.input_tokens,
            "cached": getattr(used.input_tokens_details, "cached_tokens", 0) or 0,
            "completion": used.output_tokens,
        }
        self.usage.append(usage)
        calls = [
            {"id": item.call_id, "name": item.name, "args": json.loads(item.arguments or "{}")}
            for item in response.output
            if item.type == "function_call"
        ]
        return Reply(text=response.output_text or "", calls=calls, usage=usage)


class OpenAIEmbeddings:
    """Texts to vectors through the embeddings API. `tokens` adds up what was sent.

    The model comes from EXERCISE_EMBEDDING_MODEL, else from EMBEDDING_MODEL in the tax agent's .env.
    """

    def __init__(self, model: str | None = None) -> None:
        from dotenv import dotenv_values
        from openai import OpenAI

        neighbour = dotenv_values(Path(__file__).resolve().parent.parent / "tax-agent" / ".env")
        self.model = model or os.environ.get("EXERCISE_EMBEDDING_MODEL") or neighbour.get("EMBEDDING_MODEL") or ""
        if not self.model:
            raise RuntimeError("Set EXERCISE_EMBEDDING_MODEL to embed with a real model.")
        self.client = OpenAI(api_key=_credentials()[0])
        self.tokens = 0

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=list(texts))
        self.tokens += response.usage.total_tokens
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


def assistant_message(reply: Reply) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.text}
    if reply.calls:
        message["tool_calls"] = [
            {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["args"])}}
            for c in reply.calls
        ]
    return message


def run_tool(tools: Sequence[Tool], name: str, args: dict[str, Any]) -> str:
    """Run one tool call and return its result as text. Errors come back as text too."""
    found = next((t for t in tools if t.name == name), None)
    if found is None:
        return f"error: unknown tool {name!r}"
    try:
        result = found.fn(**args)
    except Exception as exc:  # the model should see the failure, not the process
        return f"error: {type(exc).__name__}: {exc}"
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)


def run(model: Any, messages: list[dict[str, Any]], tools: Sequence[Tool] = (), max_steps: int = 12) -> str:
    """Run the loop until the model answers without calling a tool. Appends to `messages`."""
    for _ in range(max_steps):
        reply = model.complete(messages, tools)
        messages.append(assistant_message(reply))
        if not reply.calls:
            return reply.text
        for c in reply.calls:
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(tools, c["name"], c["args"])})
    raise RuntimeError(f"No final answer after {max_steps} steps")


class FileScripted:
    """A scripted model that survives process exits: replies are popped from a JSON file.

    The file holds a list; each item is a string (final text) or {"calls": [{"name", "args"}]}.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def complete(self, messages: Sequence[dict[str, Any]], tools: Sequence[Tool] = ()) -> Reply:
        turns = json.loads(self.path.read_text(encoding="utf-8"))
        if not turns:
            raise AssertionError("FileScripted ran out of turns")
        turn = turns.pop(0)
        self.path.write_text(json.dumps(turns), encoding="utf-8")
        if isinstance(turn, str):
            return Reply(text=turn)
        return Reply(calls=[call(c["name"], c.get("id", ""), **c.get("args", {})) for c in turn["calls"]])


def model_from_env() -> Any:
    """EXERCISE_SCRIPT=<file> selects a scripted model (tests); otherwise the real one."""
    script = os.environ.get("EXERCISE_SCRIPT")
    return FileScripted(script) if script else OpenAIModel()
