"""Prune in batches: compare cached tokens for per-step pruning and batch trimming.

The full history is append-only and never touched. Each strategy only decides what view of
it goes into the next request:

- prune_every_step  is what the Vercel harness course teaches (lesson "Pruning Old
  Results"): before every step, tool outputs older than the last 3 messages are dropped.
  Requests stay small, but the output that was just outside the window changes on every
  step, so the provider's prompt cache can only reuse what comes before it.
- BatchPruner  leaves the view alone until it passes a high-water mark, then cuts it
  down to a low-water mark in one go. Between cuts each request is the previous one plus
  new messages, which is exactly what a prefix cache can reuse.

    uv run python -m e03_prune_in_batches.pruning      # simulation, then a real-model run
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from harness import count_tokens

PRUNED = "[tool output pruned]"
Message = dict[str, Any]
View = Callable[[list[Message]], list[Message]]


def size(messages: list[Message]) -> int:
    return sum(count_tokens(json.dumps(m, ensure_ascii=False)) for m in messages)


def _without_output(message: Message) -> Message:
    return {**message, "content": PRUNED} if message["role"] == "tool" else message


def prune_every_step(history: list[Message], keep_last: int = 3) -> list[Message]:
    cut = len(history) - keep_last
    return [_without_output(m) if i < cut else m for i, m in enumerate(history)]


class BatchPruner:
    """Tool outputs before `cut` are pruned; `cut` only moves when the view passes `high`."""

    def __init__(self, high: int, low: int) -> None:
        self.high, self.low, self.cut, self.trims = high, low, 0, 0

    def _view(self, history: list[Message]) -> list[Message]:
        return [_without_output(m) if i < self.cut else m for i, m in enumerate(history)]

    def __call__(self, history: list[Message]) -> list[Message]:
        if size(self._view(history)) > self.high:
            self.trims += 1
            while self.cut < len(history) and size(self._view(history)) > self.low:
                self.cut += 1
        return self._view(history)


def shared_prefix(previous: list[Message], current: list[Message]) -> list[Message]:
    prefix = []
    for a, b in zip(previous, current):
        if a != b:
            break
        prefix.append(a)
    return prefix


def cacheable(tokens: int) -> int:
    """OpenAI's prompt cache: nothing under 1024 tokens, then in steps of 128."""
    return 0 if tokens < 1024 else tokens - tokens % 128


def tool_step(n: int, words: int = 260) -> list[Message]:
    """One step of work: a tool call and a long output, different for every step."""
    output = " ".join(f"row{n}-{i}:{(n * 7919 + i * 104729) % 9973}" for i in range(words // 2))
    call = {"id": f"call_{n}", "type": "function", "function": {"name": "read_rows", "arguments": json.dumps({"page": n})}}
    return [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": f"call_{n}", "content": output},
    ]


def simulate(view: View, steps: int = 30, tag: str = "") -> dict[str, Any]:
    """Grow a history step by step and total up what each request would cost."""
    history: list[Message] = [
        {"role": "system", "content": f"You read table pages one at a time. {tag}"},
        {"role": "user", "content": "Read every page, then report the largest value."},
    ]
    previous: list[Message] = []
    total = cached = largest = 0
    requests = []
    for n in range(1, steps + 1):
        history.extend(tool_step(n))
        request = view(history)
        requests.append(request)
        tokens = size(request)
        total += tokens
        cached += cacheable(size(shared_prefix(previous, request)))
        largest = max(largest, tokens)
        previous = request
    return {
        "input": total,
        "cached": cached,
        "full_price": total - cached,
        "cached_share": round(cached / total, 3),
        "largest_request": largest,
        "history": history,
        "requests": requests,
    }


def report(name: str, r: dict[str, Any]) -> str:
    half, tenth = r["full_price"] + 0.5 * r["cached"], r["full_price"] + 0.1 * r["cached"]
    return (
        f"{name:<16} input={r['input']:>7} cached={r['cached']:>7} ({r['cached_share']:.0%}) "
        f"full-price={r['full_price']:>6} largest={r['largest_request']:>5} "
        f"| cost if cached tokens cost 50%: {half:>8.0f}, 10%: {tenth:>8.0f}"
    )


def real_run(steps: int = 12) -> None:
    """Send the same growing history through both strategies and read the API's cached counts."""
    import time

    from harness import OpenAIModel

    stamp = int(time.time())  # a fresh prefix, so an earlier run's cache cannot help either side
    for name, view in [("every step", prune_every_step), ("batches", BatchPruner(high=4000, low=1600))]:
        model = OpenAIModel()
        history: list[Message] = [
            {"role": "system", "content": f"Run {stamp} {name}. After each tool output reply with the single word: ok"},
            {"role": "user", "content": "Read every page."},
        ]
        for n in range(1, steps + 1):
            history.extend(tool_step(n))
            model.complete(view(history))
        prompt, cached = sum(u["prompt"] for u in model.usage), sum(u["cached"] for u in model.usage)
        print(f"real {name:<11} input={prompt:>6} cached={cached:>6} ({cached / prompt:.0%})  per request cached: {[u['cached'] for u in model.usage]}")


def main() -> None:
    print("simulation, 30 steps:")
    print(report("every step", simulate(prune_every_step)))
    print(report("batches 6k/3k", simulate(BatchPruner(high=6000, low=3000))))
    print(report("no pruning", simulate(lambda h: list(h))))
    real_run()


if __name__ == "__main__":
    main()
