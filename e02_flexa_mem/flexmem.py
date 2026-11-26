"""FlexA-Mem: an append-only log, shown to the model as a timeline plus the best raw entries.

Nothing is ever summarised or rewritten. On each call the model gets
  1. a short timeline: one clipped line per entry, newest kept when space runs out, and
  2. the raw text of the entries most relevant to the question,
packed so the whole view stays inside a fixed token budget.

    uv run python -m e02_flexa_mem.flexmem      # real-model run
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from harness import count_tokens

WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class FlexMem:
    def __init__(self, path: Path, budget: int = 400, timeline_share: float = 0.4) -> None:
        self.path, self.budget, self.timeline_share = path, budget, timeline_share

    def append(self, kind: str, text: str) -> int:
        seq = len(self.entries()) + 1
        with self.path.open("a", encoding="utf-8") as f:  # append-only: earlier bytes never change
            f.write(json.dumps({"seq": seq, "kind": kind, "text": text}, ensure_ascii=False) + "\n")
        return seq

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def _scores(self, query: str, entries: list[dict[str, Any]]) -> dict[int, float]:
        """Word overlap, weighted so that words found in few entries count for more."""
        docs = {e["seq"]: set(words(e["text"])) for e in entries}
        asked = set(words(query))
        scores = {}
        for seq, doc in docs.items():
            score = 0.0
            for word in asked & doc:
                containing = sum(word in other for other in docs.values())
                score += math.log(1 + len(docs) / containing)
            scores[seq] = score
        return scores

    def _timeline(self, entries: list[dict[str, Any]], limit: int) -> str:
        lines = [f"#{e['seq']} {e['kind']}: {e['text'][:48]}{'…' if len(e['text']) > 48 else ''}" for e in entries]
        kept: list[str] = []
        for line in reversed(lines):  # newest first, so the oldest lines are the ones dropped
            dropped = len(lines) - len(kept) - 1
            note = f"(… {dropped} earlier entries not listed)" if dropped else ""
            if count_tokens("\n".join([note, line, *kept])) > limit:
                break
            kept.insert(0, line)
        dropped = len(lines) - len(kept)
        head = [f"(… {dropped} earlier entries not listed)"] if dropped else []
        return "\n".join(["Timeline:", *head, *kept])

    def view(self, query: str) -> str:
        """What the model sees for this question. Never more than `budget` tokens."""
        entries = self.entries()
        timeline = self._timeline(entries, int(self.budget * self.timeline_share))
        scores = self._scores(query, entries)
        view = timeline + "\n\nRelevant entries (verbatim):"
        chosen = []
        for entry in sorted(entries, key=lambda e: (-scores[e["seq"]], -e["seq"])):
            if scores[entry["seq"]] == 0:
                break
            block = f"\n--- #{entry['seq']} {entry['kind']} ---\n{entry['text']}"
            if count_tokens(view + block) <= self.budget:  # skip what does not fit, keep trying smaller ones
                view += block
                chosen.append(entry["seq"])
        self.last_chosen = chosen
        return view if chosen else view + "\n(none matched the question)"


SYSTEM = (
    "Answer from the memory view below. It has a timeline of everything recorded and the raw "
    "entries most relevant to the question. If the answer is not there, say so.\n\n"
)


def ask(model: Any, memory: FlexMem, question: str) -> str:
    messages = [{"role": "system", "content": SYSTEM + memory.view(question)}, {"role": "user", "content": question}]
    return model.complete(messages).text


NOTES = [
    ("decision", "We will ship the importer behind a feature flag called importer_v2 and enable it for staff first."),
    ("tool", "pytest: 212 passed, 3 skipped in 41.8s on branch importer-rewrite."),
    ("decision", "Database migrations run on deploy, not at boot, after the outage on the staging cluster."),
    ("fact", "The nightly export job writes to the bucket acme-exports-eu and keeps files for 35 days."),
    ("tool", "curl /health returned 200 with build 4f9c2e1 and region fra1."),
    ("fact", "Customer Lindqvist AB has a custom rate limit of 900 requests per minute."),
    ("decision", "Retries use exponential backoff starting at 250 ms with at most 6 attempts."),
    ("tool", "grep TODO found 14 matches, most of them in billing/invoice_renderer.py."),
    ("fact", "The on-call rotation changes every Tuesday at 10:00 Berlin time."),
    ("decision", "Search will move from trigram indexes to a dedicated service in the third quarter."),
]


def seed(memory: FlexMem, copies: int = 4) -> None:
    """Forty entries: the ten notes, then thirty filler entries about unrelated chores."""
    for kind, text in NOTES:
        memory.append(kind, text)
    for i in range((copies - 1) * len(NOTES)):
        memory.append("tool", f"lint run {i + 1}: no issues in module chores_{i + 1:02d}, formatting unchanged.")


def main() -> None:
    import tempfile

    from harness import OpenAIModel

    model = OpenAIModel()
    memory = FlexMem(Path(tempfile.mkdtemp()) / "log.jsonl", budget=400)
    seed(memory)
    for question in ["How long does the nightly export keep its files, and in which bucket?", "Who won the 1998 World Cup?"]:
        view = memory.view(question)
        print(f"Q: {question}\n   view tokens: {count_tokens(view)} of {memory.budget}, raw entries shown: {memory.last_chosen}")
        print("   A:", ask(model, memory, question).replace("\n", " "))
    print("usage:", model.usage)


if __name__ == "__main__":
    main()
