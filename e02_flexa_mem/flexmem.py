"""FlexA-Mem: an append-only log, shown to the model as a timeline plus the best raw entries.

Nothing is ever summarised or rewritten. On each call the model gets
  1. a short timeline: one clipped line per entry, newest kept when space runs out, and
  2. the raw text of the entries most relevant to the question,
packed so the whole view stays inside a fixed token budget.

Given an embedder, neighbouring entries on one topic are grouped into segments, cut where
the similarity between neighbours drops (after E2Mem, arXiv 2612.05645, without its
training). The timeline then has one line per segment, and a segment is shown as a unit:
the entry that matches the question brings its neighbours along. The grouping is worked out
from the log each time; the log itself is still never rewritten.

    uv run python -m e02_flexa_mem.flexmem             # real-model run
    uv run python -m e02_flexa_mem.flexmem segments    # entries against segments
"""

from __future__ import annotations

import json
import math
import re
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from harness import count_tokens

WORD = re.compile(r"[a-z0-9]+")


STOP = set("a an and at be by for in is it of on or that the this to was were with".split())
Vector = Sequence[float]


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def cosine(a: Vector, b: Vector) -> float:
    norms = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / norms if norms else 0.0


def hashed_words(texts: Sequence[str], dims: int = 256) -> list[list[float]]:
    """A local embedder with no network: word counts, common words dropped, hashed into `dims` slots."""
    vectors = []
    for text in texts:
        vector = [0.0] * dims
        for word in words(text):
            if word not in STOP:
                vector[zlib.crc32(word.encode()) % dims] += 1.0
        vectors.append(vector)
    return vectors


def starts(vectors: Sequence[Vector], margin: float = 0.25) -> list[int]:
    """Where segments start: wherever two neighbours are not clearly more alike than unrelated entries.

    "Unrelated" is measured on the log itself, as the similarity that a tenth of all pairs
    fall below. Neighbours stay together when their similarity is at least that level plus
    `margin` of the way up to 1.
    """
    if len(vectors) < 2:
        return list(range(len(vectors)))
    pairs = sorted(cosine(a, b) for i, a in enumerate(vectors) for b in vectors[i + 1 :])
    unrelated = pairs[int(0.1 * (len(pairs) - 1))]
    threshold = unrelated + margin * (1 - unrelated)
    return [0] + [i for i in range(1, len(vectors)) if cosine(vectors[i - 1], vectors[i]) < threshold - 1e-9]


class FlexMem:
    def __init__(
        self,
        path: Path,
        budget: int = 400,
        timeline_share: float = 0.4,
        embed: Callable[[Sequence[str]], Sequence[Vector]] | None = None,
        margin: float = 0.25,
    ) -> None:
        self.path, self.budget, self.timeline_share = path, budget, timeline_share
        self.embed, self.margin = embed, margin  # with an embedder, neighbours are grouped into segments
        self._vectors: dict[int, Vector] = {}  # by entry number; entries never change, so neither do these

    def append(self, kind: str, text: str) -> int:
        seq = len(self.entries()) + 1
        with self.path.open("a", encoding="utf-8") as f:  # append-only: earlier bytes never change
            f.write(json.dumps({"seq": seq, "kind": kind, "text": text}, ensure_ascii=False) + "\n")
        return seq

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def segments(self) -> list[list[dict[str, Any]]]:
        """Runs of neighbouring entries on one topic. Without an embedder, every entry is its own."""
        entries = self.entries()
        if self.embed is None:
            return [[e] for e in entries]
        new = [e for e in entries if e["seq"] not in self._vectors]
        if new:
            self._vectors.update(zip((e["seq"] for e in new), self.embed([e["text"] for e in new])))
        cuts = starts([self._vectors[e["seq"]] for e in entries], self.margin)
        return [entries[a:b] for a, b in zip(cuts, [*cuts[1:], len(entries)])]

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

    @staticmethod
    def _line(segment: list[dict[str, Any]]) -> str:
        first = segment[0]
        text = f"{first['text'][:48]}{'…' if len(first['text']) > 48 else ''}"
        if len(segment) == 1:
            return f"#{first['seq']} {first['kind']}: {text}"
        kinds = {e["kind"] for e in segment}
        kind = kinds.pop() if len(kinds) == 1 else "mixed"
        return f"#{first['seq']}–#{segment[-1]['seq']} {kind} ×{len(segment)}: {text}"

    def _timeline(self, segments: list[list[dict[str, Any]]], limit: int) -> str:
        total = sum(len(s) for s in segments)
        kept: list[str] = []
        listed = 0  # entries covered by the lines kept
        for segment in reversed(segments):  # newest first, so the oldest lines are the ones dropped
            line = self._line(segment)
            dropped = total - listed - len(segment)
            note = f"(… {dropped} earlier entries not listed)" if dropped else ""
            if count_tokens("\n".join([note, line, *kept])) > limit:
                break
            kept.insert(0, line)
            listed += len(segment)
        head = [f"(… {total - listed} earlier entries not listed)"] if total > listed else []
        return "\n".join(["Timeline:", *head, *kept])

    def view(self, query: str) -> str:
        """What the model sees for this question. Never more than `budget` tokens."""
        segments = self.segments()
        timeline = self._timeline(segments, int(self.budget * self.timeline_share))
        scores = self._scores(query, [e for s in segments for e in s])
        view = timeline + "\n\nRelevant entries (verbatim):"
        chosen = []

        def best(segment: list[dict[str, Any]]) -> dict[str, Any]:
            return max(segment, key=lambda e: (scores[e["seq"]], e["seq"]))

        def blocks(entries: list[dict[str, Any]]) -> str:
            return "".join(f"\n--- #{e['seq']} {e['kind']} ---\n{e['text']}" for e in sorted(entries, key=lambda e: e["seq"]))

        for segment in sorted(segments, key=lambda s: (-scores[best(s)["seq"]], -best(s)["seq"])):
            match = best(segment)
            if scores[match["seq"]] == 0:
                break
            shown: list[dict[str, Any]] = []
            # The matching entry first, then its neighbours outwards; skip what does not fit.
            for entry in sorted(segment, key=lambda e: (abs(e["seq"] - match["seq"]), e["seq"])):
                if count_tokens(view + blocks([*shown, entry])) <= self.budget:
                    shown.append(entry)
                    chosen.append(entry["seq"])
            view += blocks(shown)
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


TOPICS = [
    # (question, words the answer must contain, the topic's entries). In each topic the first entry
    # shares words with the question; the entries holding the answer share none.
    ("Why has the nightly export job failed?", ["policy"], [
        ("note", "Started looking into why the nightly export job has failed three nights running."),
        ("tool", "s3 put-object returned AccessDenied: role svc-exporter lacks s3:PutObject on acme-exports-eu."),
        ("decision", "Root cause: Tuesday's bucket policy edit. Restore previous policy, add a canary upload."),
    ]),
    ("What did we do after Lindqvist AB complained about 429 responses?", ["900"], [
        ("note", "Lindqvist AB complained about 429 responses during Monday's import."),
        ("tool", "limits lookup: tenant 8841 allows 300 requests per minute, burst 50."),
        ("decision", "Raise tenant 8841 to 900 per minute for two weeks, then review."),
    ]),
    ("What speed-up came out of the kickoff on moving search away from trigram indexes?", ["61"], [
        ("note", "Kickoff: moving search away from trigram indexes."),
        ("fact", "Benchmark: p95 drops to 61 ms with a dedicated service, 410 ms today."),
        ("decision", "Cut over in Q3 behind flag find_v2."),
    ]),
    ("What should I know from the on-call handover for this week about escalation?", ["45"], [
        ("note", "On-call handover for this week."),
        ("fact", "Pager rotation switches every Tuesday at 10:00 Berlin time."),
        ("fact", "Unanswered pages escalate after 45 minutes to platform lead."),
    ]),
]


def seed_topics(memory: FlexMem) -> list[tuple[str, list[str], int, int]]:
    """Four topics of three entries each, then thirty lint runs. Returns (question, answer words, first, last)."""
    questions = []
    for question, expected, entries in TOPICS:
        numbers = [memory.append(kind, text) for kind, text in entries]
        questions.append((question, expected, numbers[0], numbers[-1]))
    for i in range(30):
        memory.append("tool", f"lint run {i + 1}: no issues in module chores_{i + 1:02d}, formatting unchanged.")
    return questions


def compare_segments() -> None:
    """The topic log, viewed entry by entry and as segments from two embedders."""
    import tempfile

    from harness import OpenAIEmbeddings, OpenAIModel

    real = OpenAIEmbeddings()
    setups = [
        ("entry by entry", None, 0.25),
        ("segments, word counts", hashed_words, 0.25),
        ("segments, embeddings", real, 0.25),
        ("segments, embeddings, margin 0.1 (picked after seeing the similarities)", real, 0.1),
    ]
    for name, embed, margin in setups:
        memory = FlexMem(Path(tempfile.mkdtemp()) / "log.jsonl", budget=400, embed=embed, margin=margin)
        questions = seed_topics(memory)
        segments = memory.segments()
        whole = sum(any(s[0]["seq"] == first and s[-1]["seq"] == last for s in segments) for _, _, first, last in questions)
        print(f"\n===== {name}: {len(segments)} segments, {whole} of 4 topics kept whole =====")
        print("segment sizes:", [len(s) for s in segments])
        model, right = OpenAIModel(), 0
        for question, expected, _, _ in questions:
            view = memory.view(question)
            text = ask(model, memory, question)
            ok = all(word in text for word in expected)
            right += ok
            unlisted = re.search(r"\(… (\d+) earlier entries not listed\)", view)
            print(f"  {'right' if ok else 'WRONG':5} view={count_tokens(view):3} tokens, shown={memory.last_chosen}, "
                  f"off the timeline={unlisted.group(1) if unlisted else 0}  {text.strip()[:90]!r}")
        print(f"  {right}/4 right, prompt tokens: {sum(u['prompt'] for u in model.usage)}")
    print(f"\nembedding tokens: {real.tokens} ({real.model})")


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
    import sys

    compare_segments() if sys.argv[1:] == ["segments"] else main()
