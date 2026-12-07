"""Drill-down memory: three levels per event, opened only as deep as the question needs.

After DrillMem (arXiv 2612.06747), moved from robot video to an agent's tool log:
  level 1  a one-line summary of the event (what was tried, how it ended),
  level 2  a small record of its key fields,
  level 3  the raw tool output.

A "driller" model sees only the summaries that share words with the question. It may search
for more summaries and open a limited number of records and raw outputs. What it opened is
packed into one capped evidence packet, and a "planner" model answers from that packet in a
single call. The planner never sees the drilling.

    uv run python -m e17_drill_down.drillmem      # real-model run
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from harness import Tool, assistant_message, count_tokens, run_tool, tool

WORD = re.compile(r"[a-z0-9]+")
STOP = set(
    "a an and at be by did do does for how in is it of on or that the this to was were what when "
    "which who why with".split()
)


def keywords(text: str) -> set[str]:
    return set(WORD.findall(text.lower())) - STOP


class DrillMem:
    """An append-only file of events. Each line holds all three levels of one event."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, summary: str, record: dict[str, Any], raw: str) -> int:
        event = len(self.events()) + 1
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": event, "summary": summary, "record": record, "raw": raw}) + "\n")
        return event

    def events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def _event(self, event: int) -> dict[str, Any]:
        found = next((e for e in self.events() if e["id"] == event), None)
        if found is None:
            raise LookupError(f"there is no event #{event}")
        return found

    def summary(self, event: int) -> str:
        return f"#{event} {self._event(event)['summary']}"

    def record(self, event: int) -> dict[str, Any]:
        return self._event(event)["record"]

    def raw(self, event: int) -> str:
        return self._event(event)["raw"]

    def candidates(self, query: str, n: int, skip: set[int] | None = None) -> list[int]:
        """The events whose summaries share most words with the query; newest first on a tie."""
        asked = keywords(query)
        scored = []
        for e in self.events():
            words = keywords(e["summary"])
            shared = len(asked & words)
            if shared and e["id"] not in (skip or set()):
                scored.append((shared / len(asked | words), e["id"]))
        return [event for _, event in sorted(scored, reverse=True)[:n]]


@dataclass
class Evidence:
    """What the driller looked at: summaries listed, and records or raw outputs opened."""

    memory: DrillMem
    listed: list[int] = field(default_factory=list)
    opened: list[tuple[int, str]] = field(default_factory=list)
    driller_calls: int = 0

    def _block(self, event: int, level: str) -> list[str]:
        if level == "record":
            return [json.dumps(self.memory.record(event))]
        return self.memory.raw(event).splitlines()

    def packet(self, cap: int = 1200) -> str:
        """Everything gathered, in at most `cap` tokens. What does not fit is cut and marked."""
        blocks = [("Summaries of the events looked at:", [self.memory.summary(e) for e in sorted(self.listed)])]
        blocks += [(f"--- #{event} {level} ---", self._block(event, level)) for event, level in self.opened]
        out: list[str] = []

        def fits(*lines: str) -> bool:
            return count_tokens("\n".join([*out, *lines])) <= cap

        for i, (head, lines) in enumerate(blocks):
            if fits(head, *lines):
                out += [head, *lines]
                continue
            kept = 0
            while kept < len(lines) and fits(head, *lines[: kept + 1], f"(… {len(lines) - kept - 1} more lines not shown)"):
                kept += 1
            cut = [head, *lines[:kept], f"(… {len(lines) - kept} more lines not shown)"]
            left_out = "(… more evidence left out: no room)"
            added = fits(*cut)
            if added:
                out += cut
            if (i + 1 < len(blocks) or not added) and fits(left_out):
                out.append(left_out)
            break
        return "\n".join(out)


def drilling_tools(memory: DrillMem, evidence: Evidence, max_opens: int) -> list[Tool]:
    def open_level(event: int, level: str) -> str:
        if (event, level) not in evidence.opened:
            if not any(e["id"] == event for e in memory.events()):
                return f"error: there is no event #{event}"
            if len(evidence.opened) >= max_opens:
                return f"refused: the budget of {max_opens} opens is used up. Call done."
            evidence.opened.append((event, level))
            if event not in evidence.listed:
                evidence.listed.append(event)
        return "\n".join(evidence._block(event, level))

    @tool("List more event summaries that share words with these search words. Free: uses no opens.", words="string")
    def search(words: str) -> str:
        found = memory.candidates(words, 5, skip=set(evidence.listed))
        evidence.listed += found
        return "\n".join(memory.summary(e) for e in found) or "no further events match"

    @tool("Open the record (key fields) of one event. Uses one open.", event="integer")
    def open_record(event: int) -> str:
        return open_level(event, "record")

    @tool("Open the raw tool output of one event. Long; uses one open.", event="integer")
    def open_raw(event: int) -> str:
        return open_level(event, "raw")

    @tool("Stop: the evidence gathered is enough, or nothing more can be found.")
    def done() -> str:
        return "ok"

    return [search, open_record, open_raw, done]


DRILLER = (
    "You gather evidence from an event log for another model, which will answer the question "
    "from what you gathered. Do not answer the question yourself.\n"
    "You see one-line summaries of the events that look relevant. Open an event's record when "
    "its summary is not enough, and its raw output only when the record is not enough. You may "
    "open at most {max_opens} items in total. Search if the events you need are not listed. "
    "Call done as soon as the evidence is enough."
)


def drill(
    model: Any, memory: DrillMem, question: str, *, max_opens: int = 4, max_steps: int = 5, shown: int = 6
) -> Evidence:
    """Let the driller decide how deep to look. Returns what it listed and opened."""
    evidence = Evidence(memory, listed=memory.candidates(question, shown))
    tools = drilling_tools(memory, evidence, max_opens)
    listing = "\n".join(memory.summary(e) for e in sorted(evidence.listed)) or "(no summary shares a word with the question)"
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": DRILLER.format(max_opens=max_opens)},
        {"role": "user", "content": f"Question: {question}\n\nEvent summaries:\n{listing}"},
    ]
    for _ in range(max_steps):
        reply = model.complete(messages, tools)
        evidence.driller_calls += 1
        messages.append(assistant_message(reply))
        for c in reply.calls:
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(tools, c["name"], c["args"])})
        if not reply.calls or any(c["name"] == "done" for c in reply.calls):
            break
    return evidence


PLANNER = (
    "Answer the question from the evidence below, which was gathered from an event log. Be "
    "brief. If the evidence does not contain the answer, say so.\n\n"
)


@dataclass
class Result:
    text: str
    packet: str
    evidence: Evidence


def answer(planner: Any, driller: Any, memory: DrillMem, question: str, cap: int = 1200, **limits: int) -> Result:
    """Drill with one model, then answer with a single call to the other."""
    evidence = drill(driller, memory, question, **limits)
    packet = evidence.packet(cap)
    reply = planner.complete([{"role": "system", "content": PLANNER + packet}, {"role": "user", "content": question}])
    return Result(reply.text, packet, evidence)


def ask_full(model: Any, memory: DrillMem, question: str) -> str:
    """Baseline: every event's summary and raw output in one call."""
    log = "\n\n".join(f"--- #{e['id']} {e['summary']} ---\n{e['raw']}" for e in memory.events())
    return model.complete([{"role": "system", "content": PLANNER + log}, {"role": "user", "content": question}]).text


def ask_summaries(model: Any, memory: DrillMem, question: str) -> str:
    """Baseline: every summary and nothing deeper, in one call."""
    log = "\n".join(f"#{e['id']} {e['summary']}" for e in memory.events())
    return model.complete([{"role": "system", "content": PLANNER + log}, {"role": "user", "content": question}]).text


# --- a seeded log: 30 events of a release agent ---------------------------------------------


def _n(seed_text: str, low: int, high: int) -> int:
    """A fixed pseudo-random number, so the log is the same on every run."""
    return low + int(hashlib.sha256(seed_text.encode()).hexdigest(), 16) % (high - low + 1)


TEST_NAMES = (
    "login_redirect empty_cart tax_rounding refund_partial session_expiry bulk_import "
    "currency_format retry_backoff webhook_signature pagination address_lookup rate_limit"
).split()


def _built(service: str, version: str) -> tuple[str, dict[str, Any], str]:
    seconds = _n(f"build{service}{version}", 40, 140)
    raw = "\n".join(
        [f"$ make build SERVICE={service} VERSION={version}"]
        + [f"[{i}/9] {step} ({_n(step + service, 1, 30)}s)" for i, step in enumerate(
            "resolve-deps compile typecheck bundle-assets unit-smoke package sign push-image write-manifest".split(), 1)]
        + [f"image registry.local/{service}:{version} sha256:{hashlib.sha256((service + version).encode()).hexdigest()[:24]}",
           f"build finished in {seconds}s"]
    )
    return f"built {service}: succeeded", {"service": service, "version": version, "duration_s": seconds}, raw


def _tested(service: str, env: str, failure: str = "") -> tuple[str, dict[str, Any], str]:
    passed = _n(f"tests{service}", 150, 230)
    lines = [f"$ pytest tests/ --env {env} -q  # {service}"]
    lines += [f"tests/test_{service}.py::test_{name} PASSED" for name in TEST_NAMES]
    if failure:
        lines += [f"FAILED {failure}", "  (re-run with -x to stop at the first failure)"]
    lines += [f"tests/test_{service}_api.py::test_{name} PASSED" for name in TEST_NAMES[:6]]
    seconds = _n(f"testtime{service}", 30, 90)
    lines.append(f"{passed} passed, {1 if failure else 0} failed in {seconds}s")
    record = {"service": service, "env": env, "passed": passed, "failed": 1 if failure else 0, "duration_s": seconds}
    return f"ran {service} tests on {env}: {'failed' if failure else 'passed'}", record, "\n".join(lines)


def _deployed(service: str, env: str, version: str, error: str = "", detail: str = "") -> tuple[str, dict[str, Any], str]:
    seconds = _n(f"deploy{service}{env}{version}", 60, 180)
    lines = [f"$ deploy {service} --env {env} --version {version}", f"pulling image registry.local/{service}:{version}"]
    lines += [f"rollout: replica {i}/6 started, waiting for readiness" for i in range(1, 7)]
    if error:
        lines += [detail, f"rollout aborted after {seconds}s: {error}", "exit code 1"]
    else:
        lines += [f"rollout: replica {i}/6 ready" for i in range(1, 7)]
        lines += [f"traffic shifted to {version} in {seconds}s", "exit code 0"]
    record: dict[str, Any] = {"service": service, "env": env, "version": version, "duration_s": seconds, "exit_code": 1 if error else 0}
    if error:
        record["error"] = error
    return f"deployed {service} to {env}: {'failed' if error else 'succeeded'}", record, "\n".join(lines)


def _health(service: str, env: str) -> tuple[str, dict[str, Any], str]:
    paths = "/health /ready /metrics /version /api/ping /api/status".split()
    worst = max(_n(f"health{service}{env}{p}", 8, 95) for p in paths)
    raw = "\n".join([f"$ healthcheck {service} --env {env}"] + [
        f"GET {p} 200 in {_n(f'health{service}{env}{p}', 8, 95)} ms" for p in paths] + [f"slowest endpoint {worst} ms; all healthy"])
    return f"checked health of {service} in {env}: healthy", {"service": service, "env": env, "slowest_ms": worst}, raw


def _linted(service: str) -> tuple[str, dict[str, Any], str]:
    files = _n(f"lint{service}", 40, 160)
    raw = "\n".join([f"$ lint services/{service}"] + [
        f"services/{service}/{name}.py ok" for name in "api models jobs views utils settings".split()] + [f"{files} files checked, 0 issues"])
    return f"linted {service}: clean", {"service": service, "files": files, "issues": 0}, raw


def seed(memory: DrillMem, filler: int = 0) -> None:
    """Thirty events. Some answers are in a summary, some only in a record, some only in raw output.

    `filler` adds that many routine health checks and lint runs afterwards, to lengthen the log.
    """
    events = [
        _built("billing", "3.8.1"),
        _tested("billing", "staging"),
        _deployed("billing", "staging", "3.8.1"),
        _tested("checkout", "staging", failure=(
            "tests/test_cart.py::test_coupon_stacking - AssertionError: expected total 41.50, got 44.00")),
        _linted("export"),
        _built("checkout", "5.1.0"),
        _tested("checkout", "staging"),
        _built("billing", "3.8.2"),
        _deployed("billing", "staging", "3.8.2"),
        _health("billing", "staging"),
        _deployed("billing", "production", "3.8.2"),
        _built("search", "2.4.0"),
        _deployed("search", "staging", "2.4.0"),
        _deployed("search", "production", "2.4.0", error="readiness probe timeout", detail=(
            "pod search-7c9f: GET /ready returned 503 for 30s; index warmup incomplete (shard 3 of 5)")),
        (
            "rolled back search in production: succeeded",
            {"service": "search", "env": "production", "restored_version": "2.3.7", "replaces_event": 14, "duration_s": 44},
            "\n".join(["$ rollback search --env production", "previous release found: 2.3.7"]
                      + [f"rollout: replica {i}/6 ready" for i in range(1, 7)]
                      + ["traffic shifted to 2.3.7 in 44s", "exit code 0"]),
        ),
        _health("search", "production"),
        _linted("auth"),
        _built("auth", "1.9.0"),
        _tested("auth", "staging"),
        (
            "migrated auth database on staging: succeeded",
            {"service": "auth", "env": "staging", "migration": "0042_add_session_index", "duration_s": 12},
            "\n".join(["$ migrate auth --env staging", "applying 0042_add_session_index",
                       "CREATE INDEX CONCURRENTLY sessions_user_id_idx ON sessions (user_id)",
                       "index built over 1,204,551 rows in 11.6s", "1 migration applied", "exit code 0"]),
        ),
        _deployed("auth", "staging", "1.9.0"),
        _health("auth", "staging"),
        _built("export", "0.14.2"),
        _tested("export", "staging"),
        _deployed("export", "staging", "0.14.2"),
        _linted("billing"),
        _health("billing", "production"),
        _deployed("checkout", "staging", "5.1.0"),
        _health("checkout", "staging"),
        _linted("search"),
    ]
    services, envs = "billing checkout search auth export".split(), ["staging", "production"]
    for i in range(filler):
        service = services[i % len(services)]
        events.append(_linted(service) if i % 3 == 2 else _health(service, envs[(i // len(services)) % 2]))
    for summary, record, raw in events:
        memory.append(summary, record, raw)


QUESTIONS = [
    ("summary", "Was search deployed to production successfully?", ["fail"]),
    ("record", "Which version of billing was deployed to production?", ["3.8.2"]),
    ("raw", "Which checkout test failed on staging, and which two totals did it compare?",
     ["test_coupon_stacking", "41.5", "44"]),
    ("two events", "Why was search rolled back in production, and which version was restored?",
     ["readiness", "2.3.7"]),
]


def compare(filler: int) -> None:
    import tempfile

    from harness import OpenAIModel

    memory = DrillMem(Path(tempfile.mkdtemp()) / "events.jsonl")
    seed(memory, filler=filler)
    print(f"\n===== {len(memory.events())} events, {sum(count_tokens(e['raw']) for e in memory.events())} raw tokens =====")

    def correct(text: str, expected: list[str]) -> bool:
        return all(word.lower() in text.lower() for word in expected)

    totals = {name: [0, 0, 0] for name in ("summaries only", "full context", "drill-down")}  # right, calls, prompt tokens

    def note(name: str, right: bool, calls: int, prompt: int, text: str, extra: str = "") -> None:
        totals[name] = [totals[name][0] + right, totals[name][1] + calls, totals[name][2] + prompt]
        print(f"  {name:15} {'right' if right else 'WRONG':5} calls={calls} prompt={prompt:5} {extra} {text.strip()[:100]!r}")

    for needs, question, expected in QUESTIONS:
        print(f"\nQ (answer is in: {needs}): {question}")
        for name, ask in [("summaries only", ask_summaries), ("full context", ask_full)]:
            model = OpenAIModel()
            text = ask(model, memory, question)
            note(name, correct(text, expected), 1, sum(u["prompt"] for u in model.usage), text)
        driller, planner = OpenAIModel(), OpenAIModel()
        result = answer(planner, driller, memory, question)
        d, p = sum(u["prompt"] for u in driller.usage), sum(u["prompt"] for u in planner.usage)
        note("drill-down", correct(result.text, expected), len(driller.usage) + 1, d + p, result.text, f"(driller {d}, planner {p})")
        print(f"  {'':15} opened={result.evidence.opened} listed={sorted(result.evidence.listed)}")
    print("\nTotals over the four questions:")
    for name, (right, calls, prompt) in totals.items():
        print(f"  {name:15} {right}/4 right  {calls:2} model calls  {prompt:6} prompt tokens")


def main() -> None:
    for filler in (0, 90):
        compare(filler)


if __name__ == "__main__":
    main()
