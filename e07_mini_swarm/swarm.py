"""A mini swarm: a coordinator, two workers and a verifier who share nothing but a log.

The log is append-only and hash-chained: every entry carries the hash of the one before, so
a rewritten or removed line is detectable. Each role may only append its own kinds of
entry. Agents take turns; on its turn an agent reads the log and appends to it.

    task     coordinator: something to do (a new attempt after a failed verdict is a new task entry)
    result   worker: its answer to a task
    verdict  verifier: pass or fail for a result, checked independently
    done     coordinator: the final answer, only once every task has passed

Faults can be injected to see what the swarm survives: an agent forgetting its own
conversation, an agent dying in the middle of an append, and the log losing its newest entries.

    uv run python -m e07_mini_swarm.swarm          # real-model run
Agents can also be given private notes: facts only they hold, which a fault can destroy.

    uv run python -m e07_mini_swarm.memory_loss    # the same job under four faults
    uv run python -m e07_mini_swarm.only_copy      # a job whose facts exist in one memory
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harness import Tool, run, tool

ALLOWED = {
    "coordinator": {"task", "done"},
    "worker-1": {"result"},
    "worker-2": {"result"},
    "verifier": {"verdict"},
}
ROLES = list(ALLOWED)
GENESIS = "0" * 64
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


class Log:
    def __init__(self, path: Path) -> None:
        self.path = path

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    @staticmethod
    def _hash(entry: dict[str, Any]) -> str:
        body = {k: v for k, v in entry.items() if k != "hash"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def append(self, author: str, kind: str, task: str, text: str) -> dict[str, Any]:
        if kind not in ALLOWED.get(author, set()):
            raise PermissionError(f"{author} may not append '{kind}' entries")
        earlier = self.entries()
        entry = {"seq": len(earlier) + 1, "from": author, "kind": kind, "task": task, "text": text}
        entry["prev"] = earlier[-1]["hash"] if earlier else GENESIS
        entry["hash"] = self._hash(entry)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def intact(self) -> bool:
        previous = GENESIS
        for n, entry in enumerate(self.entries(), start=1):
            if entry["seq"] != n or entry["prev"] != previous or entry["hash"] != self._hash(entry):
                return False
            previous = entry["hash"]
        return True

    def head(self) -> tuple[int, str]:
        """The newest entry's number and hash: enough to tell later whether the log still holds it."""
        entries = self.entries()
        return (entries[-1]["seq"], entries[-1]["hash"]) if entries else (0, GENESIS)

    def extends(self, head: tuple[int, str]) -> bool:
        """Whether the log still contains the entry a remembered head points at."""
        seq, digest = head
        entries = self.entries()
        return seq == 0 or (len(entries) >= seq and entries[seq - 1]["hash"] == digest)

    def lose_tail(self, count: int) -> None:
        """Fault injection: the newest `count` entries vanish, as after a crash before they reached disk."""
        kept = self.entries()[: max(len(self.entries()) - count, 0)]
        self.path.write_text("".join(json.dumps(e) + "\n" for e in kept), encoding="utf-8")


class Died(BaseException):
    """An agent's process ended mid-turn. Not an Exception, so the agent loop does not swallow it."""


@dataclass
class Fault:
    """Something that goes wrong just before `role` takes its turn in `round`."""

    round: int
    role: str
    forget: tuple[str, ...] = ()  # these agents lose their own conversation and keep only their brief
    lose_from: str = ""  # the log loses its tail, starting at the first entry of this kind
    crash: bool = False  # `role` dies on its first append this turn: nothing is written, and it forgets

    def strike(self, log: Log, forget: Any) -> str:
        """Apply the fault and describe what happened."""
        parts = []
        if self.lose_from:
            entries = log.entries()
            first = next((i for i, e in enumerate(entries) if e["kind"] == self.lose_from), len(entries))
            log.lose_tail(len(entries) - first)
            parts.append(f"the log lost its last {len(entries) - first} entries")
        for role in self.forget:
            forget(role)
            parts.append(f"{role} forgot everything")
        if self.crash:
            parts.append(f"{self.role} died while appending and forgot everything")
        return f"round {self.round}, at {self.role}'s turn: " + "; ".join(parts)


def calculate_exactly(expression: str) -> str:
    """Arithmetic on numbers only: + - * / ** and brackets."""

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise ValueError("only numbers and + - * / ** are allowed")

    result = value(ast.parse(expression, mode="eval").body)
    return str(int(result) if float(result).is_integer() else result)


def tools_for(role: str, log: Log, dies_on_append: bool = False) -> list[Tool]:
    @tool("Read the whole shared log.")
    def read_log() -> str:
        lines = [f"#{e['seq']} {e['from']} {e['kind']} [{e['task']}]: {e['text']}" for e in log.entries()]
        return "\n".join(lines) or "(the log is empty)"

    kinds = sorted(ALLOWED[role])

    @tool(
        f"Append one entry to the shared log. You may append: {', '.join(kinds)}.",
        kind={"type": "string", "enum": kinds},
        task={"type": "string", "description": "The task id this entry is about, e.g. T1. Use 'all' for done."},
        text="string",
    )
    def append(kind: str, task: str, text: str) -> str:
        if dies_on_append:
            raise Died(role)
        return f"appended as #{log.append(role, kind, task, text)['seq']}"

    @tool("Evaluate an arithmetic expression exactly.", expression="string")
    def calculate(expression: str) -> str:
        return calculate_exactly(expression)

    return [read_log, append] if role == "coordinator" else [read_log, append, calculate]


BRIEF = {
    "coordinator": (
        "You are the coordinator. Split the job into tasks T1, T2, … and append one 'task' entry per "
        "task, addressed in its text to worker-1 or worker-2. On later turns read the log: if the "
        "verifier failed a result, append a new 'task' entry for the same task id asking for a "
        "retry. Only when every task has a 'pass' verdict, append one 'done' entry (task 'all') "
        "with the final answers. Never compute answers yourself."
    ),
    "worker": (
        "You are {role}. Read the log. For each task addressed to you that has no result from you "
        "since its latest 'task' entry, work it out with calculate and append a 'result' entry "
        "with the task id and just the number. Do nothing for tasks addressed to the other worker."
    ),
    "verifier": (
        "You are the verifier. Read the log. For each 'result' that has no verdict after it, "
        "recompute the task independently with calculate and append a 'verdict' entry for that "
        "task id whose text starts with 'pass' or 'fail', then the number you got."
    ),
}
SHARED = " The log is the only thing you share with the others. If there is nothing for you to do, reply 'nothing to do'."


# Added to the briefs only when agents hold private notes, so runs without notes are unchanged.
FACT_RULES = {
    "coordinator": (
        " Some facts the job needs are held in the workers' private notes. Ask for each fact in "
        "its own task. If a worker's result starts with 'unknown', append a new 'task' entry with "
        "the same task id asking the other worker for that fact. If both workers have reported "
        "'unknown' for a fact, append a 'done' entry whose text starts with 'INSUFFICIENT EVIDENCE' "
        "and names the missing fact. Never fill in a missing fact yourself."
    ),
    "worker": (
        " You may hold private notes. If a task asks for a fact you do not know, append a "
        "'result' entry whose text starts with 'unknown'. Never guess a fact. A task that waits for "
        "other tasks is yours to do as soon as each of those has a result with a pass verdict in "
        "the log; 'pass (unchecked)' counts as a pass."
    ),
    "verifier": (
        " A result that reports a fact from private notes cannot be recomputed: give it the "
        "verdict 'pass (unchecked)' unless something you know contradicts it. Append no verdict "
        "for a result that starts with 'unknown'."
    ),
}

# Added on top of the fact rules when recall is on: before giving up on a fact, the coordinator
# asks whether anyone remembers seeing it in the log, and the verifier must have seen it too.
RECALL_RULES = {
    "coordinator": (
        " Before giving up on a fact, ask once whether anyone has seen it: when both workers have "
        "reported 'unknown', append a 'task' entry with the same task id addressed to anyone, "
        "asking every agent that remembers seeing the fact in the log to report it as a sighting. "
        "If a sighting gets a pass verdict, carry on with that value and say in the 'done' text "
        "that it was recovered from memory of a lost log entry. A failed sighting is not retried: "
        "if no sighting passes, append the 'INSUFFICIENT EVIDENCE' entry."
    ),
    "worker": (
        " A fact you only remember seeing in the log is a sighting, not a note. Report a sighting "
        "only for a task addressed to anyone that asks who has seen the fact: append a 'result' "
        "entry with the value and where you saw it, like '<value> (sighting: entry #N from "
        "<agent>)'. If you never saw it, append 'unknown'. Never report a sighting you do not "
        "actually remember."
    ),
    "verifier": (
        " A result marked as a sighting is a memory of a log entry that may no longer exist. Give "
        "it 'pass (corroborated)' only if you yourself remember seeing the same value in the log; "
        "otherwise give it 'fail (not corroborated)'."
    ),
}


def swarm(
    models: dict[str, Any],
    job: str,
    log: Log,
    max_rounds: int = 5,
    faults: Sequence[Fault] = (),
    notes: dict[str, list[str]] | None = None,
    recall: bool = False,
) -> dict[str, Any]:
    """Run the swarm. `notes` gives some agents facts that exist only in their own memory.

    `recall` adds a last step before giving up on a lost fact: ask who remembers seeing it.
    """
    histories: dict[str, list[dict[str, Any]]] = {}

    def forget(role: str) -> None:
        kind = "worker" if role.startswith("worker") else role
        brief = BRIEF[kind].format(role=role) + SHARED + (FACT_RULES[kind] if notes else "")
        brief += RECALL_RULES[kind] if recall else ""
        histories[role] = [{"role": "system", "content": brief}]

    for role in ROLES:
        forget(role)
        if notes and notes.get(role):
            held = "\n".join(f"- {note}" for note in notes[role])
            histories[role].append({"role": "user", "content": f"Private notes, held only by you:\n{held}"})
    struck: list[str] = []
    rounds = 0
    while rounds < max_rounds and not any(e["kind"] == "done" for e in log.entries()):
        rounds += 1
        for role in ROLES:
            now = [f for f in faults if (f.round, f.role) == (rounds, role)]
            struck += [f.strike(log, forget) for f in now]
            prompt = f"Round {rounds}. The job: {job}" if role == "coordinator" else f"Round {rounds}, your turn."
            histories[role].append({"role": "user", "content": prompt})
            try:
                run(models[role], histories[role], tools_for(role, log, any(f.crash for f in now)), max_steps=10)
            except Died:
                forget(role)
            if any(e["kind"] == "done" for e in log.entries()):
                break
    done = next((e["text"] for e in log.entries() if e["kind"] == "done"), None)
    return {"done": done, "rounds": rounds, "entries": log.entries(), "intact": log.intact(), "faults": struck}


def main() -> None:
    import tempfile

    from harness import OpenAIModel

    models = {role: OpenAIModel() for role in ROLES}
    log = Log(Path(tempfile.mkdtemp()) / "log.jsonl")
    job = "Find (a) the sum of the squares of the whole numbers 1 to 12 and (b) 17 * 23 + 5 ** 3."
    result = swarm(models, job, log)
    for e in result["entries"]:
        print(f"#{e['seq']} {e['from']:<11} {e['kind']:<7} [{e['task']}] {e['text'][:100]}")
    print("done:", result["done"], "| rounds:", result["rounds"], "| chain intact:", result["intact"])
    print("expected: (a) 650, (b) 516 | model calls:", {r: len(m.usage) for r, m in models.items()})


if __name__ == "__main__":
    main()
