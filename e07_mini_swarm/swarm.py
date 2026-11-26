"""A mini swarm: a coordinator, two workers and a verifier who share nothing but a log.

The log is append-only and hash-chained: every entry carries the hash of the one before, so
a rewritten or removed line is detectable. Each role may only append its own kinds of
entry. Agents take turns; on its turn an agent reads the log and appends to it.

    task     coordinator: something to do (a new attempt after a failed verdict is a new task entry)
    result   worker: its answer to a task
    verdict  verifier: pass or fail for a result, checked independently
    done     coordinator: the final answer, only once every task has passed

    uv run python -m e07_mini_swarm.swarm      # real-model run
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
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


def tools_for(role: str, log: Log) -> list[Tool]:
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


def swarm(models: dict[str, Any], job: str, log: Log, max_rounds: int = 5) -> dict[str, Any]:
    histories = {}
    for role in ROLES:
        brief = BRIEF["worker"].format(role=role) if role.startswith("worker") else BRIEF[role]
        histories[role] = [{"role": "system", "content": brief + SHARED}]
    rounds = 0
    while rounds < max_rounds and not any(e["kind"] == "done" for e in log.entries()):
        rounds += 1
        for role in ROLES:
            prompt = f"Round {rounds}. The job: {job}" if role == "coordinator" else f"Round {rounds}, your turn."
            histories[role].append({"role": "user", "content": prompt})
            run(models[role], histories[role], tools_for(role, log), max_steps=10)
            if any(e["kind"] == "done" for e in log.entries()):
                break
    done = next((e["text"] for e in log.entries() if e["kind"] == "done"), None)
    return {"done": done, "rounds": rounds, "entries": log.entries(), "intact": log.intact()}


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
