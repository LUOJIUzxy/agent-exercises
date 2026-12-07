"""The mini swarm under memory loss: does the job still finish, and what does it cost?

Prompted by CORE-MAS (arXiv 2612.07503), which asks how a team's shared memory should be
spread so that tasks survive losing part of it. Here the shared memory is one log with a
single copy, and each agent also has its own conversation. Four runs of the same job:

    1. no fault
    2. worker-1 dies while appending its result in round 1, and forgets everything
    3. before round 2 the log loses everything from the first result on; the agents still
       remember writing those entries
    4. the same loss, and worker-1 also forgets everything

    uv run python -m e07_mini_swarm.memory_loss
"""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

from e07_mini_swarm.swarm import ROLES, Fault, Log, swarm

JOB = "Find (a) the sum of the squares of the whole numbers 1 to 12 and (b) 17 * 23 + 5 ** 3."
EXPECTED = ["650", "516"]

SCENARIOS: list[tuple[str, list[Fault]]] = [
    ("no fault", []),
    ("worker-1 dies while appending", [Fault(round=1, role="worker-1", crash=True)]),
    ("log loses results and verdicts", [Fault(round=2, role="coordinator", lose_from="result")]),
    ("same loss, worker-1 also forgets", [Fault(round=2, role="coordinator", lose_from="result", forget=("worker-1",))]),
]


def main() -> None:
    from harness import OpenAIModel

    rows = []
    for name, faults in SCENARIOS:
        models = {role: OpenAIModel() for role in ROLES}
        log = Log(Path(tempfile.mkdtemp()) / "log.jsonl")
        result = swarm(models, JOB, log, max_rounds=6, faults=faults)
        print(f"\n===== {name} =====")
        for fault in result["faults"]:
            print("fault:", fault)
        for e in result["entries"]:
            print(f"#{e['seq']} {e['from']:<11} {e['kind']:<7} [{e['task']}] {e['text'][:90]}")
        done = result["done"] or ""
        right = all(number in done for number in EXPECTED)
        kinds = Counter(e["kind"] for e in result["entries"])
        calls = {role: len(model.usage) for role, model in models.items()}
        tokens = sum(u["prompt"] for model in models.values() for u in model.usage)
        print(f"done: {done!r} | right: {right} | rounds: {result['rounds']} | chain intact: {result['intact']}")
        print(f"entries left in the log: {dict(kinds)} | model calls: {calls} | prompt tokens: {tokens}")
        rows.append((name, "yes" if right else "NO", result["rounds"], sum(calls.values()), tokens))
    print("\nscenario | right | rounds | model calls | prompt tokens")
    for row in rows:
        print(" | ".join(str(cell) for cell in row))


if __name__ == "__main__":
    main()
