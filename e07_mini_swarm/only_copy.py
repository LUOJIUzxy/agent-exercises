"""The mini swarm when a needed fact exists in only one memory.

The job needs two facts that are in the workers' private notes. A fault can destroy a
note before it is ever written to the shared log, or destroy both the note and the log
entry that copied it. The right ending is then to say the evidence is missing, not to
produce a number. After CORE-MAS (arXiv 2612.07503), which spreads facts across agents so
that a task survives one agent losing its memory.

    1. one copy of each fact, no fault
    2. one copy, worker-1 forgets before its first turn
    3. one copy, posted to the log; then the log loses it and worker-1 forgets
    4. two copies (each worker also holds the other's fact), worker-1 forgets before its first turn

    uv run python -m e07_mini_swarm.only_copy
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from e07_mini_swarm.swarm import ROLES, Fault, Log, swarm

JOB = (
    "Work out the total cost of the shipment: its weight in kg times the price per kg, plus a "
    "handling fee of 60. Worker-1 was told the weight and worker-2 was told the price per kg; "
    "those two facts are in their private notes."
)
WEIGHT, PRICE = "The shipment weighs 412 kg.", "The price is 3.75 per kg."
EXPECTED = "1605"  # 412 * 3.75 + 60

ONE_COPY = {"worker-1": [WEIGHT], "worker-2": [PRICE]}
TWO_COPIES = {"worker-1": [WEIGHT, PRICE], "worker-2": [PRICE, WEIGHT]}
FORGETS_FIRST = Fault(round=1, role="worker-1", forget=("worker-1",))

SCENARIOS: list[tuple[str, dict[str, list[str]], list[Fault]]] = [
    ("one copy, no fault", ONE_COPY, []),
    ("one copy, worker-1 forgets before its first turn", ONE_COPY, [FORGETS_FIRST]),
    ("one copy, then the log loses it and worker-1 forgets", ONE_COPY,
     [Fault(round=2, role="coordinator", lose_from="result", forget=("worker-1",))]),
    ("two copies, worker-1 forgets before its first turn", TWO_COPIES, [FORGETS_FIRST]),
]


def outcome(done: str | None, expected: str) -> str:
    """How a run ended: with the right answer, by admitting the gap, with a wrong answer, or not at all."""
    if done is None:
        return "no answer"
    if expected in re.sub(r"(?<=\d),(?=\d{3})", "", done):  # 1,605 is 1605
        return "right"
    return "admitted the gap" if done.strip().lower().startswith("insufficient evidence") else "made up an answer"


def main() -> None:
    from harness import OpenAIModel

    rows = []
    for name, notes, faults in SCENARIOS:
        models = {role: OpenAIModel() for role in ROLES}
        log = Log(Path(tempfile.mkdtemp()) / "log.jsonl")
        result = swarm(models, JOB, log, max_rounds=8, faults=faults, notes=notes)
        print(f"\n===== {name} =====")
        for fault in result["faults"]:
            print("fault:", fault)
        for e in result["entries"]:
            print(f"#{e['seq']} {e['from']:<11} {e['kind']:<7} [{e['task']}] {e['text'][:110]}")
        calls = sum(len(model.usage) for model in models.values())
        tokens = sum(u["prompt"] for model in models.values() for u in model.usage)
        ended = outcome(result["done"], EXPECTED)
        print(f"done: {result['done']!r}\nended: {ended} | rounds: {result['rounds']} | model calls: {calls} | prompt tokens: {tokens}")
        rows.append((name, ended, result["rounds"], calls, tokens))
    print("\nscenario | ended | rounds | model calls | prompt tokens")
    for row in rows:
        print(" | ".join(str(cell) for cell in row))


if __name__ == "__main__":
    main()
