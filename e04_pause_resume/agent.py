"""Pause and resume: the agent never waits for a slow tool.

When the model calls a slow tool, the agent writes its whole history and the pending call
to a JSON file and exits (code 3). Nothing of it is left running. `waker.py` does the slow
work, puts the result into the file and starts the agent again, which carries on from the
saved history as if it had waited.

    python -m e04_pause_resume.agent start state.json "question"
    python -m e04_pause_resume.waker state.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from harness import assistant_message, model_from_env, run_tool, tool

PAUSED = 3
SLOW = {"run_report"}  # the agent does not run these itself

SYSTEM = "You answer questions about sales. Use the tools; never guess a number."


@tool("Build the quarterly sales report for a region. Takes several minutes.", region="string")
def run_report(region: str) -> str:  # executed by the waker, not by the agent
    import time

    time.sleep(float(os.environ.get("EXERCISE_SLOW_SECONDS", "3")))
    totals = {"north": 48210, "south": 39955, "east": 51730, "west": 44102}
    return json.dumps({"region": region, "total_eur": totals.get(region.lower(), 0), "orders": 1200 + len(region)})


@tool("List the sales regions.")
def list_regions() -> str:
    return "north, south, east, west"


TOOLS = [run_report, list_regions]


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, state: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def advance(path: Path) -> int:
    """Run the loop from the saved history until it finishes (0) or must pause (3)."""
    state = load(path)
    if state["pending"]:  # woken too early: the slow result is not there yet
        return PAUSED
    state["pids"].append(os.getpid())
    model, messages = model_from_env(), state["messages"]
    for _ in range(12):
        reply = model.complete(messages, TOOLS)
        messages.append(assistant_message(reply))
        if not reply.calls:
            state.update(status="done", answer=reply.text)
            save(path, state)
            return 0
        for c in reply.calls:
            if c["name"] in SLOW:
                state["pending"].append(c)
            else:
                messages.append({"role": "tool", "tool_call_id": c["id"], "content": run_tool(TOOLS, c["name"], c["args"])})
        if state["pending"]:
            state["status"] = "paused"
            save(path, state)
            return PAUSED
    raise RuntimeError("No final answer")


def main(argv: list[str]) -> int:
    command, path = argv[0], Path(argv[1])
    if command == "start":
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": argv[2]}]
        save(path, {"status": "running", "messages": messages, "pending": [], "pids": [], "answer": None})
    return advance(path)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
