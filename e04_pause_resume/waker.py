"""The second script: do the slow work a paused agent is waiting for, then wake it up."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from e04_pause_resume.agent import TOOLS, load, save
from harness import run_tool


def wake(path: Path) -> int:
    state = load(path)
    for pending in state["pending"]:
        result = run_tool(TOOLS, pending["name"], pending["args"])  # the slow part happens here
        state["messages"].append({"role": "tool", "tool_call_id": pending["id"], "content": result})
    state.update(pending=[], status="running")
    save(path, state)
    return subprocess.run([sys.executable, "-m", "e04_pause_resume.agent", "resume", str(path)]).returncode


if __name__ == "__main__":
    sys.exit(wake(Path(sys.argv[1])))
