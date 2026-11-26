"""Router plus workers: one long-running loop that starts every request as its own process.

The router never talks to a model. It watches inbox/ for request files, starts one worker
process per request, and records how each one ended in status.json. A worker that crashes
or hangs cannot take the router, or any other request, down with it.

    python -m e05_router_workers.router WORKDIR      # stop it by creating WORKDIR/inbox/STOP
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

WORKER_TIMEOUT_S = 120


def route(workdir: Path, poll_s: float = 0.05) -> dict[str, dict]:
    inbox, outbox = workdir / "inbox", workdir / "outbox"
    inbox.mkdir(parents=True, exist_ok=True)
    outbox.mkdir(exist_ok=True)
    running: dict[str, tuple[subprocess.Popen, float]] = {}
    status: dict[str, dict] = {}

    def record() -> None:
        (workdir / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")

    while True:
        for request in sorted(inbox.glob("*.json")):
            if request.stem not in status:  # a new request: its own process, its own everything
                process = subprocess.Popen([sys.executable, "-m", "e05_router_workers.worker", str(request), str(outbox)])
                running[request.stem] = (process, time.time())
                status[request.stem] = {"state": "running", "pid": process.pid}
                record()
        for name, (process, started) in list(running.items()):
            code = process.poll()
            if code is None and time.time() - started > WORKER_TIMEOUT_S:
                process.kill()
                code = process.wait()
            if code is not None:
                del running[name]
                status[name].update(state="done" if code == 0 else "failed", exit_code=code)
                record()
        if (inbox / "STOP").exists() and not running:
            return status
        time.sleep(poll_s)


if __name__ == "__main__":
    route(Path(sys.argv[1]))
