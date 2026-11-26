"""One request, one process: a complete agent loop that writes its answer to the outbox."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from harness import FileScripted, OpenAIModel, run, tool

RATES = {"usd": 1.08, "gbp": 0.85, "jpy": 163.2, "chf": 0.96}


@tool("Exchange rate: how many units of the currency one euro buys.", currency="string")
def euro_rate(currency: str) -> str:
    return str(RATES[currency.lower()])


@tool("Multiply two numbers exactly.", a="number", b="number")
def multiply(a: float, b: float) -> str:
    return str(round(a * b, 2))


def main(request_file: str, outbox: str) -> None:
    started = time.time()
    request = json.loads(Path(request_file).read_text(encoding="utf-8"))
    scripts = os.environ.get("EXERCISE_SCRIPT_DIR")
    model = FileScripted(Path(scripts) / f"{request['id']}.json") if scripts else OpenAIModel()
    time.sleep(float(os.environ.get("EXERCISE_WORK_SECONDS", "0")))
    messages = [
        {"role": "system", "content": "Convert currency with the tools. Never do the arithmetic yourself."},
        {"role": "user", "content": request["question"]},
    ]
    answer = run(model, messages, [euro_rate, multiply])
    result = {"id": request["id"], "answer": answer, "pid": os.getpid(), "started": started, "ended": time.time()}
    Path(outbox, f"{request['id']}.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
