"""Script mode: one `run_script` tool instead of many tool calls.

In the classic loop every tool call is a round trip through the model, and every result is
added to the context. In script mode the model writes one piece of JavaScript that calls
the same tools itself, loops and filters in code, and returns only the answer.

    uv run python -m e12_script_mode.script_mode      # real-model run, both modes
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from harness import Tool, run_tool, tool

RUNNER = Path(__file__).with_name("runner.mjs")
SANDBOX = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))'

CUSTOMERS = {
    "C1": ("Ada", "Berlin"), "C2": ("Ben", "Hamburg"), "C3": ("Cleo", "Berlin"),
    "C4": ("Dai", "Munich"), "C5": ("Eli", "Berlin"), "C6": ("Fay", "Cologne"),
}  # fmt: skip
ORDERS = {f"O{n}": (f"C{(n * 5) % 6 + 1}", 20 + n * 13) for n in range(1, 13)}


@tool("List the ids of all orders.")
def list_orders() -> list[str]:
    return list(ORDERS)


@tool("Get one order: its customer id and its total in euros.", order_id="string")
def get_order(order_id: str) -> dict[str, Any]:
    customer, total = ORDERS[order_id]
    return {"order_id": order_id, "customer_id": customer, "total_eur": total}


@tool("Get one customer: name and city.", customer_id="string")
def get_customer(customer_id: str) -> dict[str, str]:
    name, city = CUSTOMERS[customer_id]
    return {"customer_id": customer_id, "name": name, "city": city}


TOOLS = [list_orders, get_order, get_customer]
TASK = "What is the combined total, in euros, of all orders placed by customers in Berlin? Answer with the number."
BERLIN_TOTAL = sum(total for customer, total in ORDERS.values() if CUSTOMERS[customer][1] == "Berlin")


def api_docs(tools: list[Tool]) -> str:
    lines = []
    for t in tools:
        args = ", ".join(f"{name}: {spec.get('type', 'any')}" for name, spec in t.parameters["properties"].items())
        lines.append(f"  await tools.{t.name}({{{args}}})  // {t.description}")
    return "\n".join(lines)


def execute(code: str, tools: list[Tool], timeout_s: float = 20) -> dict[str, Any]:
    """Run the script in Node, answering its tool calls. Returns {result | error, logs, tool_calls}."""
    command = ["node", str(RUNNER)]
    if shutil.which("sandbox-exec"):  # no network and no file writes, whatever the script manages to reach
        command = ["sandbox-exec", "-p", SANDBOX, *command]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    killer = threading.Timer(timeout_s, process.kill)
    killer.start()
    calls = 0
    try:
        process.stdin.write(json.dumps({"code": code}) + "\n")
        process.stdin.flush()
        for line in process.stdout:
            message = json.loads(line)
            if "tool" not in message:
                outcome = {"error": message["error"]} if "error" in message else {"result": message["done"]}
                return {**outcome, "logs": message["logs"], "tool_calls": calls}
            calls += 1
            output = run_tool(tools, message["tool"], message["args"])
            if output.startswith("error:"):
                reply = {"id": message["id"], "error": output.removeprefix("error: ")}
            else:
                try:
                    reply = {"id": message["id"], "result": json.loads(output)}
                except ValueError:
                    reply = {"id": message["id"], "result": output}
            process.stdin.write(json.dumps(reply) + "\n")
            process.stdin.flush()
        return {"error": "the script was stopped (time limit) or crashed", "logs": [], "tool_calls": calls}
    finally:
        killer.cancel()
        process.kill()


def script_tool(tools: list[Tool]) -> Tool:
    description = (
        "Run JavaScript that calls the tools below and returns a value. The code is the body of an "
        "async function: use `await`, loops and variables, and `return` the final answer (keep it "
        "small). Nothing else is available: no require, fetch or files.\n" + api_docs(tools)
    )

    @tool(description, code="string")
    def run_script(code: str) -> str:
        return json.dumps(execute(code, tools))

    return run_script


def main() -> None:
    from harness import OpenAIModel, run

    print("expected:", BERLIN_TOTAL)
    for name, tools in [("classic", TOOLS), ("script", [script_tool(TOOLS)])]:
        model = OpenAIModel()
        messages = [{"role": "user", "content": TASK}]
        answer = run(model, messages, tools, max_steps=40)
        tool_calls = sum(len(m.get("tool_calls", [])) for m in messages)
        print(f"{name:<8} model calls={len(model.usage)} prompt tokens={sum(u['prompt'] for u in model.usage)} "
              f"completion tokens={sum(u['completion'] for u in model.usage)} tool calls by the model={tool_calls} | answer: {answer[:60]!r}")
        if name == "script":
            code = json.loads(messages[1]["tool_calls"][0]["function"]["arguments"])["code"]
            print("the script it wrote:\n" + "\n".join("    " + line for line in code.splitlines()))
            print("script result:", messages[2]["content"][:200])


if __name__ == "__main__":
    main()
