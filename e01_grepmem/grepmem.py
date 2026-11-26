"""GrepMem: every tool output is appended to log.txt and the agent gets one `grep` tool.

The model only sees the last few turns. Anything older has to be found by grepping the
log, so memory costs no context until the agent asks for it.

    uv run python -m e01_grepmem.grepmem      # real-model run
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from harness import Reply, Scripted, Tool, call, run, tool

SYSTEM = (
    "You only see the last few turns of this conversation. Every earlier tool output is in a "
    "log you can search with grep(pattern), a case-insensitive regular expression. Log lines "
    "look like '[turn 007] tool_name(args): output'. Search the log before saying you don't know."
)
MAX_HITS = 20


class Session:
    def __init__(self, model: Any, tools: list[Tool], log: Path, window: int = 3) -> None:
        self.model, self.log, self.window = model, log, window
        self.turns: list[list[dict[str, Any]]] = []  # one list of messages per finished turn
        self.tools = [self._logged(t) for t in tools] + [self._grep_tool()]

    def _logged(self, inner: Tool) -> Tool:
        def fn(**args: Any) -> Any:
            output = inner.fn(**args)
            shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
            line = f"[turn {len(self.turns) + 1:03d}] {inner.name}({shown}): {output}".replace("\n", "\\n")
            with self.log.open("a", encoding="utf-8") as f:  # append-only
                f.write(line + "\n")
            return output

        return Tool(inner.name, inner.description, inner.parameters, fn)

    def _grep_tool(self) -> Tool:
        @tool("Search the log of all earlier tool outputs. Returns matching lines.", pattern="string")
        def grep(pattern: str) -> str:
            try:
                wanted = re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                return f"error: not a valid regular expression ({exc})"
            lines = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
            hits = [line for line in lines if wanted.search(line)]
            if not hits:
                return "no matches"
            more = f"\n… {len(hits) - MAX_HITS} more matches; narrow the pattern" if len(hits) > MAX_HITS else ""
            return "\n".join(hits[:MAX_HITS]) + more

        return grep  # its own output is not logged: that would fill the log with copies

    def ask(self, text: str) -> str:
        recent = [m for turn in self.turns[-self.window :] for m in turn]
        messages = [{"role": "system", "content": SYSTEM}, *recent, {"role": "user", "content": text}]
        start = len(messages) - 1
        answer = run(self.model, messages, self.tools)
        self.turns.append(messages[start:])
        return answer


# --- a small world to remember -------------------------------------------------------------

CARRIERS = ["DHL", "Hermes", "UPS", "DPD", "GLS"]
STATES = ["delivered", "in transit", "held at customs", "returned to sender", "awaiting pickup"]


def order(n: int) -> str:
    return f"ORD-{n:04d} status={STATES[(n * 7) % 5]} carrier={CARRIERS[(n * 3) % 5]} weight_kg={1 + (n * 13) % 9}"


@tool("Look up one order by its number.", number="integer")
def lookup_order(number: int) -> str:
    return order(number)


def fifty_scripted_turns(session: Session) -> None:
    """Fill the log without spending model calls: a scripted model looks up orders 1 to 50."""
    real = session.model
    for n in range(1, 51):
        session.model = Scripted(Reply(calls=[call("lookup_order", number=n)]), f"Order {n} looked up.")
        session.ask(f"Look up order {n}.")
    session.model = real


def main() -> None:
    import tempfile

    from harness import OpenAIModel

    model = OpenAIModel()
    session = Session(model, [lookup_order], Path(tempfile.mkdtemp()) / "log.txt")
    fifty_scripted_turns(session)
    question = "Way back we looked up order 3. Which carrier had it, and what was its status?"
    answer = session.ask(question)
    greps = [c["function"]["arguments"] for m in session.turns[-1] for c in m.get("tool_calls", [])]
    print("log lines:", len(session.log.read_text().splitlines()))
    print("expected :", order(3))
    print("greps    :", greps)
    print("answer   :", answer)
    print("usage    :", model.usage)


if __name__ == "__main__":
    main()
