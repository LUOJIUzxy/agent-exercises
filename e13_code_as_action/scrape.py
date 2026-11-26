"""Code as the action: browser-use 1.0 on a small local scraping task.

The agent does not pick from a list of browser actions. It writes Python in a REPL that
drives Chrome, so the interesting output is the code it wrote. This script runs the task
and then prints where that code ended up.

    uv run python scrape.py
"""

import json
import os
import sys
from pathlib import Path

from dotenv import dotenv_values

HERE = Path(__file__).resolve().parent
neighbour = dotenv_values(HERE.parent.parent / "tax-agent" / ".env")
os.environ.setdefault("OPENAI_API_KEY", neighbour.get("OPENAI_API_KEY") or "")
os.environ["ANONYMIZED_TELEMETRY"] = "false"
os.environ["BROWSER_USE_AUTO_LOGIN"] = "false"

from browser_use import Agent, Browser, ChatOpenAI  # noqa: E402

MODEL = os.environ.get("EXERCISE_MODEL") or (neighbour.get("TAX_AGENT_MODEL") or "").removeprefix("openai:")
TASK = (
    f"Open {(HERE / 'shop.html').as_uri()} . The page has a price list, and a button that reveals "
    "weekly offers. Return the three cheapest items that are in stock, counting the weekly offers "
    'too, as JSON: [{"item": name, "price_eur": number}], cheapest first.'
)
EXPECTED = [{"item": "Bananas 1 kg", "price_eur": 0.99}, {"item": "Tomato passata", "price_eur": 1.29}, {"item": "Dark chocolate", "price_eur": 1.49}]


def main() -> None:
    workspace = HERE / "runs" / "latest"
    agent = Agent(TASK, llm=ChatOpenAI(MODEL), browser=Browser("chromium", headless=True), workspace=workspace, judge=False)
    result = agent.run_sync()
    print("FINAL:", result.final_result())
    print("EXPECTED:", json.dumps(EXPECTED))
    written = []
    for message in result.messages:  # the model's turns: each tool call carries the Python it wrote
        for part in getattr(message, "parts", []):
            args = getattr(part, "args", None)
            if getattr(part, "part_kind", "") == "tool-call" and args:
                args = json.loads(args) if isinstance(args, str) else args
                code = args.get("code") or args.get("python") or json.dumps(args)
                written.append(f"# --- step {len(written) + 1}: {part.tool_name} ---\n{code}")
    if not written:
        print("MESSAGE SHAPES:", [(type(m).__name__, [type(x).__name__ for x in getattr(m, "parts", [])]) for m in result.messages][:8])
    (workspace / "code_the_agent_wrote.py").write_text("\n\n".join(written) + "\n", encoding="utf-8")
    print("\n\n".join(written))
    print("USAGE:", getattr(result, "usage", None), "| COST:", getattr(result, "cost_usd", None))


if __name__ == "__main__":
    sys.exit(main())
