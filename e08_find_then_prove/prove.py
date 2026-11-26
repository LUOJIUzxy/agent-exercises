"""Find, then prove: a scout suspects bugs; nothing is reported until a test reproduces it.

    scout   reads the source and lists suspected bugs (cheap, allowed to be wrong)
    prover  writes one pytest test per suspicion that should fail if the bug is real
    sandbox runs that test against a copy of the code, with no network and no way to
            write outside its temp folder

A suspicion becomes a finding only if the test fails with an assertion (or an error raised
inside the code under test). A test that passes, cannot be collected, or never calls the
function is thrown away, and so is the suspicion.

    uv run python -m e08_find_then_prove.prove      # real-model run
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

SOURCE = Path(__file__).with_name("buggy.py")
SANDBOX_PROFILE = (
    "(version 1)(allow default)(deny network*)(deny file-write*)"
    '(allow file-write* (subpath "{root}") (literal "/dev/null"))'
)

SCOUT = (
    "You review Python code for bugs. Each docstring is the specification. List every function "
    "whose behaviour might contradict its docstring. Reply with only a JSON list of objects "
    '{"function": name, "claim": one sentence saying which input gives a wrong result}. '
    "Include doubtful cases too; another agent will test each one."
)
PROVER = (
    "You write one pytest test that reproduces a suspected bug. The code is importable as "
    "`buggy` (for example `from buggy import median`). The test must call the function and "
    "assert what the docstring promises, so it FAILS if the bug is real and passes if the "
    "code is right. Reply with only the Python code of the test file, no explanation."
)


def strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip() + "\n"


def calls_function(test_code: str, function: str) -> bool:
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", None)
            if name == function:
                return True
    return False


def run_in_sandbox(test_code: str, timeout_s: int = 30) -> dict[str, Any]:
    """Run the test against a copy of the code. Returns pytest's exit code and output."""
    root = Path(tempfile.mkdtemp(prefix="prove-")).resolve()
    try:
        shutil.copy(SOURCE, root / "buggy.py")
        (root / "test_claim.py").write_text(test_code, encoding="utf-8")
        command = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "test_claim.py"]
        if shutil.which("sandbox-exec"):  # macOS: no network, no writes outside the temp folder
            command = ["sandbox-exec", "-p", SANDBOX_PROFILE.format(root=root), *command]
        env = {"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(root)}  # no secrets passed on
        try:
            done = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"exit_code": None, "output": "timed out"}
        return {"exit_code": done.returncode, "output": done.stdout + done.stderr}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def judge(function: str, test_code: str, run: dict[str, Any]) -> tuple[bool, str]:
    """Is this a reproduced bug? (verdict, reason)"""
    try:
        ast.parse(test_code)
    except SyntaxError:
        return False, "the test is not valid Python"
    if not calls_function(test_code, function):
        return False, "the test never calls the function"
    if run["exit_code"] == 0:
        return False, "the test passes, so the claim is not reproduced"
    if run["exit_code"] != 1:
        return False, f"the test did not run (pytest exit code {run['exit_code']})"
    output = run["output"]
    if "AssertionError" in output or "assert " in output or "buggy.py:" in output:
        return True, "the test fails against the code"
    return False, "the test fails for a reason unrelated to the code under test"


def find_then_prove(scout: Any, prover: Any) -> dict[str, list[dict[str, Any]]]:
    source = SOURCE.read_text(encoding="utf-8")
    listed = scout.complete([{"role": "system", "content": SCOUT}, {"role": "user", "content": source}]).text
    claims = json.loads(strip_fence(listed))
    findings, dropped = [], []
    for claim in claims:
        ask = f"Code:\n{source}\nSuspected bug in `{claim['function']}`: {claim['claim']}"
        test_code = strip_fence(prover.complete([{"role": "system", "content": PROVER}, {"role": "user", "content": ask}]).text)
        proven, reason = judge(claim["function"], test_code, run_in_sandbox(test_code))
        (findings if proven else dropped).append({**claim, "test": test_code, "reason": reason})
    return {"findings": findings, "dropped": dropped}


def main() -> None:
    from harness import OpenAIModel

    scout, prover = OpenAIModel(), OpenAIModel()
    result = find_then_prove(scout, prover)
    print("planted bugs: median (even count), parse_range (last number), is_leap_year (year 2000)")
    for f in result["findings"]:
        print(f"REPORTED  {f['function']}: {f['claim'][:110]}")
    for d in result["dropped"]:
        print(f"dropped   {d['function']}: {d['claim'][:80]} -> {d['reason']}")
    print("model calls:", len(scout.usage) + len(prover.usage))


if __name__ == "__main__":
    main()
