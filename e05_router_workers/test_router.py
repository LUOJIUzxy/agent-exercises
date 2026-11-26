import json
import os
import subprocess
import sys
import time

import pytest


def convert(amount: int, currency: str, total: str) -> list:
    return [
        {"calls": [{"name": "euro_rate", "id": "c1", "args": {"currency": currency}}]},
        {"calls": [{"name": "multiply", "id": "c2", "args": {"a": amount, "b": 1}}]},
        f"{amount} EUR is {total} {currency.upper()}.",
    ]


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "inbox").mkdir()
    (tmp_path / "scripts").mkdir()
    return tmp_path


def submit(workdir, name: str, question: str, script: list | None) -> None:
    if script is not None:  # no script file makes that worker crash
        (workdir / "scripts" / f"{name}.json").write_text(json.dumps(script))
    (workdir / "inbox" / f"{name}.json").write_text(json.dumps({"id": name, "question": question}))


def start_router(workdir, work_seconds="0.4") -> subprocess.Popen:
    env = {**os.environ, "EXERCISE_SCRIPT_DIR": str(workdir / "scripts"), "EXERCISE_WORK_SECONDS": work_seconds}
    return subprocess.Popen([sys.executable, "-m", "e05_router_workers.router", str(workdir)], env=env)


def stop(workdir, router: subprocess.Popen) -> dict:
    (workdir / "inbox" / "STOP").touch()
    assert router.wait(timeout=30) == 0
    return json.loads((workdir / "status.json").read_text())


def answers(workdir) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in (workdir / "outbox").glob("*.json")}


def test_each_request_gets_its_own_process_and_its_own_answer(workdir):
    submit(workdir, "a", "100 EUR in USD?", convert(100, "usd", "108.0"))
    submit(workdir, "b", "50 EUR in GBP?", convert(50, "gbp", "42.5"))
    router = start_router(workdir)

    status = stop(workdir, router)

    got = answers(workdir)
    assert {k: v["answer"] for k, v in got.items()} == {"a": "100 EUR is 108.0 USD.", "b": "50 EUR is 42.5 GBP."}
    assert len({got["a"]["pid"], got["b"]["pid"], router.pid}) == 3
    assert {k: v["state"] for k, v in status.items()} == {"a": "done", "b": "done"}


def test_requests_run_at_the_same_time(workdir):
    for name in ("a", "b", "c"):
        submit(workdir, name, "1 EUR in CHF?", convert(1, "chf", "0.96"))

    stop(workdir, start_router(workdir, work_seconds="0.6"))

    spans = [(v["started"], v["ended"]) for v in answers(workdir).values()]
    assert max(start for start, _ in spans) < min(end for _, end in spans)  # all three overlapped


def test_a_crashing_worker_is_recorded_and_everything_else_carries_on(workdir):
    submit(workdir, "bad", "This one has no script and crashes.", None)
    submit(workdir, "good", "100 EUR in USD?", convert(100, "usd", "108.0"))
    router = start_router(workdir)

    status = stop(workdir, router)

    assert status["bad"]["state"] == "failed" and status["bad"]["exit_code"] != 0
    assert status["good"]["state"] == "done"
    assert list(answers(workdir)) == ["good"]


def test_a_request_that_arrives_later_is_picked_up_by_the_running_router(workdir):
    router = start_router(workdir, work_seconds="0")
    time.sleep(0.5)
    assert router.poll() is None  # still looping with nothing to do

    submit(workdir, "late", "50 EUR in GBP?", convert(50, "gbp", "42.5"))
    deadline = time.time() + 20
    while "late" not in answers(workdir) and time.time() < deadline:
        time.sleep(0.05)

    assert stop(workdir, router)["late"]["state"] == "done"
