import json
import os
import subprocess
import sys

import pytest

REPORT = {"calls": [{"name": "run_report", "id": "call_r", "args": {"region": "east"}}]}


@pytest.fixture
def run(tmp_path):
    """Run one of the two scripts as its own process with a scripted model."""
    state, script = tmp_path / "state.json", tmp_path / "script.json"

    def go(module: str, *args: str, turns=None) -> subprocess.CompletedProcess:
        if turns is not None:
            script.write_text(json.dumps(turns))
        env = {**os.environ, "EXERCISE_SCRIPT": str(script), "EXERCISE_SLOW_SECONDS": "0"}
        return subprocess.run([sys.executable, "-m", module, *args], env=env, capture_output=True, text=True)

    go.state, go.script = state, script
    return go


def state_of(run) -> dict:
    return json.loads(run.state.read_text())


def test_a_slow_tool_call_saves_the_history_and_ends_the_process(run):
    done = run("e04_pause_resume.agent", "start", str(run.state), "East total?", turns=[REPORT, "51730 EUR."])

    state = state_of(run)
    assert done.returncode == 3
    assert state["status"] == "paused" and state["answer"] is None
    assert state["pending"] == [{"id": "call_r", "name": "run_report", "args": {"region": "east"}}]
    assert [m["role"] for m in state["messages"]] == ["system", "user", "assistant"]  # no result yet


def test_the_waker_runs_the_slow_tool_and_the_agent_finishes_in_a_new_process(run):
    run("e04_pause_resume.agent", "start", str(run.state), "East total?", turns=[REPORT, "East sold 51730 EUR."])

    woke = run("e04_pause_resume.waker", str(run.state))

    state = state_of(run)
    assert woke.returncode == 0
    assert (state["status"], state["answer"]) == ("done", "East sold 51730 EUR.")
    assert json.loads(state["messages"][3]["content"])["total_eur"] == 51730
    assert len(set(state["pids"])) == 2  # the agent that asked and the agent that answered are different processes


def test_waking_the_agent_before_the_result_arrived_changes_nothing(run):
    run("e04_pause_resume.agent", "start", str(run.state), "East total?", turns=[REPORT, "unused"])
    before = run.state.read_text()

    early = run("e04_pause_resume.agent", "resume", str(run.state))

    assert early.returncode == 3
    assert run.state.read_text() == before
    assert json.loads(run.script.read_text()) == ["unused"]  # the model was not called


def test_a_fast_tool_does_not_pause_the_agent(run):
    turns = [{"calls": [{"name": "list_regions", "id": "call_l"}]}, "There are four regions."]

    done = run("e04_pause_resume.agent", "start", str(run.state), "Which regions?", turns=turns)

    assert done.returncode == 0
    assert state_of(run)["answer"] == "There are four regions."


def test_fast_calls_in_the_same_turn_as_a_slow_one_are_answered_before_pausing(run):
    both = {"calls": [{"name": "list_regions", "id": "call_l"}, REPORT["calls"][0]]}
    run("e04_pause_resume.agent", "start", str(run.state), "Regions and east total?", turns=[both, "Done."])

    paused = state_of(run)
    run("e04_pause_resume.waker", str(run.state))

    assert [m.get("tool_call_id") for m in paused["messages"] if m["role"] == "tool"] == ["call_l"]
    answered = [m["tool_call_id"] for m in state_of(run)["messages"] if m["role"] == "tool"]
    assert answered == ["call_l", "call_r"]
    assert state_of(run)["answer"] == "Done."
