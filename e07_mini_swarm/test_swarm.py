import json

import pytest

from harness import Reply, Scripted, call
from e07_mini_swarm.swarm import ROLES, Log, calculate_exactly, swarm, tools_for


def says(kind: str, task: str, text: str) -> Reply:
    return Reply(calls=[call("append", kind=kind, task=task, text=text)])


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path / "log.jsonl")


def test_each_role_may_only_append_its_own_kinds(log):
    log.append("coordinator", "task", "T1", "worker-1: 2 + 2")

    with pytest.raises(PermissionError):
        log.append("worker-1", "verdict", "T1", "pass 4")
    with pytest.raises(PermissionError):
        log.append("verifier", "done", "all", "4")
    assert tools_for("worker-1", log)[1].parameters["properties"]["kind"]["enum"] == ["result"]


def test_the_log_is_a_hash_chain_that_notices_rewrites_and_removals(log):
    log.append("coordinator", "task", "T1", "worker-1: 2 + 2")
    log.append("worker-1", "result", "T1", "5")
    log.append("verifier", "verdict", "T1", "fail 4")
    assert log.intact()
    lines = log.path.read_text().splitlines()

    rewritten = json.loads(lines[1]) | {"text": "4"}
    log.path.write_text("\n".join([lines[0], json.dumps(rewritten), lines[2]]) + "\n")
    assert not log.intact()

    log.path.write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert not log.intact()


def test_a_failed_result_is_retried_and_done_comes_only_after_every_pass(log):
    models = {
        "coordinator": Scripted(
            says("task", "T1", "worker-1: 2 + 2"),
            says("task", "T2", "worker-2: 3 * 3"),
            "Tasks posted.",
            says("task", "T1", "worker-1: retry 2 + 2, the verifier got 4"),
            "Retry posted.",
            says("done", "all", "T1 = 4, T2 = 9"),
            "Finished.",
        ),
        "worker-1": Scripted(says("result", "T1", "5"), "Posted.", says("result", "T1", "4"), "Posted."),
        "worker-2": Scripted(says("result", "T2", "9"), "Posted.", "nothing to do"),
        "verifier": Scripted(
            says("verdict", "T1", "fail 4"), says("verdict", "T2", "pass 9"), "Checked.", says("verdict", "T1", "pass 4"), "Checked."
        ),
    }

    result = swarm(models, "2 + 2 and 3 * 3", log)

    kinds = [(e["from"], e["kind"], e["task"]) for e in result["entries"]]
    assert kinds == [
        ("coordinator", "task", "T1"),
        ("coordinator", "task", "T2"),
        ("worker-1", "result", "T1"),
        ("worker-2", "result", "T2"),
        ("verifier", "verdict", "T1"),
        ("verifier", "verdict", "T2"),
        ("coordinator", "task", "T1"),
        ("worker-1", "result", "T1"),
        ("verifier", "verdict", "T1"),
        ("coordinator", "done", "all"),
    ]
    assert (result["done"], result["rounds"], result["intact"]) == ("T1 = 4, T2 = 9", 3, True)


def test_agents_share_the_log_and_nothing_else(log):
    models = {
        "coordinator": Scripted(says("task", "T1", "worker-1: 2 + 2"), "Posted.", says("done", "all", "4"), "Finished."),
        "worker-1": Scripted(Reply(calls=[call("read_log")]), says("result", "T1", "4"), "Posted."),
        "worker-2": Scripted("nothing to do"),
        "verifier": Scripted(says("verdict", "T1", "pass 4"), "Checked."),
    }

    swarm(models, "A secret job description: 2 + 2", log)

    assert "secret job description" not in str(models["worker-1"].seen)  # only the coordinator was told the job
    assert "#1 coordinator task [T1]: worker-1: 2 + 2" in str(models["worker-1"].seen)


def test_the_run_stops_at_the_round_limit_without_a_done_entry(log):
    idle = {role: Scripted(*["nothing to do"] * 2) for role in ROLES}

    result = swarm(idle, "anything", log, max_rounds=2)

    assert (result["done"], result["rounds"], result["entries"]) == (None, 2, [])


def test_the_calculator_does_arithmetic_and_nothing_else():
    assert calculate_exactly("17 * 23 + 5 ** 3") == "516"
    assert calculate_exactly("7 / 2") == "3.5"
    with pytest.raises(ValueError):
        calculate_exactly("__import__('os').getcwd()")
