import pytest

from harness import Reply, Scripted, call
from e07_mini_swarm.swarm import Died, Fault, Log, swarm, tools_for


def says(kind: str, task: str, text: str) -> Reply:
    return Reply(calls=[call("append", kind=kind, task=task, text=text)])


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path / "log.jsonl")


def one_task_swarm(worker_1: Scripted, verifier: Scripted) -> dict:
    """One task for worker-1. The coordinator waits in round 2 and finishes in round 3."""
    return {
        "coordinator": Scripted(
            says("task", "T1", "worker-1: 2 + 2"), "Posted.", "Waiting.", says("done", "all", "4"), "Finished."
        ),
        "worker-1": worker_1,
        "worker-2": Scripted("nothing to do", "nothing to do"),
        "verifier": verifier,
    }


def tool_results(request):
    return [m["content"] for m in request if m["role"] == "tool"]


# --- losing part of the shared log ---------------------------------------------------------


def test_a_lost_tail_leaves_a_valid_chain_but_a_remembered_head_notices(log):
    log.append("coordinator", "task", "T1", "worker-1: 2 + 2")
    log.append("worker-1", "result", "T1", "4")
    head = log.head()
    log.append("verifier", "verdict", "T1", "pass 4")
    assert log.extends(head)

    log.lose_tail(2)

    assert [e["kind"] for e in log.entries()] == ["task"]
    assert log.intact()  # the chain alone cannot tell that entries are missing from the end
    assert not log.extends(head)


def test_an_empty_head_is_extended_by_any_log(log):
    head = log.head()

    log.append("coordinator", "task", "T1", "worker-1: 2 + 2")

    assert log.extends(head)


def test_entries_lost_from_the_log_stay_in_the_memory_of_the_agent_that_wrote_them(log):
    models = one_task_swarm(
        worker_1=Scripted(
            says("result", "T1", "4"), "Posted.", Reply(calls=[call("read_log")]), says("result", "T1", "4"), "Posted again."
        ),
        verifier=Scripted(says("verdict", "T1", "pass 4"), "Checked.", says("verdict", "T1", "pass 4"), "Checked."),
    )

    result = swarm(models, "2 + 2", log, faults=[Fault(round=2, role="coordinator", lose_from="result")])

    after_reading = models["worker-1"].seen[3]  # its second request in round 2
    assert tool_results(after_reading) == ["appended as #2", "#1 coordinator task [T1]: worker-1: 2 + 2"]
    assert result["faults"] == ["round 2, at coordinator's turn: the log lost its last 2 entries"]
    assert [(e["seq"], e["kind"]) for e in result["entries"]] == [(1, "task"), (2, "result"), (3, "verdict"), (4, "done")]
    assert (result["done"], result["rounds"], result["intact"]) == ("4", 3, True)


# --- an agent losing its own memory --------------------------------------------------------


@pytest.mark.parametrize("faults, remembers", [([], True), ([Fault(round=2, role="worker-1", forget=("worker-1",))], False)])
def test_an_agent_that_forgets_starts_its_turn_with_only_its_brief(log, faults, remembers):
    models = one_task_swarm(
        worker_1=Scripted("I will remember the word marzipan.", says("result", "T1", "4"), "Posted."),
        verifier=Scripted("nothing to do", says("verdict", "T1", "pass 4"), "Checked."),
    )

    result = swarm(models, "2 + 2", log, faults=faults)

    round_2_request = models["worker-1"].seen[1]
    assert ("marzipan" in str(round_2_request)) is remembers
    assert round_2_request[0]["role"] == "system" and round_2_request[-1]["content"] == "Round 2, your turn."
    assert result["done"] == "4"


def test_a_worker_that_dies_while_appending_writes_nothing_and_remembers_nothing(log):
    models = one_task_swarm(
        worker_1=Scripted(says("result", "T1", "4"), says("result", "T1", "4"), "Posted."),
        verifier=Scripted("nothing to do", says("verdict", "T1", "pass 4"), "Checked."),
    )

    result = swarm(models, "2 + 2", log, faults=[Fault(round=1, role="worker-1", crash=True)])

    assert [m["role"] for m in models["worker-1"].seen[1]] == ["system", "user"]  # round 2 starts from nothing
    assert [(e["from"], e["kind"]) for e in result["entries"]] == [
        ("coordinator", "task"),
        ("worker-1", "result"),
        ("verifier", "verdict"),
        ("coordinator", "done"),
    ]
    assert result["faults"] == ["round 1, at worker-1's turn: worker-1 died while appending and forgot everything"]
    assert (result["done"], result["rounds"]) == ("4", 3)


def test_a_dying_append_raises_past_the_agent_loop_and_leaves_the_log_alone(log):
    append = tools_for("worker-1", log, dies_on_append=True)[1]

    with pytest.raises(Died):
        append.fn(kind="result", task="T1", text="4")
    assert log.entries() == []
    assert not issubclass(Died, Exception)  # the loop turns ordinary errors into text for the model


def test_a_fault_whose_round_never_comes_is_not_reported(log):
    models = one_task_swarm(
        worker_1=Scripted(says("result", "T1", "4"), "Posted.", "nothing to do"),
        verifier=Scripted(says("verdict", "T1", "pass 4"), "Checked.", "nothing to do"),
    )

    result = swarm(models, "2 + 2", log, faults=[Fault(round=9, role="worker-1", forget=("worker-1",))])

    assert result["faults"] == []
