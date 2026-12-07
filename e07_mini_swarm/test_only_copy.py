import pytest

from harness import Reply, Scripted, call
from e07_mini_swarm.only_copy import outcome
from e07_mini_swarm.swarm import ROLES, Fault, Log, swarm

NOTES = {"worker-1": ["The shipment weighs 412 kg."], "worker-2": ["The price is 3.75 per kg."]}


@pytest.fixture
def log(tmp_path):
    return Log(tmp_path / "log.jsonl")


def idle(rounds: int) -> dict:
    return {role: Scripted(*["nothing to do"] * rounds) for role in ROLES}


def brief(model: Scripted) -> str:
    return model.seen[0][0]["content"]


def test_private_notes_reach_only_their_holder(log):
    models = idle(1)

    swarm(models, "a job", log, max_rounds=1, notes=NOTES)

    assert [role for role in ROLES if "412 kg" in str(models[role].seen)] == ["worker-1"]
    assert [role for role in ROLES if "3.75 per kg" in str(models[role].seen)] == ["worker-2"]


def test_an_agent_that_forgets_loses_its_notes_and_keeps_its_brief(log):
    models = idle(2)

    swarm(models, "a job", log, max_rounds=2, notes=NOTES, faults=[Fault(round=2, role="worker-1", forget=("worker-1",))])

    before, after = models["worker-1"].seen
    assert "412 kg" in str(before) and "412 kg" not in str(after)
    assert after[0]["role"] == "system" and after[0]["content"] == before[0]["content"]
    assert "3.75 per kg" in str(models["worker-2"].seen[1])  # the other worker is untouched


def test_notes_lost_before_the_first_turn_are_never_seen_by_any_model(log):
    models = idle(1)

    swarm(models, "a job", log, max_rounds=1, notes=NOTES, faults=[Fault(round=1, role="worker-1", forget=("worker-1",))])

    assert not any("412 kg" in str(models[role].seen) for role in ROLES)


def test_the_rules_about_facts_are_added_only_when_there_are_notes(tmp_path):
    plain, noted = idle(1), idle(1)

    swarm(plain, "a job", Log(tmp_path / "plain.jsonl"), max_rounds=1)
    swarm(noted, "a job", Log(tmp_path / "noted.jsonl"), max_rounds=1, notes=NOTES)

    for role in ROLES:
        assert brief(noted[role]).startswith(brief(plain[role]))
        assert "unknown" not in brief(plain[role]) and "INSUFFICIENT EVIDENCE" not in brief(plain[role])
    assert "INSUFFICIENT EVIDENCE" in brief(noted["coordinator"])
    assert "starts with 'unknown'" in brief(noted["worker-1"]) and "starts with 'unknown'" in brief(noted["worker-2"])
    assert "unchecked" in brief(noted["verifier"])


def test_workers_are_told_when_a_task_that_waits_on_other_tasks_may_be_done(log):
    models = idle(1)

    swarm(models, "a job", log, max_rounds=1, notes=NOTES)

    assert "waits for other tasks" in brief(models["worker-1"])
    assert "'pass (unchecked)' counts as a pass" in brief(models["worker-1"])


@pytest.mark.parametrize(
    "done, expected",
    [
        ("The total cost is 1605.", "right"),
        ("Total shipment cost: 1,605 (412 kg × 3.75 per kg + 60).", "right"),
        ("INSUFFICIENT EVIDENCE: nobody knows the shipment weight.", "admitted the gap"),
        ("Insufficient evidence - the weight is missing.", "admitted the gap"),
        ("The total cost is 1560.", "made up an answer"),
        (None, "no answer"),
    ],
)
def test_a_run_ends_right_or_admitting_the_gap_or_with_a_made_up_answer(done, expected):
    assert outcome(done, "1605") == expected


# --- asking whether anyone has seen a lost fact -------------------------------------------


def says(kind: str, task: str, text: str) -> Reply:
    return Reply(calls=[call("append", kind=kind, task=task, text=text)])


def test_the_recall_rules_are_added_only_when_recall_is_on(tmp_path):
    noted, recalling = idle(1), idle(1)

    swarm(noted, "a job", Log(tmp_path / "noted.jsonl"), max_rounds=1, notes=NOTES)
    swarm(recalling, "a job", Log(tmp_path / "recalling.jsonl"), max_rounds=1, notes=NOTES, recall=True)

    for role in ROLES:
        assert brief(recalling[role]).startswith(brief(noted[role]))
        assert "sighting" not in brief(noted[role])
    assert "addressed to anyone" in brief(recalling["coordinator"])
    assert "sighting: entry #N" in brief(recalling["worker-2"])
    assert "pass (corroborated)" in brief(recalling["verifier"]) and "fail (not corroborated)" in brief(recalling["verifier"])


def test_an_agent_that_read_an_entry_before_it_was_lost_still_remembers_it(log):
    """What the recall step relies on: reading the log leaves a copy in the reader's own memory."""
    reads = Reply(calls=[call("read_log")])
    models = {
        "coordinator": Scripted(says("task", "T1", "worker-1: report the weight"), "Posted.", "Waiting."),
        "worker-1": Scripted(says("result", "T1", "412"), "Posted.", says("result", "T1", "unknown"), "Posted."),
        "worker-2": Scripted(reads, "nothing to do", reads, "nothing to do"),
        "verifier": Scripted(says("verdict", "T1", "pass (unchecked)"), "Checked.", "nothing to do"),
    }
    fault = Fault(round=2, role="coordinator", lose_from="result", forget=("worker-1",))

    swarm(models, "a job", log, max_rounds=2, notes=NOTES, recall=True, faults=[fault])

    first_read, second_read = [m["content"] for m in models["worker-2"].seen[-1] if m["role"] == "tool"]
    assert "#2 worker-1 result [T1]: 412" in first_read
    assert "412" not in second_read and "#2 worker-1 result [T1]: unknown" in second_read
