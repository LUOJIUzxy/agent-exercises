import pytest

from harness import Scripted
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
