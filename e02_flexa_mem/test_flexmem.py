import pytest

from harness import Scripted, count_tokens
from e02_flexa_mem.flexmem import NOTES, FlexMem, ask, seed


@pytest.fixture
def memory(tmp_path):
    m = FlexMem(tmp_path / "log.jsonl", budget=400)
    seed(m)
    return m


def test_the_log_only_ever_grows(memory):
    before = memory.path.read_bytes()

    memory.append("fact", "A new fact.")

    assert memory.path.read_bytes().startswith(before)
    assert memory.entries()[-1] == {"seq": 41, "kind": "fact", "text": "A new fact."}


@pytest.mark.parametrize("budget", [120, 250, 400, 2000])
def test_the_view_never_exceeds_the_budget(tmp_path, budget):
    memory = FlexMem(tmp_path / "log.jsonl", budget=budget)
    seed(memory)

    for question in ["nightly export bucket files", "rate limit Lindqvist", "something unrelated entirely"]:
        assert count_tokens(memory.view(question)) <= budget


def test_the_most_relevant_entry_is_shown_verbatim(memory):
    view = memory.view("How long does the nightly export keep its files?")

    assert NOTES[3][1] in view
    assert memory.last_chosen[0] == 4


def test_the_timeline_drops_the_oldest_lines_and_says_how_many(memory):
    lines = memory.view("anything").split("\n\n")[0].splitlines()

    assert lines[0] == "Timeline:"
    assert lines[1].startswith("(… ") and lines[1].endswith(" earlier entries not listed)")
    assert lines[-1].startswith("#40 tool: lint run 30")
    listed = len(lines) - 2
    assert lines[1] == f"(… {40 - listed} earlier entries not listed)"


def test_a_short_log_is_listed_in_full(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl", budget=400)
    memory.append("fact", "The sky is blue.")
    memory.append("fact", "Water is wet.")

    assert memory.view("sky").startswith("Timeline:\n#1 fact: The sky is blue.\n#2 fact: Water is wet.")


def test_an_entry_too_big_for_the_budget_is_skipped_but_smaller_ones_still_fit(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl", budget=200)
    memory.append("tool", "export " * 400)  # relevant, but far larger than the whole budget
    memory.append("fact", "The export job runs nightly.")

    view = memory.view("export job")

    assert memory.last_chosen == [2]
    assert count_tokens(view) <= 200


def test_a_question_nothing_matches_says_so(memory):
    assert memory.view("zebra xylophone").endswith("(none matched the question)")


def test_the_model_gets_the_view_and_no_chat_history(memory):
    model = Scripted("35 days, in acme-exports-eu.")

    ask(model, memory, "Which bucket does the nightly export use?")

    [system, user] = model.seen[0]
    assert "acme-exports-eu" in system["content"]
    assert user == {"role": "user", "content": "Which bucket does the nightly export use?"}
