import re

import pytest

from harness import count_tokens
from e02_flexa_mem.flexmem import FlexMem, cosine, hashed_words, seed, seed_topics, starts

A, B, C = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


class ByTopic:
    """A stand-in embedder: a text gets the vector of the first marker word it contains."""

    def __init__(self, **markers):
        self.markers, self.calls = markers, []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [next(vector for word, vector in self.markers.items() if word in text) for text in texts]


def by_topic():
    return ByTopic(export=A, PutObject=A, lint=B, billing=C)


# --- where segments start ------------------------------------------------------------------


def test_a_segment_starts_where_neighbours_stop_being_alike():
    assert starts([A, A, A, B, B, C]) == [0, 3, 5]


def test_entries_that_are_all_alike_form_one_segment():
    assert starts([A, A, A, A]) == [0]


def test_entries_that_are_all_unrelated_each_form_their_own_segment():
    assert starts([A, B, C, A]) == [0, 1, 2, 3]


def test_short_logs_have_at_most_one_segment():
    assert starts([]) == []
    assert starts([A]) == [0]


def test_a_larger_margin_asks_for_more_likeness_before_joining_neighbours():
    near = [[1.0, 0.0], [0.6, 0.8]]  # cosine 0.6

    assert starts(near, margin=0.0) == [0]
    assert starts(near, margin=0.9) == [0, 1]


def test_the_local_embedder_rates_shared_words_and_ignores_common_ones():
    lint_1, lint_2, export, filler = hashed_words(
        [
            "lint run 1: no issues in module chores_01, formatting unchanged.",
            "lint run 2: no issues in module chores_02, formatting unchanged.",
            "The nightly export job writes to the bucket acme-exports-eu.",
            "in the of and to",
        ]
    )

    assert cosine(lint_1, lint_1) == pytest.approx(1.0)
    assert cosine(lint_1, lint_2) > 0.5 > cosine(lint_1, export)
    assert cosine(filler, export) == 0.0


# --- the view, built from segments ---------------------------------------------------------


@pytest.fixture
def memory(tmp_path):
    m = FlexMem(tmp_path / "log.jsonl", budget=400, embed=by_topic())
    m.append("note", "Started looking into why the nightly export fails.")
    m.append("tool", "AccessDenied on PutObject for our service account.")
    for i in range(1, 4):
        m.append("tool", f"lint run {i}: clean.")
    m.append("fact", "Our billing cutoff is on day 28.")
    return m


def test_without_an_embedder_every_entry_is_its_own_segment(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl")
    seed(memory)

    assert [len(s) for s in memory.segments()] == [1] * 40


def test_neighbouring_entries_on_one_topic_form_a_segment(memory):
    assert [[e["seq"] for e in s] for s in memory.segments()] == [[1, 2], [3, 4, 5], [6]]


def test_the_timeline_has_one_line_per_segment(memory):
    timeline = memory.view("anything").split("\n\n")[0].splitlines()

    assert timeline == [
        "Timeline:",
        "#1–#2 mixed ×2: Started looking into why the nightly export fail…",
        "#3–#5 tool ×3: lint run 1: clean.",
        "#6 fact: Our billing cutoff is on day 28.",
    ]


def test_entries_left_off_the_timeline_are_counted_one_by_one(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl", budget=150, embed=by_topic())
    for i in range(1, 8):
        memory.append("note", f"export attempt {i} failed with a long and wordy explanation of what went wrong")
    for i in range(1, 6):
        memory.append("tool", f"lint run {i}: clean, and a long and wordy explanation of everything that was checked")
    memory.append("fact", "The billing cutoff is on the 28th, as agreed in the long and wordy planning meeting.")

    timeline = memory.view("zebra").split("\n\n")[0].splitlines()

    assert timeline[1] == "(… 7 earlier entries not listed)"  # one segment dropped, seven entries
    assert timeline[2].startswith("#8–#12 tool ×5")


def test_a_neighbour_in_the_same_segment_is_shown_though_it_shares_no_word_with_the_question(tmp_path, memory):
    question = "Why does the nightly export fail?"
    plain = FlexMem(tmp_path / "plain.jsonl", budget=400)
    for entry in memory.entries():
        plain.append(entry["kind"], entry["text"])

    def verbatim(view: str) -> str:  # the timeline shows the start of every entry; look past it
        return view.split("Relevant entries (verbatim):")[1]

    assert "PutObject" not in verbatim(plain.view(question))
    assert "PutObject" in verbatim(memory.view(question))
    assert memory.last_chosen == [1, 2]


@pytest.mark.parametrize("budget", [120, 250, 400, 2000])
def test_the_view_built_from_segments_never_exceeds_the_budget(tmp_path, budget):
    memory = FlexMem(tmp_path / "log.jsonl", budget=budget, embed=hashed_words)
    seed(memory)

    for question in ["nightly export bucket files", "lint run 17 module chores_17", "something unrelated entirely"]:
        assert count_tokens(memory.view(question)) <= budget


def test_a_segment_too_big_for_the_budget_is_shown_outwards_from_the_best_match(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl", budget=300, embed=hashed_words)
    seed(memory)  # entries 11 to 40 are thirty near-identical lint runs: one segment

    view = memory.view("lint run 17 in module chores_17")

    assert memory.last_chosen[:3] == [27, 26, 28]  # run 17 is entry 27; then its neighbours
    shown = [n for n in map(int, re.findall(r"--- #(\d+) tool ---", view)) if n >= 11]  # the lint runs shown
    assert shown == sorted(shown) and 3 <= len(shown) < 30  # in log order, and not the whole segment


def test_each_entry_is_embedded_once(memory):
    embed = memory.embed
    memory.view("export")
    memory.view("billing")
    memory.append("tool", "lint run 4: clean.")
    memory.view("export")

    assert [len(texts) for texts in embed.calls] == [6, 1]
    assert embed.calls[1] == ["lint run 4: clean."]


# --- the seeded logs -----------------------------------------------------------------------


def test_the_thirty_lint_runs_of_the_seeded_log_become_one_segment(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl", embed=hashed_words)
    seed(memory)

    assert [len(s) for s in memory.segments()] == [1] * 10 + [30]


def test_the_topic_log_keeps_each_answer_next_to_an_entry_that_matches_its_question(tmp_path):
    memory = FlexMem(tmp_path / "log.jsonl")
    questions = seed_topics(memory)

    entries = {e["seq"]: e["text"] for e in memory.entries()}
    assert len(entries) > 40
    for question, expected, first, last in questions:
        topic = " ".join(entries[seq] for seq in range(first, last + 1))
        assert all(word in topic for word in expected)
        assert all(word not in memory.view(question) for word in expected)  # entry-by-entry retrieval misses it
