import json

import pytest

from harness import Reply, Scripted, call, count_tokens
from e17_drill_down.drillmem import DrillMem, answer, ask_full, ask_summaries, drill, seed


@pytest.fixture
def memory(tmp_path):
    m = DrillMem(tmp_path / "events.jsonl")
    seed(m)
    return m


def opens(*calls_):
    return Reply(calls=list(calls_))


def record(event):
    return call("open_record", f"rec{event}", event=event)


def raw(event):
    return call("open_raw", f"raw{event}", event=event)


def tool_results(request):
    return [m["content"] for m in request if m["role"] == "tool"]


# --- the three levels ---------------------------------------------------------------------


def test_each_event_keeps_a_summary_a_record_and_the_raw_output(tmp_path):
    memory = DrillMem(tmp_path / "events.jsonl")

    first = memory.append("built billing: succeeded", {"service": "billing"}, "step 1\nstep 2")
    second = memory.append("linted export: clean", {"service": "export"}, "0 issues")

    assert (first, second) == (1, 2)
    assert memory.summary(1) == "#1 built billing: succeeded"
    assert memory.record(2) == {"service": "export"}
    assert memory.raw(1) == "step 1\nstep 2"


def test_the_log_only_ever_grows(memory):
    before = memory.path.read_bytes()

    memory.append("linted auth: clean", {}, "0 issues")

    assert memory.path.read_bytes().startswith(before)


def test_the_seeded_log_puts_some_answers_only_in_the_deeper_levels(memory):
    failed_tests = next(e for e in memory.events() if e["summary"] == "ran checkout tests on staging: failed")
    billing = next(e for e in memory.events() if e["summary"] == "deployed billing to production: succeeded")

    assert "3.8.2" not in billing["summary"] and billing["record"]["version"] == "3.8.2"
    assert "test_coupon_stacking" not in json.dumps(failed_tests["record"])
    assert "test_coupon_stacking" in failed_tests["raw"]


# --- choosing which summaries to show ------------------------------------------------------


def test_candidates_are_the_summaries_sharing_most_words_with_the_question(memory):
    best = memory.candidates("Which version of billing was deployed to production?", 3)

    assert memory.summary(best[0]) == f"#{best[0]} deployed billing to production: succeeded"
    assert len(best) == 3


def test_common_words_alone_do_not_make_an_event_a_candidate(memory):
    assert memory.candidates("What was it that the zebra did to the xylophone in the end?", 5) == []


def test_candidates_never_exceed_the_number_asked_for(memory):
    assert len(memory.candidates("staging production billing search checkout auth export", 4)) == 4


# --- the driller ---------------------------------------------------------------------------


def test_the_driller_starts_with_summaries_only(memory):
    driller = Scripted(opens(call("done")))

    drill(driller, memory, "Which checkout test failed on staging?")

    first_request = json.dumps(driller.seen[0])
    assert "ran checkout tests on staging: failed" in first_request
    assert "test_coupon_stacking" not in first_request  # raw
    assert "duration_s" not in first_request  # record


def test_an_opened_record_reaches_the_driller_and_the_packet_but_the_raw_output_does_not(memory):
    event = memory.candidates("billing deployed production", 1)[0]
    driller = Scripted(opens(record(event)), opens(call("done")))

    evidence = drill(driller, memory, "Which version of billing was deployed to production?")

    assert '"version": "3.8.2"' in tool_results(driller.seen[1])[0]
    packet = evidence.packet()
    assert '"version": "3.8.2"' in packet
    assert "pulling image" not in packet
    assert evidence.opened == [(event, "record")]


def test_opening_raw_output_puts_it_in_the_packet(memory):
    event = memory.candidates("checkout tests failed staging", 1)[0]
    driller = Scripted(opens(raw(event)), opens(call("done")))

    evidence = drill(driller, memory, "Which checkout test failed on staging?")

    assert "test_coupon_stacking" in evidence.packet()


def test_opens_beyond_the_budget_are_refused_and_left_out_of_the_packet(memory):
    driller = Scripted(opens(record(1), record(2), record(3)), opens(call("done")))

    evidence = drill(driller, memory, "anything about billing", max_opens=2)

    results = tool_results(driller.seen[1])
    assert results[2].startswith("refused: the budget of 2 opens is used up")
    assert evidence.opened == [(1, "record"), (2, "record")]
    assert "--- #3 record ---" not in evidence.packet()


def test_opening_the_same_thing_twice_costs_one_open_and_shows_once(memory):
    driller = Scripted(opens(record(4), record(4)), opens(record(5)), opens(call("done")))

    evidence = drill(driller, memory, "checkout tests", max_opens=2)

    assert evidence.opened == [(4, "record"), (5, "record")]
    assert evidence.packet().count("--- #4 record ---") == 1


def test_an_event_that_does_not_exist_is_an_error_and_costs_nothing(memory):
    driller = Scripted(opens(record(999)), opens(call("done")))

    evidence = drill(driller, memory, "billing", max_opens=1)

    assert tool_results(driller.seen[1])[0] == "error: there is no event #999"
    assert evidence.opened == []


def test_the_driller_stops_when_it_says_done(memory):
    driller = Scripted(opens(call("done")), "never asked")

    evidence = drill(driller, memory, "billing")

    assert evidence.driller_calls == 1
    assert driller.turns == ["never asked"]


def test_the_driller_stops_when_it_replies_without_a_tool_call(memory):
    driller = Scripted("I have enough.", "never asked")

    assert drill(driller, memory, "billing").driller_calls == 1


def test_the_driller_is_cut_off_after_the_step_limit(memory):
    driller = Scripted(*[opens(record(i)) for i in range(1, 9)])

    evidence = drill(driller, memory, "billing", max_opens=8, max_steps=3)

    assert evidence.driller_calls == 3
    assert [event for event, _ in evidence.opened] == [1, 2, 3]


def test_a_search_lists_more_summaries_without_using_the_open_budget(memory):
    driller = Scripted(opens(call("search", words="rolled back search")), opens(call("done")))

    evidence = drill(driller, memory, "zebra", max_opens=1)

    assert "rolled back search in production: succeeded" in tool_results(driller.seen[1])[0]
    assert "rolled back search in production: succeeded" in evidence.packet()
    assert evidence.opened == []


# --- the evidence packet -------------------------------------------------------------------


@pytest.mark.parametrize("cap", [150, 400, 1200])
def test_the_packet_never_exceeds_its_cap(memory, cap):
    driller = Scripted(opens(raw(4), raw(11), raw(14), record(15)), opens(call("done")))

    evidence = drill(driller, memory, "checkout billing search staging production", max_opens=4)

    assert count_tokens(evidence.packet(cap)) <= cap


def test_output_that_does_not_fit_is_cut_and_the_cut_is_marked(memory):
    driller = Scripted(opens(raw(4)), opens(call("done")))

    packet = drill(driller, memory, "checkout tests failed staging").packet(cap=200)

    assert "--- #4 raw ---" in packet
    assert "more lines not shown)" in packet


# --- one planner call ----------------------------------------------------------------------


def test_the_planner_is_called_once_with_the_packet_and_none_of_the_drilling(memory):
    event = memory.candidates("billing deployed production", 1)[0]
    driller = Scripted(opens(record(event)), opens(call("done")))
    planner = Scripted("Version 3.8.2.")

    result = answer(planner, driller, memory, "Which version of billing was deployed to production?")

    assert result.text == "Version 3.8.2."
    assert len(planner.seen) == 1
    [system, user] = planner.seen[0]
    assert system["content"].endswith(result.packet)
    assert user == {"role": "user", "content": "Which version of billing was deployed to production?"}


def test_the_planner_gets_no_tools(memory):
    seen = []

    def planner_turn(messages, tools):
        seen.append(list(tools))
        return "ok"

    answer(Scripted(planner_turn), Scripted(opens(call("done"))), memory, "billing")

    assert seen == [[]]


# --- the two baselines ---------------------------------------------------------------------


def test_the_full_context_baseline_sends_every_raw_output_in_one_call(memory):
    model = Scripted("ok")

    ask_full(model, memory, "anything")

    assert len(model.seen) == 1
    sent = model.seen[0][0]["content"]
    assert all(e["raw"] in sent for e in memory.events())


def test_the_summaries_baseline_sends_every_summary_and_nothing_deeper(memory):
    model = Scripted("ok")

    ask_summaries(model, memory, "anything")

    sent = model.seen[0][0]["content"]
    assert all(e["summary"] in sent for e in memory.events())
    assert "test_coupon_stacking" not in sent and "3.8.2" not in sent


# --- a longer log --------------------------------------------------------------------------


def test_filler_events_come_after_the_story_and_hold_no_deploys(tmp_path, memory):
    longer = DrillMem(tmp_path / "longer.jsonl")
    seed(longer, filler=60)

    assert len(longer.events()) == 90
    assert longer.events()[:30] == memory.events()
    assert not any("deployed" in e["summary"] or "rolled back" in e["summary"] for e in longer.events()[30:])
