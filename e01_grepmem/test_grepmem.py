from harness import Reply, Scripted, call
from e01_grepmem.grepmem import Session, fifty_scripted_turns, lookup_order, order


def session_after_fifty_turns(tmp_path, model=None):
    session = Session(model, [lookup_order], tmp_path / "log.txt")
    fifty_scripted_turns(session)
    return session


def test_every_tool_output_is_appended_with_its_turn_number(tmp_path):
    session = session_after_fifty_turns(tmp_path)

    lines = session.log.read_text().splitlines()
    assert len(lines) == 50
    assert lines[2] == "[turn 003] lookup_order(number=3): " + order(3)
    assert lines[49].startswith("[turn 050] lookup_order(number=50)")


def test_an_old_turn_is_no_longer_in_the_models_context(tmp_path):
    session = session_after_fifty_turns(tmp_path)
    session.model = Scripted("I would have to search.")

    session.ask("What was order 3?")

    sent = str(session.model.seen[0])
    assert "ORD-0003" not in sent
    assert "ORD-0050" in sent  # the last few turns are still there


def test_grep_brings_back_a_fact_from_fifty_turns_ago(tmp_path):
    session = session_after_fifty_turns(tmp_path)
    found = {}

    def answer_from_grep(messages, tools):
        found["line"] = messages[-1]["content"]
        return "It was with UPS and held at customs."

    session.model = Scripted(Reply(calls=[call("grep", pattern="ORD-0003")]), answer_from_grep)

    session.ask("Which carrier had order 3?")

    assert found["line"] == "[turn 003] lookup_order(number=3): ORD-0003 status=in transit carrier=GLS weight_kg=4"


def test_grep_output_is_not_itself_logged(tmp_path):
    session = session_after_fifty_turns(tmp_path)
    session.model = Scripted(Reply(calls=[call("grep", pattern="ORD-00")]), "Many.")

    session.ask("How many orders?")

    assert len(session.log.read_text().splitlines()) == 50


def test_grep_caps_long_results_and_says_how_many_are_left(tmp_path):
    session = session_after_fifty_turns(tmp_path)
    grep = next(t for t in session.tools if t.name == "grep")

    result = grep.fn(pattern="lookup_order")

    assert len(result.splitlines()) == 21
    assert result.splitlines()[-1] == "… 30 more matches; narrow the pattern"


def test_grep_reports_a_bad_pattern_and_no_matches_as_text(tmp_path):
    session = session_after_fifty_turns(tmp_path)
    grep = next(t for t in session.tools if t.name == "grep")

    assert grep.fn(pattern="(unclosed").startswith("error: not a valid regular expression")
    assert grep.fn(pattern="ORD-9999") == "no matches"
