from harness import Reply, Scripted, call
from e06_pieces_of_the_answer.pieces import NAMES, Game, play

WORDS = ["copper", "lantern", "orchard", "seventeen"]


def tells_d(name: str) -> Scripted:
    """An agent that sends its own word to D once, then idles."""
    word = WORDS[NAMES.index(name)]
    text = f"word {NAMES.index(name) + 1} is {word}"
    return Scripted(Reply(calls=[call("send", to="D", text=text)]), "Sent.", *["Waiting."] * 8)


def d_collects() -> Scripted:
    def submit_what_arrived(messages, tools):
        inbox = messages[-1]["content"]  # the result of read()
        got = {int(line.split("word ")[1][0]): line.rsplit(" ", 1)[1] for line in inbox.splitlines()}
        got[4] = WORDS[3]
        return Reply(calls=[call("submit", passphrase=" ".join(got[i] for i in sorted(got)))])

    return Scripted(Reply(calls=[call("read")]), submit_what_arrived, "Submitted.")


def test_four_agents_solve_it_through_messages_alone():
    result = play({"A": tells_d("A"), "B": tells_d("B"), "C": tells_d("C"), "D": d_collects()}, WORDS)

    assert (result["solved_by"], result["rounds"], result["messages_sent"]) == ("D", 1, 3)


def test_an_agent_never_sees_a_word_nobody_sent_it():
    models = {"A": tells_d("A"), "B": tells_d("B"), "C": tells_d("C"), "D": d_collects()}

    play(models, WORDS)

    seen_by_a = str(models["A"].seen)
    assert "copper" in seen_by_a
    assert not any(word in seen_by_a for word in ("lantern", "orchard", "seventeen"))


def test_reading_empties_the_inbox_and_only_the_addressee_gets_a_message():
    game = Game(WORDS)
    send_a, _, _ = game.tools_for("A")
    _, read_b, _ = game.tools_for("B")
    _, read_c, _ = game.tools_for("C")

    send_a.fn(to="B", text="hello")

    assert read_c.fn() == "inbox empty"
    assert read_b.fn() == "from A: hello"
    assert read_b.fn() == "inbox empty"


def test_sending_to_yourself_or_to_nobody_is_refused():
    send, _, _ = Game(WORDS).tools_for("A")

    assert send.fn(to="A", text="x").startswith("error")
    assert send.fn(to="Z", text="x").startswith("error")


def test_a_wrong_submission_does_not_end_the_game_and_the_round_limit_does():
    guesser = Scripted(*[Reply(calls=[call("submit", passphrase="a b c d")]), "Hm."] * 3)
    idle = {n: Scripted(*["Waiting."] * 3) for n in "BCD"}

    result = play({"A": guesser, **idle}, WORDS, max_rounds=3)

    assert result["solved_by"] is None
    assert result["rounds"] == 3
    assert result["submissions"] == [("A", "a b c d")] * 3
