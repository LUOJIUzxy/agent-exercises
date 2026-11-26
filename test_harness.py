from harness import Reply, Scripted, call, count_tokens, run, tool


@tool("Add two integers.", a="integer", b="integer")
def add(a: int, b: int) -> int:
    return a + b


def test_the_loop_runs_tool_calls_and_returns_the_final_text():
    model = Scripted(Reply(calls=[call("add", a=2, b=3)]), "The sum is 5.")
    messages = [{"role": "user", "content": "What is 2 + 3?"}]

    assert run(model, messages, [add]) == "The sum is 5."
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert messages[2]["content"] == "5"


def test_a_failing_or_unknown_tool_is_reported_to_the_model_not_raised():
    model = Scripted(Reply(calls=[call("add", "c1", a=1), call("nope", "c2")]), "Sorry.")
    messages = [{"role": "user", "content": "go"}]

    run(model, messages, [add])

    assert messages[2]["content"].startswith("error: TypeError")
    assert messages[3]["content"] == "error: unknown tool 'nope'"


def test_tokens_are_counted():
    assert count_tokens("hello world") == 2
