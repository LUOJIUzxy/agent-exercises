import copy

from e03_prune_in_batches.pruning import (
    PRUNED,
    BatchPruner,
    cacheable,
    prune_every_step,
    shared_prefix,
    simulate,
    size,
    tool_step,
)


def test_the_full_history_is_never_changed_by_either_strategy():
    history = [{"role": "user", "content": "go"}, *tool_step(1), *tool_step(2), *tool_step(3)]
    before = copy.deepcopy(history)

    prune_every_step(history)
    BatchPruner(high=10, low=5)(history)

    assert history == before


def test_every_step_pruning_keeps_only_the_last_three_messages_outputs():
    history = [{"role": "user", "content": "go"}, *tool_step(1), *tool_step(2), *tool_step(3)]

    view = prune_every_step(history)

    assert [m["content"] == PRUNED for m in view if m["role"] == "tool"] == [True, False, False]
    assert len(view) == len(history)  # calls stay, so every tool output still has its call


def test_batches_leave_the_view_alone_until_the_high_water_mark():
    pruner = BatchPruner(high=6000, low=3000)
    result = simulate(pruner)
    requests = result["requests"]

    grew_only = [shared_prefix(a, b) == a for a, b in zip(requests, requests[1:])]

    assert pruner.trims >= 2
    assert grew_only.count(False) == pruner.trims  # the only requests that rewrite history are the trims
    assert result["largest_request"] <= 6000


def test_a_trim_cuts_down_to_the_low_water_mark():
    pruner = BatchPruner(high=6000, low=3000)
    sizes = [size(r) for r in simulate(pruner)["requests"]]

    after_trims = [b for a, b in zip(sizes, sizes[1:]) if b < a]

    assert after_trims and all(s <= 3000 for s in after_trims)


def test_batches_cache_far_more_of_the_input_than_pruning_every_step():
    every_step = simulate(prune_every_step)
    batches = simulate(BatchPruner(high=6000, low=3000))

    assert batches["cached_share"] > 2 * every_step["cached_share"]
    assert batches["cached_share"] > 0.6


def test_batches_send_fewer_full_price_tokens_but_more_tokens_in_total():
    every_step = simulate(prune_every_step)
    batches = simulate(BatchPruner(high=6000, low=3000))

    assert batches["full_price"] < every_step["full_price"]
    assert batches["input"] > every_step["input"]


def test_the_cache_ignores_short_prefixes_and_rounds_down():
    assert [cacheable(n) for n in (0, 1023, 1024, 1100, 1152, 5000)] == [0, 0, 1024, 1024, 1152, 4992]
