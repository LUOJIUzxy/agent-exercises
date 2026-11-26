import json

import pytest

from e11_meta_server.meta import TASK, build_omni, direct_tools, schema_tokens
from e11_meta_server.servers import DESCRIPTIONS, all_servers
from harness import Reply, Scripted, call, run
from mcp_bridge import Bridge


@pytest.fixture
def omni():
    bridge = Bridge(build_omni(all_servers(), DESCRIPTIONS))
    yield bridge
    bridge.close()


def test_the_meta_server_exposes_exactly_the_four_meta_tools(omni):
    assert [t.name for t in omni.tools()] == ["discover_server", "discover_tools", "get_tool_schema", "invoke_tool"]


def test_discovery_goes_from_intent_to_server_to_tool_to_schema_to_result(omni):
    servers = json.loads(omni.call("discover_server", {"query": "units in stock for a sku"}))
    tools = json.loads(omni.call("discover_tools", {"server": "inventory"}))
    schema = json.loads(omni.call("get_tool_schema", {"server": "inventory", "tool": "get_stock"}))
    result = omni.call("invoke_tool", {"server": "inventory", "tool": "get_stock", "arguments": {"sku": "SKU-204"}})

    assert servers[0]["server"] == "inventory"
    assert {"tool": "get_stock", "summary": "Units currently in stock for a product, identified by its SKU such as SKU-204."} in tools
    assert schema["arguments"]["required"] == ["sku"]
    assert result == "7"


def test_listing_tools_does_not_send_any_argument_schema(omni):
    listing = omni.call("discover_tools", {"server": "calendar"})

    assert len(json.loads(listing)) == 6
    assert "properties" not in listing and "attendees" not in listing


def test_mistakes_come_back_as_text_the_model_can_act_on(omni):
    assert "unknown server 'billing'" in omni.call("discover_tools", {"server": "billing"})
    assert "has no tool 'nope'" in omni.call("get_tool_schema", {"server": "geo", "tool": "nope"})
    failed = omni.call("invoke_tool", {"server": "inventory", "tool": "reserve_stock", "arguments": {"sku": "SKU-204", "quantity": 99, "order_id": "A1"}})
    assert failed.startswith("error:") and "only 7 units" in failed


def test_four_meta_schemas_cost_fewer_tokens_than_eighteen_tool_schemas(omni):
    bridges = {name: Bridge(server) for name, server in all_servers().items()}
    direct = direct_tools(bridges)

    assert len(direct) == 18
    assert schema_tokens(omni.tools()) < schema_tokens(direct) / 2


def test_the_meta_schema_cost_does_not_grow_when_a_server_is_added():
    three = Bridge(build_omni(all_servers(), DESCRIPTIONS))
    servers = all_servers()
    servers["calendar_eu"] = all_servers()["calendar"]
    four = Bridge(build_omni(servers, {**DESCRIPTIONS, "calendar_eu": "A second calendar."}))

    assert schema_tokens(four.tools()) == schema_tokens(three.tools())


def test_an_agent_can_finish_the_task_through_the_meta_tools_alone(omni):
    model = Scripted(
        Reply(calls=[call("discover_server", query="stock units sku")]),
        Reply(calls=[call("discover_tools", server="inventory")]),
        Reply(calls=[call("get_tool_schema", server="inventory", tool="get_stock")]),
        Reply(calls=[call("invoke_tool", server="inventory", tool="get_stock", arguments={"sku": "SKU-204"})]),
        Reply(calls=[call("invoke_tool", server="geo", tool="distance_km", arguments={"from_city": "Leipzig", "to_city": "Munich"})]),
        "7 units; 360 km.",
    )
    messages = [{"role": "user", "content": TASK}]

    assert run(model, messages, omni.tools()) == "7 units; 360 km."
    assert [m["content"] for m in messages if m["role"] == "tool"][-2:] == ["7", "360"]
