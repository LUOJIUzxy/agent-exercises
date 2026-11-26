import json

from e14_a2ui.agent import CATALOG_ID, FORCED, build_page, generate, parse, validate
from harness import Scripted

GOOD = [
    {"version": "1.0", "createSurface": {"surfaceId": "s", "catalogId": CATALOG_ID}},
    {"version": "1.0", "updateComponents": {"surfaceId": "s", "components": [
        {"id": "root", "component": "Card", "child": "t"},
        {"id": "t", "component": "Text", "text": "Hello"},
    ]}},
]  # fmt: skip


def test_a_well_formed_surface_has_no_problems():
    assert validate(GOOD) == []


def test_a_component_outside_the_catalog_is_named():
    assert validate(FORCED) == ["unknown component type 'SeatMap' (id map)"]


def test_structural_mistakes_are_each_reported():
    broken = [
        {"version": "0.8", "surfaceUpdate": {}},
        {"version": "1.0", "updateComponents": {"surfaceId": "ghost", "components": [{"id": "a", "component": "Card", "child": "b"}]}},
    ]

    assert validate(broken) == [
        "message 1: needs version 1.0 and exactly one of createSurface, updateComponents, updateDataModel, deleteSurface",
        "message 2: surface 'ghost' was never created",
        'no component has id "root"',
        "a refers to missing component 'b'",
    ]


def test_the_agents_reply_is_read_line_by_line_even_inside_a_code_fence():
    reply = "```json\n" + "\n".join(json.dumps(m) for m in GOOD) + "\n```"

    assert parse(reply) == GOOD
    assert generate(Scripted(reply), "a greeting card") == GOOD


def test_the_agent_is_told_which_components_the_app_has():
    model = Scripted("\n".join(json.dumps(m) for m in GOOD))

    generate(model, "a greeting card")

    system = model.seen[0][0]["content"]
    assert "DateTimeInput" in system and "SeatMap" not in system


def test_the_built_page_is_self_contained(tmp_path):
    page = build_page(GOOD, tmp_path / "out" / "page.html").read_text()

    assert json.dumps(GOOD) in page
    assert "function apply(state, message)" in page and "\nexport " not in page
    assert "__A2UI_MODULE__" not in page and "__MESSAGES__" not in page
