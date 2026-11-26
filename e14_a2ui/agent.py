"""A2UI: an agent that answers with a form instead of text, rendered by a React page.

The agent emits A2UI v1.0 messages (one JSON object per line). `build_page` puts them into
page.html, a small React renderer whose logic lives in a2ui.mjs. Then the agent is asked
for something the app's catalog does not have, to see what both sides do.

    uv run python -m e14_a2ui.agent      # real-model run; writes e14_a2ui/out/*.html
    node --test e14_a2ui/a2ui.test.mjs   # renderer logic tests
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CATALOG_ID = "https://a2ui.org/specification/v1_0/catalogs/basic/catalog.json"
CATALOG = ["Text", "Card", "Row", "Column", "TextField", "DateTimeInput", "Button", "ChoicePicker", "CheckBox", "Divider"]
ENVELOPES = ("createSurface", "updateComponents", "updateDataModel", "deleteSurface")

SYSTEM = f"""You answer with a user interface, written as A2UI v1.0 messages: one JSON object per line and nothing else.

Messages (each has "version": "1.0" and exactly one of these keys):
- {{"createSurface": {{"surfaceId": "...", "catalogId": "{CATALOG_ID}"}}}}
- {{"updateComponents": {{"surfaceId": "...", "components": [ ... ]}}}}  a flat list; exactly one component has id "root"
- {{"updateDataModel": {{"surfaceId": "...", "path": "/...", "value": ...}}}}  initial values

A component is {{"id": "...", "component": "<Type>", ...properties}}. Children are referenced by id:
"child": "<id>" or "children": ["<id>", ...]. A value is a literal or a binding {{"@path": "/json/pointer"}}.

The app can render only these component types:
- Text: text; variant "body" or "caption"
- Card: child
- Row, Column: children
- TextField: label, value (bind it); placeholder; variant "shortText", "longText", "number" or "obscured"
- DateTimeInput: value (bind it); label; enableDate, enableTime (booleans)
- ChoicePicker: options [{{"label": "...", "value": "..."}}], value (bind it, a list); label
- CheckBox: label, value (bind it)
- Button: child (a Text id); variant "primary" or "default"; action {{"event": {{"name": "...", "context": {{...bindings}}}}}}
- Divider"""


def parse(reply: str) -> list[dict[str, Any]]:
    """The reply's JSON lines, tolerating a code fence around them."""
    lines = [line for line in reply.strip().splitlines() if line.strip() and not line.strip().startswith("```")]
    return [json.loads(line) for line in lines]


def generate(model: Any, request: str) -> list[dict[str, Any]]:
    return parse(model.complete([{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]).text)


def validate(messages: list[dict[str, Any]], catalog: list[str] = CATALOG) -> list[str]:
    """Problems a renderer with this catalog would hit. Empty means it will draw."""
    problems, components, surfaces = [], {}, set()
    for n, message in enumerate(messages, start=1):
        kinds = [k for k in ENVELOPES if k in message]
        if message.get("version") != "1.0" or len(kinds) != 1:
            problems.append(f"message {n}: needs version 1.0 and exactly one of {', '.join(ENVELOPES)}")
            continue
        body = message[kinds[0]]
        if kinds[0] == "createSurface":
            surfaces.add(body.get("surfaceId"))
        elif body.get("surfaceId") not in surfaces:
            problems.append(f"message {n}: surface {body.get('surfaceId')!r} was never created")
        for component in body.get("components", []):
            components[component["id"]] = component
    if "root" not in components:
        problems.append('no component has id "root"')
    for component in components.values():
        if component["component"] not in catalog:
            problems.append(f"unknown component type {component['component']!r} (id {component['id']})")
        wanted = list(component.get("children") or []) + ([component["child"]] if isinstance(component.get("child"), str) else [])
        problems += [f"{component['id']} refers to missing component {child!r}" for child in wanted if child not in components]
    return problems


def build_page(messages: list[dict[str, Any]], out: Path) -> Path:
    """A self-contained page: the renderer logic and the messages are inlined, so it opens from disk."""
    module = re.sub(r"^export ", "", (HERE / "a2ui.mjs").read_text(encoding="utf-8"), flags=re.MULTILINE)
    page = (HERE / "page.html").read_text(encoding="utf-8")
    page = page.replace("/*__A2UI_MODULE__*/", module).replace("/*__MESSAGES__*/[]", json.dumps(messages).replace("</", "<\\/"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


BOOKING = "Give me a card to book a restaurant table: my name, the date and time, the number of guests, and a Book button."
MISSING = (
    "Give me a card to book a restaurant table: my name, the date and time, a seat map of the dining "
    "room where I can tap the table I want, and a five-star slider to rate my last visit. Then a Book button."
)
FORCED = [
    {"version": "1.0", "createSurface": {"surfaceId": "s", "catalogId": CATALOG_ID}},
    {"version": "1.0", "updateComponents": {"surfaceId": "s", "components": [
        {"id": "root", "component": "Card", "child": "col"},
        {"id": "col", "component": "Column", "children": ["title", "map", "name", "go"]},
        {"id": "title", "component": "Text", "text": "Pick your table"},
        {"id": "map", "component": "SeatMap", "rows": 4, "seatsPerRow": 6, "value": {"@path": "/seat"}},
        {"id": "name", "component": "TextField", "label": "Name", "value": {"@path": "/name"}},
        {"id": "go_label", "component": "Text", "text": "Book"},
        {"id": "go", "component": "Button", "child": "go_label", "variant": "primary",
         "action": {"event": {"name": "book", "context": {"name": {"@path": "/name"}, "seat": {"@path": "/seat"}}}}},
    ]}},
    {"version": "1.0", "updateDataModel": {"surfaceId": "s", "path": "/", "value": {"name": "Ada"}}},
]  # fmt: skip


def main() -> None:
    from harness import OpenAIModel

    model = OpenAIModel()
    for name, request in [("booking", BOOKING), ("missing_components", MISSING)]:
        messages = generate(model, request)
        types = sorted({c["component"] for m in messages for c in m.get("updateComponents", {}).get("components", [])})
        print(f"{name}: {len(messages)} messages, component types used: {types}")
        print("   validation:", validate(messages) or "ok")
        print("   page:", build_page(messages, HERE / "out" / f"{name}.html"))
    print("forced unknown component:", validate(FORCED), "| page:", build_page(FORCED, HERE / "out" / "forced_unknown.html"))
    print("usage:", model.usage)


if __name__ == "__main__":
    main()
