import json

import pytest
from mcp import types

from e15_elicitation_skill.notes_server import build
from mcp_bridge import Bridge


@pytest.fixture
def notes_file(tmp_path):
    path = tmp_path / "notes.json"
    path.write_text(json.dumps({"1": {"title": "Groceries", "body": "milk"}, "2": {"title": "Ideas", "body": "x"}}))
    return path


def titles(path) -> list[str]:
    return [note["title"] for note in json.loads(path.read_text()).values()]


def connect(path, answer=None):
    """A client whose 'user' answers the title prompt with `answer` (an ElicitResult), or cannot be asked."""
    shown = []

    async def user(context, params):
        shown.append(params.message)
        return answer

    bridge = Bridge(build(path), **({"elicitation_callback": user} if answer else {}))
    bridge.shown = shown
    return bridge


def typed(title: str) -> types.ElicitResult:
    return types.ElicitResult(action="accept", content={"title": title})


def test_the_note_is_deleted_when_the_user_types_its_title(notes_file):
    client = connect(notes_file, typed("Groceries"))

    assert client.call("delete_note", {"note_id": "1"}) == "Deleted note 1."
    assert titles(notes_file) == ["Ideas"]
    assert client.shown == ['Delete note 1, "Groceries"? This cannot be undone. Type its title to confirm.']


@pytest.mark.parametrize("wrong", ["groceries", "Groceries ", "Ideas", ""])
def test_a_title_that_is_not_exactly_right_deletes_nothing(notes_file, wrong):
    client = connect(notes_file, typed(wrong))

    assert client.call("delete_note", {"note_id": "1"}).startswith("Not deleted: the title the user typed does not match")
    assert titles(notes_file) == ["Groceries", "Ideas"]


@pytest.mark.parametrize("action", ["decline", "cancel"])
def test_declining_or_cancelling_deletes_nothing(notes_file, action):
    client = connect(notes_file, types.ElicitResult(action=action))

    assert client.call("delete_note", {"note_id": "1"}) == f"Not deleted: the user chose to {action} the confirmation."
    assert titles(notes_file) == ["Groceries", "Ideas"]


def test_a_client_that_cannot_ask_the_user_cannot_delete(notes_file):
    client = connect(notes_file)

    assert client.call("delete_note", {"note_id": "1"}).startswith("error:")
    assert titles(notes_file) == ["Groceries", "Ideas"]


def test_the_model_cannot_supply_the_title_itself(notes_file):
    client = connect(notes_file, typed("something else"))
    schema = next(t for t in client.tools() if t.name == "delete_note").parameters

    result = client.call("delete_note", {"note_id": "1", "typed": {"action": "accept", "data": {"title": "Groceries"}}})

    assert list(schema["properties"]) == ["note_id"]
    assert result.startswith("Not deleted") or result.startswith("error:")
    assert titles(notes_file) == ["Groceries", "Ideas"]


def test_listing_and_adding_need_no_confirmation(notes_file):
    client = connect(notes_file)

    assert client.call("add_note", {"title": "Trip", "body": "pack"}) == "3"
    assert json.loads(client.call("list_notes", {}))[-1] == {"id": "3", "title": "Trip"}


def test_deleting_a_note_that_does_not_exist_says_so(notes_file):
    client = connect(notes_file, typed("anything"))

    assert "no note with id 9" in client.call("delete_note", {"note_id": "9"})
    assert titles(notes_file) == ["Groceries", "Ideas"]


def test_the_skill_fits_on_one_page_and_names_every_tool():
    from pathlib import Path

    skill = (Path(__file__).parent / "skills" / "notes" / "SKILL.md").read_text()

    assert skill.startswith("---\nname: notes\ndescription: ")
    assert len(skill.splitlines()) <= 60
    assert all(f"`{tool}`" in skill for tool in ("list_notes", "add_note", "delete_note"))
