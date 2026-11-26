"""Elicitation plus a skill: a notes server whose delete tool makes the user type the title.

`delete_note` takes only a note id from the model. Before the tool body runs, the server
asks the *user*, through MCP elicitation, to type the note's title. The model never sees
that question and cannot answer it; a client with no way to ask the user cannot delete at
all. The matching skill for agents is in skills/notes/SKILL.md.

    uv run python -m e15_elicitation_skill.notes_server      # real-model run, user simulated
"""

import json
from pathlib import Path
from typing import Annotated

from mcp.server.elicitation import ElicitationResult
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from pydantic import BaseModel, Field


class TypedTitle(BaseModel):
    title: str = Field(description="The exact title of the note you want to delete")


def build(path: Path) -> MCPServer:
    server = MCPServer("notes", instructions="Personal notes. Deleting a note needs the user to type its title.")

    def load() -> dict[str, dict[str, str]]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def save(notes: dict[str, dict[str, str]]) -> None:
        path.write_text(json.dumps(notes, indent=2), encoding="utf-8")

    @server.tool()
    def list_notes() -> list[dict[str, str]]:
        """List all notes with their id and title."""
        return [{"id": note_id, "title": note["title"]} for note_id, note in load().items()]

    @server.tool()
    def add_note(title: str, body: str) -> str:
        """Create a note and return its id."""
        notes = load()
        note_id = str(max((int(k) for k in notes), default=0) + 1)
        notes[note_id] = {"title": title, "body": body}
        save(notes)
        return note_id

    def ask_for_title(note_id: str) -> Elicit[TypedTitle]:
        note = load().get(note_id)
        shown = f'"{note["title"]}"' if note else "(no such note)"
        return Elicit(f"Delete note {note_id}, {shown}? This cannot be undone. Type its title to confirm.", TypedTitle)

    @server.tool()
    def delete_note(note_id: str, typed: Annotated[ElicitationResult[TypedTitle], Resolve(ask_for_title)]) -> str:
        """Permanently delete a note. The user is asked to type the note's title; the note is deleted only if it matches."""
        notes = load()
        if note_id not in notes:
            raise ToolError(f"There is no note with id {note_id}.")
        if typed.action != "accept":
            return f"Not deleted: the user chose to {typed.action} the confirmation."
        if typed.data.title != notes[note_id]["title"]:
            return "Not deleted: the title the user typed does not match the note's title."
        del notes[note_id]
        save(notes)
        return f"Deleted note {note_id}."

    return server


def main() -> None:
    import tempfile

    from mcp import types

    from harness import OpenAIModel, run
    from mcp_bridge import Bridge

    for typed in ["Groceries", "groceries list"]:
        path = Path(tempfile.mkdtemp()) / "notes.json"
        path.write_text(json.dumps({"1": {"title": "Groceries", "body": "milk"}, "2": {"title": "Ideas", "body": "x"}}))
        shown = []

        async def user(context, params, typed=typed):  # stands in for the person at the keyboard
            shown.append(params.message)
            return types.ElicitResult(action="accept", content={"title": typed})

        bridge = Bridge(build(path), elicitation_callback=user)
        model = OpenAIModel()
        answer = run(model, [{"role": "user", "content": "Please delete my groceries note."}], bridge.tools())
        print(f"user typed {typed!r}")
        print("  the user was shown:", shown)
        print("  notes left:", [n["title"] for n in json.loads(path.read_text()).values()])
        print("  copilot said:", answer.replace("\n", " ")[:160])
        bridge.close()


if __name__ == "__main__":
    main()
