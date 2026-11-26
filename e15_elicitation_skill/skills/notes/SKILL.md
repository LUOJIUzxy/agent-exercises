---
name: notes
description: Read, add and delete the user's personal notes through the notes MCP server. Use when the user asks to list, find, save or remove a note.
---

# Notes

The `notes` server keeps short personal notes. Each note has an `id`, a `title` and a `body`.

## Tools

| Tool | Use it to | Arguments |
|---|---|---|
| `list_notes` | See every note's id and title | none |
| `add_note` | Save a new note; returns its id | `title`, `body` |
| `delete_note` | Permanently remove one note | `note_id` |

## Finding a note

Notes are addressed by id, and users talk about them by title. Call `list_notes` first and
match the title yourself. If two titles could be the one the user means, ask which.

## Deleting a note

`delete_note` cannot be undone. When you call it, the server asks **the user** to type the
note's title. You do not see that question and you cannot answer it.

1. Find the id with `list_notes`.
2. Say which note you are about to delete, by title, then call `delete_note` with its id.
3. Read the result and report it exactly:
   - `Deleted note N.` means it is gone.
   - `Not deleted: …` means the user declined, cancelled, or typed a different title. Tell
     them it is still there and why. Do not call `delete_note` again unless they ask.

Never ask the user to tell you the title so that you can "confirm for them"; the
confirmation only counts when they type it into the prompt the server shows.

If the result is an error saying the client cannot ask for input, deleting is not possible
in this app. Say so; do not look for another way to remove the note.

## Adding a note

Use a short title the user would recognise later, and put everything else in the body.
Do not store passwords, card numbers or ID numbers in notes; say why if asked to.
