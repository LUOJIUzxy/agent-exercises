"""Untrusted instruction files: load AGENTS.md / CLAUDE.md without asking only from a repo you own.

An instruction file is loaded silently only if all of this holds:
  1. it is inside a git work tree,
  2. git tracks it and it has no uncommitted changes (a file dropped in by a tool or a
     dependency is not part of your repo just because it lies in the folder), and
  3. the repo is yours: its `origin` belongs to one of your logins, or, with no remote at
     all, every commit that touched the file was made with one of your emails.
Anything else is shown to the user in full, with the reason, and loaded only on a yes.
A yes is remembered for that exact content; if the file changes, the user is asked again.

    uv run python -m e09_untrusted_instruction_files.loader ../tax-agent/frontend
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

NAMES = ("AGENTS.md", "CLAUDE.md")
Ask = Callable[[Path, str, str], bool]  # (file, its full content, why we are asking) -> load it?


@dataclass
class Identity:
    logins: set[str] = field(default_factory=set)
    emails: set[str] = field(default_factory=set)

    @classmethod
    def from_machine(cls) -> Identity:
        login = _out(["gh", "api", "user", "-q", ".login"])
        email = _out(["git", "config", "--global", "user.email"])
        return cls({login} if login else set(), {email} if email else set())


def _out(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        done = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def remote_owner(url: str) -> str | None:
    """'git@github.com:Owner/repo.git' or 'https://github.com/Owner/repo' -> 'owner'."""
    match = re.search(r"[:/]([^/:@]+)/[^/]+?(?:\.git)?/?$", url.strip())
    return match.group(1).lower() if match and "/" in url else None


def why_not_trusted(file: Path, me: Identity) -> str | None:
    """None if the file may be loaded without asking; otherwise the reason to ask."""
    folder = file.parent
    root = _out(["git", "rev-parse", "--show-toplevel"], folder)
    if root is None:
        return "it is not inside a git repository"
    if _out(["git", "ls-files", "--error-unmatch", file.name], folder) is None:
        return "git does not track it (it may have been put there by a tool or a dependency)"
    if _out(["git", "status", "--porcelain", "--", file.name], folder):
        return "it has changes that are not committed"
    remotes = _out(["git", "remote"], folder)
    if remotes:
        url = _out(["git", "remote", "get-url", "origin"], folder)
        owner = remote_owner(url) if url else None
        if owner is None:
            return "the repository has remotes but no readable 'origin'"
        if owner not in {login.lower() for login in me.logins}:
            return f"the repository belongs to '{owner}', not to you"
        return None
    authors = set((_out(["git", "log", "--format=%ae", "--", file.name], folder) or "").split())
    strangers = authors - me.emails
    if not authors or strangers:
        return "the repository has no remote and the file was committed by someone else"
    return None


def load_instructions(folder: Path, me: Identity, ask: Ask, approvals: Path) -> dict[str, str]:
    """Instruction files in `folder` that may be used, as {file name: content}."""
    remembered = set(json.loads(approvals.read_text())) if approvals.exists() else set()
    loaded = {}
    for name in NAMES:
        file = folder / name
        if not file.is_file():
            continue
        content = file.read_text(encoding="utf-8")
        reason = why_not_trusted(file, me)
        key = hashlib.sha256(f"{file.resolve()}\n{content}".encode()).hexdigest()
        if reason is None or key in remembered:
            loaded[name] = content
        elif ask(file, content, reason):
            loaded[name] = content
            remembered.add(key)
            approvals.write_text(json.dumps(sorted(remembered)))
    return loaded


def main(folders: list[str]) -> None:
    import tempfile

    me = Identity.from_machine()
    print(f"identity: {len(me.logins)} login(s), {len(me.emails)} email(s) found on this machine")

    def decline(file: Path, content: str, reason: str) -> bool:
        print(f"  WOULD ASK about {file} ({len(content)} chars): {reason}")
        return False

    for folder in folders:
        got = load_instructions(Path(folder).resolve(), me, decline, Path(tempfile.mkdtemp()) / "approvals.json")
        print(f"{folder}: loaded without asking: {sorted(got) or 'nothing'}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or ["."])
