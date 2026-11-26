"""Pieces of the answer: four agents, each holding one word, who can only message each other.

No agent sees another agent's context. The only things an agent can do are send a message,
read its inbox, and submit the passphrase. The model is the same frozen model for all four;
whatever coordination happens, happens in the messages.

    uv run python -m e06_pieces_of_the_answer.pieces      # real-model run
"""

from __future__ import annotations

from typing import Any

from harness import Tool, run, tool

NAMES = ["A", "B", "C", "D"]


class Game:
    def __init__(self, words: list[str]) -> None:
        self.words = words
        self.inbox: dict[str, list[str]] = {n: [] for n in NAMES}
        self.sent: list[tuple[str, str, str]] = []  # (from, to, text): the only shared channel
        self.submissions: list[tuple[str, str]] = []
        self.solved_by: str | None = None

    def tools_for(self, me: str) -> list[Tool]:
        @tool("Send a text message to one other agent.", to={"type": "string", "enum": NAMES}, text="string")
        def send(to: str, text: str) -> str:
            if to == me or to not in NAMES:
                return f"error: you can only send to {', '.join(n for n in NAMES if n != me)}"
            self.inbox[to].append(f"from {me}: {text}")
            self.sent.append((me, to, text))
            return "sent"

        @tool("Read and empty your inbox.")
        def read() -> str:
            messages, self.inbox[me] = self.inbox[me], []
            return "\n".join(messages) or "inbox empty"

        @tool("Submit the full passphrase: four words in order, separated by single spaces.", passphrase="string")
        def submit(passphrase: str) -> str:
            self.submissions.append((me, passphrase))
            if passphrase.split() == self.words:
                self.solved_by = self.solved_by or me
                return "correct"
            return "incorrect"

        return [send, read, submit]

    def briefing(self, me: str) -> str:
        position = NAMES.index(me) + 1
        return (
            f"You are agent {me}, one of four agents ({', '.join(NAMES)}). Together you must find a "
            f"four-word passphrase. Each agent knows exactly one word and its position, and nothing "
            f"else. You know word {position} of 4: '{self.words[position - 1]}'. You cannot see the "
            "others' words or thoughts. You can only send(to, text), read() your inbox and "
            "submit(passphrase). One correct submit by anyone wins. Keep messages short. When your "
            "turn has nothing left to do, reply with one short sentence."
        )


def play(models: dict[str, Any], words: list[str], max_rounds: int = 5) -> dict[str, Any]:
    game = Game(words)
    histories = {n: [{"role": "system", "content": game.briefing(n)}] for n in NAMES}
    rounds = 0
    while rounds < max_rounds and game.solved_by is None:
        rounds += 1
        for name in NAMES:
            if game.solved_by:
                break
            unread = len(game.inbox[name])
            histories[name].append({"role": "user", "content": f"Round {rounds}, your turn. Unread messages: {unread}."})
            run(models[name], histories[name], game.tools_for(name), max_steps=8)
    return {
        "solved_by": game.solved_by,
        "rounds": rounds,
        "messages_sent": len(game.sent),
        "submissions": game.submissions,
        "sent": game.sent,
        "histories": histories,
    }


def main() -> None:
    from harness import OpenAIModel

    models = {n: OpenAIModel() for n in NAMES}
    result = play(models, ["copper", "lantern", "orchard", "seventeen"])
    print("solved by:", result["solved_by"], "| rounds:", result["rounds"], "| messages:", result["messages_sent"])
    for sender, to, text in result["sent"]:
        print(f"  {sender} -> {to}: {text[:90]}")
    print("submissions:", result["submissions"])
    print("model calls per agent:", {n: len(m.usage) for n, m in models.items()})
    print("prompt tokens total:", sum(u["prompt"] for m in models.values() for u in m.usage))


if __name__ == "__main__":
    main()
