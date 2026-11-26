"""Use an MCP server's tools from the synchronous agent loop in harness.py.

The MCP client is async. Bridge keeps one event loop on a background thread, holds the
client connection open there, and exposes each MCP tool as a harness Tool.
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

from mcp import Client

from harness import Tool


def result_text(result: Any) -> str:
    """A tool result as one string: structured data as JSON, otherwise its text blocks."""
    text = "\n".join(getattr(block, "text", str(block)) for block in result.content)
    if result.is_error:
        return f"error: {text}"
    structured = result.structured_content
    if structured is None:
        return text
    value = structured["result"] if set(structured) == {"result"} else structured
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


class Bridge:
    def __init__(self, server: Any, **client_options: Any) -> None:
        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True).start()
        self._ready = threading.Event()
        self._failure: BaseException | None = None
        # The connection is opened and closed inside one task, as the client requires.
        self._session = asyncio.run_coroutine_threadsafe(self._hold_open(server, client_options), self._loop)
        self._ready.wait(timeout=60)
        if self._failure:
            raise self._failure

    async def _hold_open(self, server: Any, options: dict[str, Any]) -> None:
        self._stop = asyncio.Event()
        try:
            async with Client(server, **options) as client:
                self.client = client
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:
            self._failure = exc
            self._ready.set()

    def _do(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout=120)

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            return result_text(self._do(self.client.call_tool(name, arguments)))
        except Exception as exc:  # protocol errors reach the model as text, like tool errors
            return f"error: {type(exc).__name__}: {exc}"

    def tools(self, prefix: str = "") -> list[Tool]:
        listed = self._do(self.client.list_tools()).tools
        return [
            Tool(prefix + t.name, t.description or "", t.input_schema, lambda _name=t.name, **args: self.call(_name, args))
            for t in listed
        ]

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._stop.set)
        self._session.result(timeout=30)
        self._loop.call_soon_threadsafe(self._loop.stop)
