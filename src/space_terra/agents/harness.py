"""The LLM harness: one civilization's turn is a short tool-calling conversation with a local model."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from contextlib import nullcontext
from typing import Any

from ..sim.actions import perform
from ..sim.civ import Civ
from ..sim.world import World
from .prompts import observation, system_prompt
from .tools import TOOLS


def _args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw)
            return v if isinstance(v, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


class LLMAgent:
    def __init__(self, model: str, host: str | None = None, max_steps: int = 8, think: bool = False,
                 temperature: float = 0.8, num_ctx: int = 8192, timeout: float = 180.0,
                 transcript=None):
        import ollama

        self.client = ollama.AsyncClient(host=host)
        self.model = model
        self.max_steps = max_steps
        self.think = think
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.timeout = timeout
        self.transcript = transcript  # callable(dict) or None

    async def _chat(self, messages: list[dict]):
        return await asyncio.wait_for(
            self.client.chat(model=self.model, messages=messages, tools=TOOLS, think=self.think,
                             options=self.options),
            timeout=self.timeout)

    async def turn(self, world: World, civ: Civ, lock: threading.Lock | None = None) -> dict:
        lock = lock or nullcontext()
        with lock:
            messages: list[dict] = [{"role": "system", "content": system_prompt(world, civ)},
                                    {"role": "user", "content": observation(world, civ)}]
        actions: list[dict] = []
        thoughts: list[str] = []
        t0 = time.monotonic()
        nudged = False
        error = None
        try:
            for _ in range(self.max_steps):
                resp = await self._chat(messages)
                msg = resp.message
                content = (msg.content or "").strip()
                if content:
                    thoughts.append(content)
                calls = list(msg.tool_calls or [])
                messages.append({"role": "assistant", "content": msg.content or "",
                                 "tool_calls": [{"function": {"name": c.function.name,
                                                              "arguments": _args(c.function.arguments)}}
                                                for c in calls]})
                if not calls:
                    if nudged:
                        break
                    nudged = True
                    messages.append({"role": "user", "content": "Act now by calling tools, or call end_turn."})
                    continue
                done = False
                for c in calls:
                    name = c.function.name
                    if name == "end_turn":
                        done = True
                        break
                    args = _args(c.function.arguments)
                    with lock:
                        ok, result = perform(world, civ, name, args)
                    actions.append({"verb": name, "args": args, "ok": ok, "result": result})
                    messages.append({"role": "tool", "tool_name": name, "content": result})
                if done:
                    break
        except Exception as e:  # model offline, timeout, malformed response...
            error = f"{type(e).__name__}: {e}"
        record = {"year": world.year, "thoughts": thoughts, "actions": actions, "error": error,
                  "seconds": round(time.monotonic() - t0, 2)}
        if self.transcript:
            self.transcript({"civ": civ.id, "name": civ.name, "messages": messages, **record})
        return record
