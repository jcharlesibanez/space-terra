"""The LLM harness: one civilization's turn is a short tool-calling conversation with a local model."""

from __future__ import annotations

import json
import threading
import time
from contextlib import nullcontext
from typing import Any

from ..sim.actions import perform
from ..sim.civ import Civ
from ..sim.world import World
from .prompts import SYSTEM_PROMPT, observation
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


# news that deserves the main model's full attention
IMPORTANT_NEWS = ("Structured signal", "arrived and slowed", "struck our world", "Telemetry received",
                  "artificial radiation detected", "joined us")


def is_important(civ: Civ) -> bool:
    return not civ.turn_history or any(k in item for item in civ.inbox for k in IMPORTANT_NEWS)


class LLMAgent:
    def __init__(self, backend, routine_backend=None, max_steps: int = 8, routine_steps: int = 3, transcript=None):
        self.main_backend = backend
        self.routine_backend = routine_backend
        self.backend = backend
        self.max_steps = max_steps
        self.routine_steps = routine_steps  # routine turns are a quick check-in on the small model
        self.transcript = transcript  # callable(dict) or None

    async def turn(self, world: World, civ: Civ, lock: threading.Lock | None = None) -> dict:
        lock = lock or nullcontext()
        with lock:
            important = is_important(civ)
            # the system prompt is the same for every civ and every turn, so its computed state is reusable
            messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": observation(world, civ)}]
        actions: list[dict] = []
        thoughts: list[str] = []
        t0 = time.monotonic()
        nudged = False
        error = None
        backend = self.main_backend if important or self.routine_backend is None else self.routine_backend
        model = getattr(backend, "model_id", getattr(backend, "model", "?"))
        session = backend.session()
        try:
            for _ in range(self.max_steps if backend is self.main_backend else self.routine_steps):
                content, calls = await backend.chat(messages, TOOLS, session)
                content = (content or "").strip()
                if content:
                    thoughts.append(content)
                calls = [{"name": c["name"], "arguments": _args(c["arguments"])} for c in calls]
                messages.append({"role": "assistant", "content": content, "tool_calls": calls})
                if not calls:
                    if nudged:
                        break
                    nudged = True
                    messages.append({"role": "user", "content": "Act now by calling tools, or call end_turn."})
                    continue
                done = False
                for c in calls:
                    if c["name"] == "end_turn":
                        done = True
                        break
                    with lock:
                        ok, result = perform(world, civ, c["name"], c["arguments"])
                    actions.append({"verb": c["name"], "args": c["arguments"], "ok": ok, "result": result})
                    messages.append({"role": "tool", "name": c["name"], "content": result})
                if done:
                    break
        except Exception as e:  # model offline, timeout, malformed response...
            error = f"{type(e).__name__}: {e}"
        record = {"year": world.year, "model": str(model).split("/")[-1], "routine": backend is not self.main_backend,
                  "thoughts": thoughts, "actions": actions, "error": error,
                  "seconds": round(time.monotonic() - t0, 2)}
        if self.transcript:
            self.transcript({"civ": civ.id, "name": civ.name, "messages": messages, **record})
        return record
