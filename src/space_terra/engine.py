"""Runs the simulation: each tick every awake civ takes an LLM turn, then the world advances."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from .sim.world import World, WorldConfig


@dataclass
class RunConfig:
    n_stars: int = 20
    seed: int | None = None
    mix: dict[str, float] = field(default_factory=lambda: {"sapient": 0.15, "primitive": 0.3, "none": 0.55})
    years_per_tick: float = 10.0
    agent: str = "llm"  # llm | mock
    model: str = "qwen3.5:4b"
    host: str | None = None
    concurrency: int = 2
    max_steps: int = 8
    think: bool = False
    decide_every: int = 1  # each civ takes a turn every N ticks (staggered)
    runs_dir: str = "runs"

    def __post_init__(self):
        self.n_stars = max(5, min(100, int(self.n_stars)))
        if self.seed is None:
            self.seed = int(time.time()) % 1_000_000


class RunLog:
    """Writes a run to runs/<timestamp>/: config, events, LLM transcripts, periodic snapshots."""

    def __init__(self, cfg: RunConfig):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = Path(cfg.runs_dir) / f"{stamp}-seed{cfg.seed}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        self._events_written = 0
        self._lock = threading.Lock()

    def _append(self, name: str, obj: dict) -> None:
        with self._lock, open(self.dir / name, "a") as f:
            f.write(json.dumps(obj, default=str) + "\n")

    def transcript(self, record: dict) -> None:
        self._append("transcript.jsonl", record)

    def after_tick(self, world: World, snapshot: dict | None) -> None:
        for ev in world.events[self._events_written:]:
            self._append("events.jsonl", ev.to_dict())
        self._events_written = len(world.events)
        if snapshot is not None:
            (self.dir / "latest_snapshot.json").write_text(json.dumps(snapshot, default=str))


def make_agent(cfg: RunConfig, transcript=None):
    if cfg.agent == "mock":
        from .agents.mock import MockAgent

        return MockAgent(cfg.seed)
    from .agents.harness import LLMAgent

    return LLMAgent(cfg.model, host=cfg.host, max_steps=cfg.max_steps, think=cfg.think, transcript=transcript)


class Simulation:
    def __init__(self, cfg: RunConfig, persist: bool = True):
        self.cfg = cfg
        self.world = World(WorldConfig(cfg.n_stars, cfg.seed, cfg.mix, cfg.years_per_tick))
        self.lock = threading.RLock()
        self.log = RunLog(cfg) if persist else None
        self.agent = make_agent(cfg, self.log.transcript if self.log else None)
        self.paused = False
        self.steps_requested = 0
        self.stopped = False
        self.thinking: set[int] = set()
        self.last_tick_seconds = 0.0
        self.phase = "idle"  # idle | thinking | advancing
        self.error: str | None = None
        self._thread: threading.Thread | None = None
        self.on_tick = None  # optional callback(world)

    # --- controls (thread-safe enough: simple flags) ------------------------------
    def start(self, paused: bool = False) -> None:
        self.paused = paused
        self._thread = threading.Thread(target=lambda: asyncio.run(self._loop()), daemon=True, name="sim")
        self._thread.start()

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False

    def step(self) -> None:
        self.steps_requested += 1

    def stop(self) -> None:
        self.stopped = True

    def set_years_per_tick(self, years: float) -> None:
        self.world.cfg.years_per_tick = max(1.0, min(1000.0, float(years)))

    # --- loop ----------------------------------------------------------------------
    async def _loop(self) -> None:
        while not self.stopped:
            if self.paused and self.steps_requested <= 0:
                await asyncio.sleep(0.1)
                continue
            if self.steps_requested > 0:
                self.steps_requested -= 1
            try:
                await self.run_tick()
            except Exception as e:  # keep the window alive; surface the error
                import traceback

                self.error = traceback.format_exc()
                self.paused = True
                print(self.error)

    async def run_tick(self) -> None:
        t0 = time.monotonic()
        w = self.world
        with self.lock:
            every = max(1, self.cfg.decide_every)
            civs = [c for c in w.living_civs() if (w.tick + c.id) % every == 0]
        sem = asyncio.Semaphore(max(1, self.cfg.concurrency))
        self.phase = "thinking"

        async def one(civ):
            async with sem:
                if self.stopped:
                    return
                self.thinking.add(civ.id)
                try:
                    rec = await self.agent.turn(w, civ, self.lock)
                finally:
                    self.thinking.discard(civ.id)
                with self.lock:
                    rec["news"] = list(civ.inbox)
                    civ.last_turn = rec
                    civ.inbox.clear()
                    civ.turn_history.append(rec)
                    del civ.turn_history[:-12]

        await asyncio.gather(*(one(c) for c in civs))
        self.phase = "advancing"
        with self.lock:
            w.advance()
            if self.log:
                self.log.after_tick(w, None)
        self.phase = "idle"
        self.last_tick_seconds = time.monotonic() - t0
        if self.on_tick:
            self.on_tick(w)

    def run_headless(self, ticks: int, verbose: bool = True) -> None:
        async def go():
            for _ in range(ticks):
                await self.run_tick()
                if verbose:
                    self._print_tick()

        asyncio.run(go())

    def _print_tick(self) -> None:
        w = self.world
        new = [e for e in w.events if e.tick == w.tick - 1 and e.major]
        civs = w.living_civs()
        print(f"year {w.year:>7.0f}  tick {w.tick:>4}  civs {len(civs):>3}  flights "
              f"{sum(o.status == 'inflight' for o in w.objects.values()):>3}  signals {len(w.emissions):>3}  "
              f"({self.last_tick_seconds:.1f}s)")
        for e in new:
            print(f"    * {e.text}")
