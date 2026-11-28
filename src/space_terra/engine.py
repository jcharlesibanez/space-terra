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
    backend: str = "mlx"  # mlx (in-process) | ollama
    model: str = "qwen3.5:4b"  # Ollama model name
    mlx_model: str = "mlx-community/Qwen3.5-4B-4bit"  # Hugging Face repo
    # smaller model for routine turns (MLX only); the main model handles first turns and turns with big news
    routine_model: str | None = "mlx-community/Qwen3.5-2B-4bit"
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

    def after_tick(self, world: World, tick: int, years: float, actions: list, turns: dict) -> None:
        for ev in world.events[self._events_written:]:
            self._append("events.jsonl", ev.to_dict())
        self._events_written = len(world.events)
        # enough to rebuild the run exactly: the sim is deterministic given the seed and every action in order
        self._append("replay.jsonl", {"tick": tick, "years": years, "actions": actions, "turns": turns})


def load_replay(run_dir: str | Path) -> tuple[RunConfig, list[dict]]:
    d = Path(run_dir)
    raw = json.loads((d / "config.json").read_text())
    cfg = RunConfig(**{k: v for k, v in raw.items() if k in RunConfig.__dataclass_fields__})
    ticks = []
    with open(d / "replay.jsonl") as f:
        for line in f:
            if line.strip():
                ticks.append(json.loads(line))
    return cfg, ticks


def list_runs(runs_dir: str | Path = "runs") -> list[dict]:
    out = []
    for d in sorted(Path(runs_dir).glob("*/replay.jsonl"), reverse=True):
        try:
            cfg = json.loads((d.parent / "config.json").read_text())
            with open(d, "rb") as f:
                n = sum(1 for _ in f)
            if not n:
                continue
            last = json.loads(d.read_text().splitlines()[-1])
            out.append({"dir": str(d.parent), "name": d.parent.name, "ticks": n, "stars": cfg.get("n_stars"),
                        "agent": cfg.get("agent"), "years": round((last.get("tick", 0) + 1) * last.get("years", 10))})
        except (OSError, ValueError):
            continue
    return out


_BACKENDS: dict[tuple, object] = {}


def make_backend(cfg: RunConfig, model: str | None = None):
    """Backends are kept for the life of the process so a new run does not reload the model."""
    model = model or (cfg.mlx_model if cfg.backend == "mlx" else cfg.model)
    key = (cfg.backend, model, cfg.host, cfg.think)
    if key not in _BACKENDS:
        from .agents import backends as B

        if cfg.backend == "mlx":
            keep = {cfg.mlx_model, cfg.routine_model}
            for k in [k for k in _BACKENDS if k[0] == "mlx" and k[1] not in keep]:  # free models no longer used
                del _BACKENDS[k]
            _BACKENDS[key] = B.MLXBackend(model, think=cfg.think)
        else:
            _BACKENDS[key] = B.OllamaBackend(model, host=cfg.host, think=cfg.think)
    return _BACKENDS[key]


def make_agent(cfg: RunConfig, transcript=None):
    if cfg.agent == "mock":
        from .agents.mock import MockAgent

        return MockAgent(cfg.seed)
    from .agents.harness import LLMAgent

    routine = None
    if cfg.backend == "mlx" and cfg.routine_model and cfg.routine_model != cfg.mlx_model:
        routine = make_backend(cfg, cfg.routine_model)
    return LLMAgent(make_backend(cfg), routine_backend=routine, max_steps=cfg.max_steps, transcript=transcript)


class Simulation:
    def __init__(self, cfg: RunConfig, persist: bool = True, replay: list[dict] | None = None):
        self.cfg = cfg
        self.world = World(WorldConfig(cfg.n_stars, cfg.seed, cfg.mix, cfg.years_per_tick))
        self.lock = threading.RLock()
        self.replay = replay  # recorded ticks to play back instead of asking minds
        self.replay_speed = 4.0  # ticks per second during playback
        self.divergences = 0  # recorded actions whose outcome differed on replay (rules changed since recording)
        self.log = RunLog(cfg) if persist and replay is None else None
        self.agent = None if replay is not None else make_agent(cfg, self.log.transcript if self.log else None)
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
        if self.replay is not None:
            return await self._replay_tick()
        t0 = time.monotonic()
        w = self.world
        with self.lock:
            every = max(1, self.cfg.decide_every)
            civs = [c for c in w.living_civs() if (w.tick + c.id) % every == 0]
        sem = asyncio.Semaphore(max(1, self.cfg.concurrency))
        self.phase = "thinking"
        turns: dict[int, dict] = {}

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
                    turns[civ.id] = {k: v for k, v in rec.items() if k != "news"}

        await asyncio.gather(*(one(c) for c in civs))
        self.phase = "advancing"
        with self.lock:
            tick, years, actions = w.tick, w.cfg.years_per_tick, list(w.action_log)
            w.action_log.clear()
            w.advance()
            if self.log:
                self.log.after_tick(w, tick, years, actions, turns)
        self.phase = "idle"
        self.last_tick_seconds = time.monotonic() - t0
        if self.on_tick:
            self.on_tick(w)

    async def _replay_tick(self) -> None:
        from .sim.actions import _perform

        w = self.world
        if w.tick >= len(self.replay):
            self.paused = True
            self.phase = "ended"
            await asyncio.sleep(0.1)
            return
        t0 = time.monotonic()
        rec = self.replay[w.tick]
        with self.lock:
            for cid, verb, args, ok in rec["actions"]:
                civ = w.civs.get(cid)
                if civ is None or _perform(w, civ, verb, args)[0] != ok:
                    self.divergences += 1
            for cid, turn in rec["turns"].items():
                civ = w.civs.get(int(cid))
                if civ is None:
                    continue
                turn = dict(turn, news=list(civ.inbox))
                civ.last_turn = turn
                civ.inbox.clear()
                civ.turn_history.append(turn)
                del civ.turn_history[:-12]
            w.cfg.years_per_tick = rec["years"]
            w.advance()
        self.phase = "idle"
        self.last_tick_seconds = time.monotonic() - t0
        await asyncio.sleep(max(0.0, 1.0 / max(0.1, self.replay_speed) - self.last_tick_seconds))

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
