"""Desktop window: pywebview hosts the Three.js view; Python exposes the sim through js_api."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from . import snapshot
from .engine import RunConfig, Simulation, list_runs, load_replay

WEB = Path(__file__).parent / "web"


class Api:
    """Everything here is callable from JavaScript as window.pywebview.api.<name>()."""

    def __init__(self, defaults: RunConfig, autostart: bool = False, replay: str | None = None):
        self._defaults = defaults
        self._autostart = autostart
        self._replay = replay
        self._sim: Simulation | None = None

    # --- setup ---------------------------------------------------------------------
    def defaults(self) -> dict:
        d = asdict(self._defaults)
        d["models"] = self._models()
        from .agents.backends import cached_mlx_models

        d["mlx_models"] = cached_mlx_models()
        d["autostart"], self._autostart = self._autostart, False
        d["replay"], self._replay = self._replay, None
        d["runs"] = list_runs(self._defaults.runs_dir)
        import os

        d["frame_every"] = 5000 if os.environ.get("SPACE_TERRA_FRAME") else 0
        return d

    def _models(self) -> list[str]:
        try:
            import ollama

            client = ollama.Client(host=self._defaults.host)
            return [m.model for m in client.list().models]
        except Exception:
            return []

    def start(self, cfg: dict) -> dict:
        if self._sim:
            self._sim.stop()
        base = asdict(self._defaults)
        base.update({k: v for k, v in cfg.items() if k in base})
        base["seed"] = int(base["seed"]) if base.get("seed") not in (None, "") else None
        rc = RunConfig(**base)
        self._sim = Simulation(rc)
        self._sim.start(paused=False)
        with self._sim.lock:
            data = snapshot.static(self._sim.world)
        data["seed"] = rc.seed
        data["run_dir"] = str(self._sim.log.dir) if self._sim.log else None
        return data

    def start_replay(self, run_dir: str) -> dict:
        if self._sim:
            self._sim.stop()
        cfg, ticks = load_replay(run_dir)
        self._sim = Simulation(cfg, persist=False, replay=ticks)
        self._sim.start(paused=False)
        with self._sim.lock:
            data = snapshot.static(self._sim.world)
        data["seed"] = cfg.seed
        data["run_dir"] = run_dir
        return data

    def summarize(self, cid: int) -> dict | None:
        """A few sentences on what a civilization has been doing lately, written by the model when there is one."""
        from .agents import summary
        from .engine import make_backend

        sim = self._sim
        if not sim:
            return None
        with sim.lock:
            civ = sim.world.civs.get(int(cid))
            if civ is None:
                return None
            year = sim.world.year
            record = summary.recent_record(sim.world, civ)
            plain = summary.plain_summary(sim.world, civ)
        cfg = sim.cfg
        if cfg.agent != "llm" or not civ.turn_history:
            return {"text": plain, "year": year, "source": "records"}
        try:
            # the main model: it waits at most for the call in progress, and keeps the facts straighter than the 2B
            text = summary.summarize(record, make_backend(cfg))
            return {"text": text or plain, "year": year, "source": "model" if text else "records"}
        except Exception as e:  # model unavailable: fall back to the plain account
            return {"text": plain, "year": year, "source": "records", "error": f"{type(e).__name__}: {e}"}

    def set_replay_speed(self, ticks_per_second: float) -> None:
        if self._sim:
            self._sim.replay_speed = max(0.25, min(1000.0, float(ticks_per_second)))

    def stop(self) -> None:
        if self._sim:
            self._sim.stop()
            self._sim = None

    # --- views ---------------------------------------------------------------------
    def snapshot(self, since_event: int = 0) -> dict | None:
        if not self._sim:
            return None
        with self._sim.lock:
            return snapshot.dynamic(self._sim, int(since_event))

    def star(self, sid: int) -> dict | None:
        if not self._sim:
            return None
        with self._sim.lock:
            return snapshot.star_detail(self._sim.world, int(sid))

    def flight(self, oid: int) -> dict | None:
        if not self._sim:
            return None
        with self._sim.lock:
            return snapshot.flight_detail(self._sim.world, int(oid))

    def emission(self, eid: int) -> dict | None:
        if not self._sim:
            return None
        with self._sim.lock:
            return snapshot.emission_detail(self._sim.world, int(eid))

    def save_frame(self, data_url: str, hud_text: str = "") -> None:
        """Debug aid: write the current WebGL frame (and HUD text) to $SPACE_TERRA_FRAME."""
        import base64
        import os

        path = os.environ.get("SPACE_TERRA_FRAME")
        if path and data_url.startswith("data:image/png;base64,"):
            Path(path).write_bytes(base64.b64decode(data_url.split(",", 1)[1]))
            Path(path).with_suffix(".txt").write_text(hud_text)

    def log(self, message: str) -> None:
        """JavaScript errors are forwarded here so they show up in the terminal."""
        print(f"[ui] {message}", flush=True)

    # --- controls ------------------------------------------------------------------
    def pause(self) -> None:
        if self._sim:
            self._sim.pause()

    def resume(self) -> None:
        if self._sim:
            self._sim.resume()

    def step(self) -> None:
        if self._sim:
            self._sim.step()

    def set_years_per_tick(self, years: float) -> None:
        if self._sim:
            self._sim.set_years_per_tick(years)


def run_app(defaults: RunConfig, autostart: bool = False, replay: str | None = None) -> None:
    import webview

    api = Api(defaults, autostart, replay)
    window = webview.create_window("space-terra", str(WEB / "index.html"), js_api=api, width=1440, height=900,
                                   min_size=(960, 600), background_color="#000000")
    try:
        webview.start(http_server=True, debug=False)
    finally:
        api.stop()
    return window
