from __future__ import annotations

import argparse

from .engine import RunConfig, Simulation


def parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="space-terra", description="Interstellar civilization simulator.")
    p.add_argument("--headless", action="store_true", help="run without a window, printing to the terminal")
    p.add_argument("--ticks", type=int, default=100, help="ticks to run in headless mode")
    p.add_argument("--stars", type=int, default=20, help="number of stars (5-100)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--years-per-tick", type=float, default=10.0)
    p.add_argument("--agent", choices=["llm", "mock"], default="llm")
    p.add_argument("--model", default="qwen3.5:4b")
    p.add_argument("--host", default=None, help="Ollama host, e.g. http://localhost:11434")
    p.add_argument("--concurrency", type=int, default=2, help="simultaneous LLM turns")
    p.add_argument("--decide-every", type=int, default=1, help="each civ acts every N ticks")
    p.add_argument("--autostart", action="store_true", help="skip the setup screen and begin immediately")
    p.add_argument("--think", action="store_true", help="let the model use its thinking mode (slower)")
    return p.parse_args(argv)


def config_from(args: argparse.Namespace) -> RunConfig:
    return RunConfig(n_stars=args.stars, seed=args.seed, years_per_tick=args.years_per_tick, agent=args.agent,
                     model=args.model, host=args.host, concurrency=args.concurrency,
                     decide_every=args.decide_every, think=args.think)


def main(argv=None) -> None:
    args = parse(argv)
    cfg = config_from(args)
    if args.headless:
        sim = Simulation(cfg)
        print(f"space-terra headless: {cfg.n_stars} stars, seed {cfg.seed}, agent {cfg.agent}; logging to {sim.log.dir}")
        sim.run_headless(args.ticks)
        return
    from .app import run_app

    run_app(cfg, autostart=args.autostart)
