# space-terra

An interstellar civilization simulator. A volume of 5–100 stars: some host thinking species, some simple life, most are barren. Each civilization is run by a local LLM (via [Ollama](https://ollama.com)) through a tool-calling harness. Civilizations farm, mine, build, listen, transmit signals and launch probes or arks, or choose not to. Nothing travels faster than light, and everything a civ learns about another star arrives light-delayed.

## Run

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), and Ollama with a tool-capable model pulled (default `qwen3.5:4b`).

```sh
ollama pull qwen3.5:4b
uv run space-terra                 # opens the window; pick stars, life mix, model, then Begin
uv run space-terra --agent mock    # scripted civs, no LLM needed
uv run space-terra --headless --agent mock --ticks 200 --stars 40 --seed 5
```

Useful flags: `--stars N`, `--seed N`, `--years-per-tick Y`, `--model NAME`, `--host URL`, `--concurrency N` (parallel LLM turns), `--decide-every N` (each civ acts every N ticks), `--think`, `--autostart`. See `uv run space-terra --help`.

Each run is logged to `runs/<timestamp>-seed<N>/`: `config.json`, `events.jsonl`, and `transcript.jsonl` (full LLM conversations).

## How it works

- `sim/` — the rules. Five materials, learning curves, logistic population, relativistic rockets and impacts, inverse-square radiation, probes that report home, biospheres that grow complex and sometimes awaken.
- `agents/` — `harness.py` runs one civ's turn as a short tool-calling chat (`tools.py` defines the verbs, `prompts.py` writes the rules and the per-turn observation). `mock.py` is a scripted stand-in.
- `engine.py` — the tick loop: every awake civ takes a turn, then the world advances.
- `app.py` + `web/` — a pywebview window with a Three.js view (black/red), a civilization list, an event record and star detail panels.

## Tests

```sh
uv run pytest
```
