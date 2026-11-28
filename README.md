# space-terra

An interstellar civilization simulator. A volume of 5–100 stars: some host thinking species, some simple life, most are barren. Each civilization is run by a local LLM (via [Ollama](https://ollama.com)) through a tool-calling harness. Civilizations farm, mine, build, listen, transmit signals and launch probes or arks, or choose not to. Nothing travels faster than light, and everything a civ learns about another star arrives light-delayed.

## Run

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/). Minds run on a local LLM, by default in-process with
[MLX](https://github.com/ml-explore/mlx) on Apple silicon (`mlx-community/Qwen3.5-4B-4bit`, ~3 GB, downloaded from
Hugging Face on first use). [Ollama](https://ollama.com) also works.

```sh
uv run space-terra                       # opens the window; pick stars, life mix and minds, then Begin
uv run space-terra --backend ollama      # use a running Ollama server instead (default model qwen3.5:4b)
uv run space-terra --agent mock          # scripted civs, no LLM needed
uv run space-terra --headless --agent mock --ticks 200 --stars 40 --seed 5
```

Useful flags: `--stars N`, `--seed N`, `--years-per-tick Y`, `--backend mlx|ollama`, `--mlx-model REPO`,
`--routine-model REPO`, `--replay RUN_DIR`, `--model NAME` (Ollama), `--host URL`, `--concurrency N`, `--decide-every N` (each civ acts every N ticks), `--think`,
`--autostart`. See `uv run space-terra --help`.

In the window, the **IN SPACE** tab next to the record lists every signal and object in transit. Click one (or a
craft or beam front in the view) to see its message or inscription, cargo, passengers, route, and who has heard it.

The top-right feed shows the latest major events (click one to jump to its star). In a civilization's panel,
**Summarize recent history** asks the model for a few sentences on what that civ has been doing lately, written from its
recorded deeds, failures and plans; scripted runs get a plain account from the records instead.

Each run is logged to `runs/<timestamp>-seed<N>/`: `config.json`, `events.jsonl`, `transcript.jsonl` (full LLM
conversations) and `replay.jsonl`.

### Replay

Every run is recorded, so you can let one run unattended (in the window, or `--headless` overnight) and watch it later
at any speed. Pick it under "Or watch a recorded run" on the setup screen, or:

```sh
uv run space-terra --replay runs/20261128-0100-seed5
```

The recording holds each civilization's actions in order; since the rules are deterministic, the replay rebuilds the
whole world from the seed, so every panel works as it did live. If the rules change after recording, the status line
says how many actions played out differently.

### Two models

With MLX, routine turns use a smaller model (`mlx-community/Qwen3.5-2B-4bit`, capped at 3 model calls). The main model
takes each civilization's first turn and any turn where something big reached it: a signal, an arrival, an impact, a
probe report, a detection, or settlers joining. Each civ's detail panel shows which model decided. Turn it off with
`--routine-model ''`. Both models together use about 3.5–4 GiB.

### Speed and memory

The rules and tool definitions are the same for every civilization, so the MLX backend computes them once and keeps a
snapshot of the model state; each turn starts from that snapshot, and each step within a turn continues from the
previous step's state. About 85–90% of prompt tokens are reused rather than recomputed. Measured on a 16 GB M5
running qwen3.5-4B: the MLX backend peaks around 3.3 GiB and stays flat, while Ollama's server grew to ~9 GiB over a
few turns as its prompt cache accumulated. Turn speed is similar on both (≈7–8 s per action).

## How it works

- `sim/` — the rules. Five materials, learning curves, logistic population, relativistic rockets and impacts, inverse-square radiation, probes that report home, biospheres that grow complex and sometimes awaken.
- `agents/` — `harness.py` runs one civ's turn as a short tool-calling chat (`tools.py` defines the verbs, `prompts.py` writes the shared rules and the per-turn observation); `backends.py` holds the MLX and Ollama backends. `mock.py` is a scripted stand-in.
- `engine.py` — the tick loop: every awake civ takes a turn, then the world advances.
- `app.py` + `web/` — a pywebview window with a Three.js view (black/red), a civilization list, an event record and star detail panels.

## Tests

```sh
uv run pytest
```

## License

Copyright (C) 2026 Jonathan Ibanez

Licensed under the GNU Affero General Public License v3.0 or later. See [LICENSE](LICENSE).
