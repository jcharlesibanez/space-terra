"""Model backends for the harness. Each turns a chat (neutral message format) into (text, tool calls).

Neutral messages: {"role": "system"|"user", "content"}, {"role": "assistant", "content", "tool_calls": [{"name",
"arguments"}]}, {"role": "tool", "name", "content"}.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_MLX_MODEL = "mlx-community/Qwen3.5-4B-4bit"


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str, host: str | None = None, think: bool = False, temperature: float = 0.8,
                 num_ctx: int = 8192, timeout: float = 180.0):
        import ollama

        self.client = ollama.AsyncClient(host=host)
        self.host = host
        self.model = model
        self.think = think
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        self.timeout = timeout

    def session(self):
        return None

    @staticmethod
    def _wire(m: dict) -> dict:
        if m["role"] == "tool":
            return {"role": "tool", "tool_name": m["name"], "content": m["content"]}
        if m["role"] == "assistant":
            return {"role": "assistant", "content": m["content"],
                    "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]}
        return m

    async def chat(self, messages: list[dict], tools: list[dict], session=None) -> tuple[str, list[dict]]:
        resp = await asyncio.wait_for(
            self.client.chat(model=self.model, messages=[self._wire(m) for m in messages], tools=tools,
                             think=self.think, options=self.options),
            timeout=self.timeout)
        msg = resp.message
        calls = [{"name": c.function.name, "arguments": c.function.arguments} for c in (msg.tool_calls or [])]
        return msg.content or "", calls

    def complete(self, messages: list[dict], max_tokens: int = 300) -> str:
        """One blocking, tool-free reply (used for summaries outside the sim loop)."""
        import ollama

        resp = ollama.Client(host=self.host).chat(model=self.model, messages=messages, think=False,
                                                  options={**self.options, "num_predict": max_tokens})
        return (resp.message.content or "").strip()


class _Session:
    """Per-turn cache snapshot: the model state after the previous call's prompt."""

    def __init__(self):
        self.tokens: tuple[int, ...] = ()
        self.cache = None


class MLXBackend:
    """Runs the model in-process with mlx-lm and reuses computed prompt state instead of recomputing it.

    Qwen3.5's linear-attention layers cannot be rewound, so instead of trimming one cache we keep snapshots:
    one taken right after the rules and tool definitions (identical for every civ, every turn), and one per turn
    taken after each call's prompt, so the next call in that turn only processes the newly appended messages.
    """

    name = "mlx"

    def __init__(self, model: str = DEFAULT_MLX_MODEL, think: bool = False, temperature: float = 0.8,
                 max_tokens: int = 768, prefill_chunk: int = 512):
        self.model_id = model
        self.think = think
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prefill_chunk = prefill_chunk  # smaller chunks lower peak memory at little cost in speed
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="mlx")  # MLX work stays on one thread
        self._prefix: _Session | None = None
        self._ready = threading.Event()
        self.stats = {"calls": 0, "prompt_tokens": 0, "reused_tokens": 0, "generated_tokens": 0}
        self._pool.submit(self._load).add_done_callback(lambda f: f.exception())

    def _load(self) -> None:
        from mlx_lm import load
        from mlx_lm.sample_utils import make_sampler

        from .tools import TOOLS

        try:
            self.model, self.tok = load(self.model_id)
            # Qwen3.5's recommended sampling (what Ollama applies too); without the presence penalty it rambles
            self.sampler = make_sampler(temp=self.temperature, top_p=0.95, top_k=20)
            self.penalty = self._presence_penalty(1.5, self._syntax_tokens(TOOLS))
        finally:
            self._ready.set()

    def _syntax_tokens(self, tools) -> set[int]:
        """Tokens a reply legitimately repeats: tool-call markup, tool and parameter names, digits, booleans."""
        parts = [self.tok.tool_call_start, self.tok.tool_call_end, "</function>", "</parameter>", "true", "false",
                 "null", ".", "-", "e", " ", "\n", *"0123456789"]
        for t in tools:
            fn = t["function"]
            parts.append(f"\n<function={fn['name']}>\n")
            parts += [f"<parameter={p}>\n" for p in fn["parameters"]["properties"]]
        ids: set[int] = set()
        for p in parts:
            ids.update(self.tok.encode(p, add_special_tokens=False))
        return ids

    @staticmethod
    def _presence_penalty(penalty: float, exempt: set[int]):
        """Penalize words already used in this reply, but not the syntax needed to call several tools.

        Returns a factory: each generation gets a fresh processor that tracks used tokens on the GPU, so
        sampling never stops to copy tokens back to the CPU.
        """
        import mlx.core as mx

        allow_by_vocab: dict[int, mx.array] = {}

        def allow(n: int) -> mx.array:
            if n not in allow_by_vocab:
                a = mx.ones((n,))
                a[mx.array(sorted(i for i in exempt if i < n))] = 0.0
                allow_by_vocab[n] = a
            return allow_by_vocab[n]

        def factory():
            state = {"used": None, "seen": 0}

            def proc(tokens, logits):
                n = logits.shape[-1]
                if state["used"] is None:
                    state["used"] = mx.zeros((n,))
                if tokens.size > state["seen"]:
                    state["used"][tokens[state["seen"]:]] = 1.0
                    state["seen"] = tokens.size
                return logits - penalty * (state["used"] * allow(n))

            return proc

        return factory

    def session(self) -> _Session:
        return _Session()

    async def chat(self, messages: list[dict], tools: list[dict], session: _Session | None = None):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, self._chat, messages, tools, session or _Session())

    # --- runs on the MLX thread ----------------------------------------------------
    def _template(self, messages: list[dict], tools: list[dict], gen: bool) -> list[int]:
        wire = []
        for m in messages:
            if m["role"] == "assistant":
                wire.append({"role": "assistant", "content": m["content"],
                             "tool_calls": [{"type": "function", "function": c} for c in m["tool_calls"]]})
            else:
                wire.append(m)
        return list(self.tok.apply_chat_template(wire, tools=tools, add_generation_prompt=gen, tokenize=True,
                                                 enable_thinking=self.think))

    def _prefill(self, cache, tokens) -> None:
        import mlx.core as mx

        step = self.prefill_chunk
        for i in range(0, len(tokens), step):
            self.model(mx.array(tokens[i:i + step])[None], cache=cache)
            mx.eval([c.state for c in cache])

    def _shared_prefix(self, messages, tools, tokens) -> _Session:
        """Model state after the system prompt and tools, which every civ shares."""
        from mlx_lm.models.cache import make_prompt_cache

        if self._prefix and tuple(tokens[:len(self._prefix.tokens)]) == self._prefix.tokens:
            return self._prefix
        sys_only = self._template([messages[0], {"role": "user", "content": ""}], tools, gen=False)
        n = next((i for i, (a, b) in enumerate(zip(sys_only, tokens)) if a != b), min(len(sys_only), len(tokens)))
        snap = _Session()
        snap.tokens = tuple(tokens[:n])
        snap.cache = make_prompt_cache(self.model)
        self._prefill(snap.cache, snap.tokens)
        self._prefix = snap
        return snap

    def complete(self, messages: list[dict], max_tokens: int = 300) -> str:
        """One blocking, tool-free reply (used for summaries). Doesn't touch the game's cached prompt state."""
        return self._pool.submit(self._chat, messages, [], _Session(), False, max_tokens).result()[0]

    def _chat(self, messages, tools, session: _Session, shared: bool = True, max_tokens: int | None = None):
        import mlx.core as mx
        from mlx_lm.generate import generate_step

        self._ready.wait()
        if not hasattr(self, "model"):
            raise RuntimeError(f"MLX model {self.model_id!r} failed to load")
        tokens = self._template(messages, tools, gen=True)
        head = tuple(tokens[:-1])
        if not shared:
            from mlx_lm.models.cache import make_prompt_cache

            start, cache = 0, make_prompt_cache(self.model)
        elif session.cache is not None and head[:len(session.tokens)] == session.tokens:
            start, cache = len(session.tokens), session.cache  # continue this turn's own state
        else:
            prefix = self._shared_prefix(messages, tools, tokens)
            start, cache = len(prefix.tokens), copy.deepcopy(prefix.cache)
        self._prefill(cache, head[start:])
        session.tokens, session.cache = head, copy.deepcopy(cache)

        out: list[int] = []
        eos = set(self.tok.eos_token_ids)
        for tok, _ in generate_step(mx.array(tokens[-1:]), self.model, prompt_cache=cache, sampler=self.sampler,
                                    logits_processors=[self.penalty()], max_tokens=max_tokens or self.max_tokens):
            t = int(tok)
            if t in eos:
                break
            out.append(t)
        del cache
        mx.clear_cache()
        self.stats["calls"] += 1
        self.stats["prompt_tokens"] += len(tokens)
        self.stats["reused_tokens"] += start
        self.stats["generated_tokens"] += len(out)
        return self._parse(self.tok.decode(out), tools)

    def _parse(self, text: str, tools) -> tuple[str, list[dict]]:
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        start, end = self.tok.tool_call_start, self.tok.tool_call_end
        calls, prose = [], []
        rest = text
        while start in rest:
            before, after = rest.split(start, 1)
            prose.append(before)
            body, _, rest = after.partition(end)
            call = parse_tool_call(body, tools)
            if call:
                calls.append(call)
        prose.append(rest)
        return "".join(prose).strip(), calls


def _coerce(raw: str, schema: dict):
    kind = schema.get("type")
    v = raw.strip()
    try:
        if kind == "integer":
            return int(float(v))
        if kind == "number":
            return float(v)
    except ValueError:
        return v
    if kind == "boolean":
        return v.lower() in ("true", "yes", "1")
    if v.lower() in ("null", "none") and kind != "string":
        return None
    return v


def parse_tool_call(body: str, tools: list[dict]) -> dict | None:
    """Parse one tool call leniently: Qwen's XML form (closing tags optional) or a JSON object."""
    body = body.strip()
    if body.startswith("{"):
        try:
            d = json.loads(body)
            args = d.get("arguments", d.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            return {"name": d["name"], "arguments": args if isinstance(args, dict) else {}} if d.get("name") else None
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
    m = re.search(r"<function=([^>\s]+)>", body)
    if not m:
        return None
    name = m.group(1)
    props = next((t["function"]["parameters"]["properties"] for t in tools if t["function"]["name"] == name), {})
    args = {}
    for pm in re.finditer(r"<parameter=([^>\s]+)>(.*?)(?=</parameter>|<parameter=|</function>|\Z)", body, re.S):
        args[pm.group(1)] = _coerce(pm.group(2), props.get(pm.group(1), {}))
    if not args:
        # models sometimes drop the <parameter=...> tag and write the value directly (e.g. a note's text)
        required = next((t["function"]["parameters"]["required"] for t in tools if t["function"]["name"] == name), [])
        loose = re.sub(r"</?parameter[^>]*>|</function>", "", body[m.end():]).strip()
        if loose and len(required) == 1:
            args[required[0]] = _coerce(loose, props.get(required[0], {}))
    return {"name": name, "arguments": args}


def cached_mlx_models() -> list[str]:
    """MLX language models already downloaded to the Hugging Face cache."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    found = []
    for d in sorted(hub.glob("models--*")):
        repo = d.name[len("models--"):].replace("--", "/")
        if ("mlx" in repo.lower()) and any(d.glob("snapshots/*/*.safetensors")):
            found.append(repo)
    return found
