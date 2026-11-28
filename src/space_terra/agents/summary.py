"""Short narrative summaries of what a civilization has been doing lately."""

from __future__ import annotations

from collections import Counter

from ..sim.civ import Civ
from ..sim.materials import fmt_pop
from ..sim.world import World

SUMMARY_SYSTEM = ("You are a historian of interstellar civilizations. Given records of one civilization's recent "
                  "turns, write 2-3 plain sentences, in the past tense, on what it has been doing lately and why. "
                  "Only lines marked 'did' are things that happened; 'failed' lines are attempts that did not work; "
                  "'intended' lines are plans, which you may mention only as plans. Never claim a launch, arrival or "
                  "signal that the records do not show as done. No lists, no headings, no preamble.")

TURNS = 6


def recent_record(world: World, civ: Civ) -> str:
    """The facts a summary is written from. Call with the sim lock held."""
    star = world.stars[civ.star]
    lines = [f"Civilization: the {civ.name} at {star.name}. {civ.species.describe()}",
             f"Now: year {world.year:.0f}, population {fmt_pop(civ.population_m)}, "
             f"{len(world.civ_objects(civ, 'inflight'))} objects in flight."
             + ("" if civ.alive else f" Extinct since year {civ.death_year:.0f}.")]
    turns = civ.turn_history[-TURNS:]
    done = [a for t in turns for a in t.get("actions") or [] if a["ok"]]
    lines.append("Totals over these turns: " + ", ".join(
        f"{v} {sum(a['verb'] == v for a in done)}" for v in ("assemble", "deploy", "launch", "emit", "board", "scrap"))
        + f"; failed attempts {sum(1 for t in turns for a in t.get('actions') or [] if not a['ok'])}.")
    for t in turns:
        lines.append(f"Year {t.get('year', 0):.0f}:")
        for th in (t.get("thoughts") or [])[:1]:
            lines.append(f"  intended: {th[:240]}")
        for a in t.get("actions") or []:
            if a["verb"] in ("note", "plan_launch"):
                continue  # bookkeeping, not deeds
            lines.append(f"  {'did' if a['ok'] else 'failed'}: {a['verb']} - {a['result'][:150]}")
        for n in (t.get("news") or [])[:3]:
            lines.append(f"  news received: {n[:180]}")
    if civ.memory:
        lines.append("Their own notes: " + " | ".join(m[:160] for m in civ.memory[-3:]))
    return "\n".join(lines)


def plain_summary(world: World, civ: Civ) -> str:
    """A summary without a model, for scripted runs or when no model is available."""
    turns = civ.turn_history[-TURNS:]
    if not turns:
        return f"The {civ.name} have not yet taken a turn."
    done = Counter(a["verb"] for t in turns for a in t.get("actions") or [] if a["ok"])
    failed = sum(1 for t in turns for a in t.get("actions") or [] if not a["ok"])
    y0, y1 = turns[0].get("year", 0), turns[-1].get("year", 0)
    acts = ", ".join(f"{v.replace('_', ' ')} ×{n}" for v, n in done.most_common(5)) or "nothing that succeeded"
    flying = len(world.civ_objects(civ, "inflight"))
    return (f"From year {y0:.0f} to {y1:.0f} the {civ.name} took {len(turns)} turns: {acts}"
            + (f", with {failed} failed attempts" if failed else "") + ". "
            f"They now number {fmt_pop(civ.population_m)}"
            + (f" and have {flying} object{'s' if flying != 1 else ''} in flight." if flying else "."))


def summarize(record: str, backend) -> str:
    """Narrative summary from recent_record() text. Runs the model; call without the sim lock."""
    return backend.complete([{"role": "system", "content": SUMMARY_SYSTEM},
                             {"role": "user", "content": record}], max_tokens=220)
