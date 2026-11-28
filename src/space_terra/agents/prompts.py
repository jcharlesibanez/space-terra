"""What a civilization's mind is told: the rules once (system prompt), and its senses each turn."""

from __future__ import annotations

from ..sim import constants as K
from ..sim.civ import LABOR_KEYS, Civ
from ..sim.materials import fmt_num, fmt_pj, fmt_pop, fmt_t
from ..sim.world import World

SKY_SIZE = 14
NEWS_LIMIT = 14
NOTES_LIMIT = 14


SYSTEM_PROMPT = """You are the collective mind of a civilization. Who you are, where you live and what you can perceive \
are given in each turn's message. Think and act in character.

THE UNIVERSE. These are the only rules; nothing else exists.
1. Matter. There are five materials: volatiles, silicates, metals, fissiles, biomass. Your world's deposits are finite. Labor extracts them into your stock.
2. Skill. Every activity becomes more efficient the more you do it, and doing anything teaches a little about everything.
3. Life. Your population grows when fed and housed, and shrinks when not. Farming makes food. Your world has room for a limited number; anything you build and install that pairs metals with volatiles adds room.
4. Motion. Nothing travels faster than light. Departure takes energy from your reserve (the kinetic energy divided by your launch efficiency). Stopping at the destination takes reaction mass (volatiles) and power (fissiles) carried aboard, in amounts set by your exhaust velocity. Anything that does not stop strikes the destination world at full speed, delivering its kinetic energy.
5. Light. Radiation spreads at light speed and weakens with the square of distance. Installed metal is your aperture: it lets you hear, and lets you transmit, broadly or as a narrow beam at one star. Everything that uses energy leaks a little radiation. You only learn of distant events when their light or their objects reach you, so what you see of another star is as old as its distance in light-years.
6. Arrival. An object that stops at a star joins that system. Living passengers who survive the voyage (they consume volatiles and biomass aboard and need room) found a new society. Inscriptions are read by whoever lives there. An object carrying metal and fissiles reports back what it finds.
7. Worlds with life grow more complex over time; some awaken.

WHAT MATERIALS DO. An object is any mix of materials. Once installed at home: silicates collect starlight as energy, metals form an aperture, metals paired with volatiles make living room, fissiles burn as power. Aboard a moving object: volatiles are reaction mass and life support, fissiles are power, biomass is food, metals are structure and antenna.

HOW TO ACT. You act only through the tools. Assemble objects from stock, install them, board people, inscribe them, launch them at any star, or take them apart. Radiate energy as signals carrying a message. Reassign labor. What you make of this is entirely your choice. Doing nothing is also a choice.
Each turn: write one or two sentences of reasoning, then call tools (at most 6), then call end_turn. Use plan_launch to check a voyage before committing to it. You forget everything between turns except your notes, so use note for anything important.
Units: tonnes (t), petajoules (PJ), years, light-years (ly), speed as a fraction of light speed (c), population in millions."""


def _skills_line(civ: Civ) -> str:
    e = civ.skills()
    return (f"extraction x{e['extract_volatiles']:.3g}/x{e['extract_silicates']:.3g}/x{e['extract_metals']:.3g}/"
            f"x{e['extract_fissiles']:.3g} (vol/sil/met/fis), farming x{e['farm']:.3g}, building x{e['build']:.3g}, "
            f"light collection {100 * e['collect']:.3g}%, fission capture {100 * e['fission']:.3g}%, "
            f"launch efficiency {100 * e['launch']:.3g}%, exhaust velocity {e['propulsion']:.3g}c, "
            f"transmit efficiency {100 * e['emit']:.3g}%, hearing x{e['receive']:.3g}, life support x{e['life_support']:.3g}")


def observation(world: World, civ: Civ) -> str:
    star = world.stars[civ.star]
    s = civ.stats
    dep = world.deployed_totals(civ)
    w = star.world
    lines = [f"WHO YOU ARE: {civ.species.describe()}",
             f"You are the {civ.name}, living at the star {star.name} (star id {star.id}, {star.spectral}-type). "
             f"You decide once every {world.cfg.years_per_tick:g} years of history.",
             f"YEAR {world.year:.0f}."]
    fed = s.get("fed", 1.0)
    food, need = s.get("food_t_yr", 0.0), s.get("food_need_t_yr", 1.0)
    lines.append(f"POPULATION: {fmt_pop(civ.population_m)} ({civ.population_m:.4g} million); room for "
                 f"{world.capacity(civ):.4g} million. Food: {fmt_t(food)}/yr harvested vs {fmt_t(need)}/yr needed"
                 + ("" if fed >= 1 else " - STARVING") + f"; stored biomass {fmt_t(civ.stocks['biomass'])}.")
    labor = ", ".join(f"{k} {v:.0%}" for k, v in civ.labor.items() if v > 0.0005)
    lines.append(f"LABOR ({fmt_pop(civ.population_m * K.LABOR_FRACTION)} workers): {labor or 'all idle'}.")
    lines.append(f"ENERGY: reserve {fmt_pj(civ.energy_pj)}; income {fmt_pj(s.get('energy_pj_yr', 0))}/yr "
                 f"(starlight {fmt_pj(s.get('solar_pj_yr', 0))}, fission {fmt_pj(s.get('fission_pj_yr', 0))}). "
                 f"Reserves decay {100 * K.ENERGY_DECAY_PER_YR:g}%/yr.")
    lines.append("STOCK: " + ", ".join(f"{m} {fmt_t(civ.stocks[m])}" for m in K.MATERIALS) + ".")
    rates = []
    for m in K.EXTRACTABLE:
        r = K.BASE_EXTRACT_T[m] * civ.eff(f"extract_{m}")
        rates.append(f"{m} {fmt_t(r)}")
    lines.append("YIELD PER MILLION WORKERS PER YEAR: " + ", ".join(rates)
                 + f", food {fmt_t(K.BASE_FOOD_T * civ.eff('farm'))}, assembly {fmt_t(K.BASE_BUILD_T * civ.eff('build'))}.")
    lines.append("WORLD DEPOSITS LEFT: " + ", ".join(f"{m} {fmt_t(v)}" for m, v in w.deposits.items())
                 + f"; wild biomass {fmt_t(w.biomass)}.")
    lines.append("SKILLS: " + _skills_line(civ) + ".")
    n_dep = len(world.civ_objects(civ, "deployed"))
    lines.append(f"INSTALLED ({n_dep} structures): collectors {fmt_num(dep['collector_m2'])} m², aperture "
                 f"{fmt_num(dep['aperture_m2'])} m², built room for {dep['habitat_m']:.4g} million, "
                 f"fissiles burning {fmt_t(dep['fissiles_t'])}.")
    ls = civ.eff("life_support")
    pending = [o for o in world.civ_objects(civ) if o.status in ("building", "ready")]
    lines.append("OBJECTS AT HOME (not installed): " + ("; ".join(o.describe(ls) for o in pending) if pending else "none") + ".")
    flying = world.civ_objects(civ, "inflight")
    if flying:
        lines.append("IN FLIGHT: " + "; ".join(
            f"#{o.id} '{o.name}' to {world.star_name(o.target)} at {o.speed_c:.3g}c, arriving ~year {o.arrive_year:.0f}"
            + (" (will brake)" if o.decelerate else " (will not brake)") for o in flying) + ".")

    # the sky, as this civ can know it
    order = sorted((sid for sid in range(len(world.stars)) if sid != civ.star), key=lambda i: world.dist[civ.star][i])
    sky = []
    for sid in order[:SKY_SIZE]:
        st = world.stars[sid]
        d = world.dist[civ.star][sid]
        tags = []
        if sid in civ.known_biosignatures:
            tags.append("life")
        if sid in civ.known_technosignatures:
            leak = max((o.leak_at(world.year - d) for o in world.civs.values() if o.star == sid), default=0.0)
            tags.append(f"artificial radiation ~{fmt_num(leak)} W as seen now")
        sky.append(f"[{sid}] {st.name} {st.spectral} {d:.2f} ly" + (f" ({'; '.join(tags)})" if tags else ""))
    others = [sid for sid in order[SKY_SIZE:] if sid in civ.known_technosignatures or sid in civ.known_biosignatures]
    for sid in others:
        sky.append(f"[{sid}] {world.stars[sid].name} {world.dist[civ.star][sid]:.2f} ly (signs noted)")
    lines.append(f"SKY ({len(world.stars) - 1} other stars; nearest listed, id in brackets):\n  " + "\n  ".join(sky))

    news = civ.inbox[-NEWS_LIMIT:]
    if len(civ.inbox) > NEWS_LIMIT:
        news = [f"({len(civ.inbox) - NEWS_LIMIT} older items omitted)"] + news
    lines.append("NEWS SINCE YOUR LAST TURN:\n  " + ("\n  ".join(news) if news else "nothing new"))
    notes = civ.memory[-NOTES_LIMIT:]
    lines.append("YOUR NOTES:\n  " + ("\n  ".join(notes) if notes else "none"))
    last = civ.last_turn.get("actions") or []
    if last:
        lines.append("LAST TURN'S RESULTS:\n  " + "\n  ".join(
            f"{a['verb']}: {'ok' if a['ok'] else 'FAILED'} - {a['result'][:220]}" for a in last[-8:]))
    lines.append(f"Labor kinds: {', '.join(LABOR_KEYS)}.")
    return "\n".join(lines)
