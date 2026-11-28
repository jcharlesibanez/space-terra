"""JSON views of the world for the UI. All functions expect the caller to hold the sim lock."""

from __future__ import annotations

from .sim import constants as K
from .sim.materials import fmt_num, fmt_pj, fmt_pop, fmt_t
from .sim.world import World


def static(world: World) -> dict:
    return {
        "radius": world.radius_ly,
        "stars": [{"id": s.id, "name": s.name, "pos": s.pos, "spectral": s.spectral,
                   "color": K.STAR_COLORS[s.spectral], "lum": s.luminosity} for s in world.stars],
    }


def _star_state(world: World, sid: int) -> dict:
    s = world.stars[sid]
    civs = world.civs_at(sid)
    if civs:
        life = "sapient"
    elif s.world.complexity is not None:
        life = "primitive"
    elif any(c.star == sid for c in world.civs.values()):
        life = "ruins"
    else:
        life = "none"
    return {"id": sid, "life": life, "complexity": s.world.complexity,
            "settled": any(c.parent is not None for c in civs),
            "pop": sum(c.population_m for c in civs)}


def _mem_pct() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().percent
    except Exception:
        return None


def dynamic(sim, since_event: int = 0) -> dict:
    w: World = sim.world
    def civ_name(cid):
        c = w.civs.get(cid)
        return c.name if c else "unknown"

    flights = [{"id": o.id, "owner": o.owner, "owner_name": civ_name(o.owner), "from": o.star, "to": o.target,
                "t0": o.launch_year, "t1": o.arrive_year, "decel": o.decelerate, "crewed": o.passengers_m > 0,
                "mass": o.mass, "name": o.name, "speed": o.speed_c, "inscribed": bool(o.inscription)}
               for o in w.objects.values() if o.status == "inflight"]
    emissions = [{"id": e.id, "origin": e.origin, "t0": e.start_year, "dur": e.duration, "toward": e.toward,
                  "kind": e.kind, "power": e.power_w, "sender": civ_name(e.source_civ or e.report_for),
                  "preview": e.message[:80], "heard": len(e.heard_by)}
                 for e in list(w.emissions) + w.past_emissions[-10:]
                 if (w.year - e.start_year) - e.duration < w.max_dist + 1]
    civs = [{"id": c.id, "name": c.name, "star": c.star, "alive": c.alive, "pop": c.population_m,
             "energy": c.stats.get("energy_pj_yr", 0.0), "parent": c.parent,
             "species": c.species.name, "thinking": c.id in sim.thinking}
            for c in w.civs.values()]
    events = [e.to_dict() for e in w.events[since_event:]][-300:]
    return {
        "year": w.year, "tick": w.tick, "years_per_tick": w.cfg.years_per_tick,
        "paused": sim.paused, "phase": sim.phase, "thinking": sorted(sim.thinking),
        "last_tick_seconds": sim.last_tick_seconds, "error": sim.error,
        "agent": sim.cfg.agent,
        "mem_pct": _mem_pct(),
        "replay": None if sim.replay is None else {"total": len(sim.replay), "speed": sim.replay_speed,
                                                   "diverged": sim.divergences, "ended": sim.phase == "ended"},
        "model": (sim.cfg.mlx_model.split("/")[-1] + " · MLX") if sim.cfg.backend == "mlx" else sim.cfg.model,
        "stars": [_star_state(w, s.id) for s in w.stars],
        "civs": civs, "flights": flights, "emissions": emissions,
        "events": events, "event_count": len(w.events),
    }


def star_detail(world: World, sid: int) -> dict:
    s = world.stars[sid]
    wd = s.world
    civs = [civ_detail(world, c.id) for c in world.civs.values() if c.star == sid]
    return {
        "id": s.id, "name": s.name, "spectral": s.spectral, "lum": s.luminosity, "pos": s.pos,
        "world": {"deposits": {m: fmt_t(v) for m, v in wd.deposits.items()},
                  "biomass": fmt_t(wd.biomass),
                  "complexity": None if wd.complexity is None else round(wd.complexity, 3),
                  "capacity": fmt_pop(wd.capacity_m) if wd.capacity_m else "none (no open habitat)"},
        "civs": civs,
        "visitors": [o.describe() for o in world.objects.values() if o.star == sid and o.status == "arrived"],
    }


def civ_detail(world: World, cid: int) -> dict:
    c = world.civs[cid]
    st = c.stats
    ls = c.eff("life_support")
    parent = world.civs.get(c.parent) if c.parent else None
    return {
        "id": c.id, "name": c.name, "alive": c.alive, "star": c.star, "star_name": world.star_name(c.star),
        "species": c.species.describe(), "founded": c.founded_year, "death": c.death_year,
        "parent": parent.name if parent else None,
        "population": fmt_pop(c.population_m), "capacity": fmt_pop(st.get("capacity_m", 0)),
        "fed": round(st.get("fed", 1.0), 2),
        "energy_reserve": fmt_pj(c.energy_pj), "energy_income": fmt_pj(st.get("energy_pj_yr", 0)) + "/yr",
        "leak": f"{fmt_num(st.get('leak_w', 0))} W",
        "stocks": {m: fmt_t(v) for m, v in c.stocks.items()},
        "labor": {k: round(v, 3) for k, v in c.labor.items() if v > 0},
        "skills": {k: round(v, 4) for k, v in c.skills().items()},
        "installed": {"collectors": f"{fmt_num(st.get('collector_m2', 0))} m²",
                      "aperture": f"{fmt_num(st.get('aperture_m2', 0))} m²",
                      "habitat": fmt_pop(st.get("habitat_m", 0))},
        "objects": [o.describe(ls) for o in world.civ_objects(c) if o.status in ("building", "ready", "inflight")],
        "in_flight": [{"id": o.id, "name": o.name, "to": world.star_name(o.target), "arrive": o.arrive_year,
                       "speed": o.speed_c} for o in world.civ_objects(c, "inflight")],
        "knows": {"technosignatures": [world.star_name(i) for i in sorted(c.known_technosignatures)],
                  "biosignatures": [world.star_name(i) for i in sorted(c.known_biosignatures)]},
        "memory": c.memory[-20:],
        "last_turn": c.last_turn,
        "history": [{"year": t.get("year"), "thoughts": t.get("thoughts", [])[:3],
                     "actions": [f"{a['verb']} {'✓' if a['ok'] else '✗'} {a['result'][:160]}" for a in t.get("actions", [])]}
                    for t in reversed(c.turn_history[-8:])],
    }


def flight_detail(world: World, oid: int) -> dict | None:
    o = world.objects.get(oid)
    if o is None:
        return None
    owner = world.civs.get(o.owner)
    origin = o.origin if o.origin is not None else o.star
    d = world.dist[origin][o.target] if o.target is not None else 0.0
    progress = 0.0
    if o.launch_year is not None and o.arrive_year and o.arrive_year > o.launch_year:
        progress = min(1.0, max(0.0, (world.year - o.launch_year) / (o.arrive_year - o.launch_year)))
    ls = owner.eff("life_support") if owner else 1.0
    return {
        "kind": "object", "id": o.id, "name": o.name, "status": o.status,
        "owner": owner.name if owner else "unknown", "owner_star": origin,
        "from": world.star_name(origin), "to": world.star_name(o.target) if o.target is not None else None,
        "to_id": o.target, "distance_ly": round(d, 2),
        "speed_c": o.speed_c, "launched": o.launch_year, "arrives": o.arrive_year, "progress": round(progress, 4),
        "brakes": o.decelerate,
        "facts": {"after arrival": "braked and joined that system" if o.status == "arrived" else "struck the world"}
        if o.status in ("arrived", "destroyed") else {"mass": fmt_t(o.mass), "speed": f"{o.speed_c:.3g} c",
                  "on arrival": "brakes and stays" if o.decelerate else "does not brake: strikes the world",
                  "passengers": fmt_pop(o.passengers_m) if o.passengers_m > 0 else "none",
                  "habitat aboard": fmt_pop(o.habitat_capacity_m(ls)) if o.habitat_capacity_m(ls) > 0 else "none",
                  "reports home": "yes" if o.aperture_m2 > 0 and o.composition["fissiles"] > 0 else "no"},
        "composition": {m: fmt_t(v) for m, v in o.composition.items() if v > 0},
        "inscription": o.inscription,
    }


def emission_detail(world: World, eid: int) -> dict | None:
    e = next((x for x in list(world.emissions) + world.past_emissions if x.id == eid), None)
    if e is None:
        return None
    sender = world.civs.get(e.source_civ or e.report_for)
    r = world.year - e.start_year
    targets = [e.toward] if e.toward is not None else [s.id for s in world.stars if s.id != e.origin]
    reached, pending = [], []
    for sid in sorted(targets, key=lambda i: world.dist[e.origin][i]):
        d = world.dist[e.origin][sid]
        row = {"star": world.star_name(sid), "id": sid, "ly": round(d, 2), "year": round(e.start_year + d)}
        (reached if d <= r else pending).append(row)
    heard = [{"civ": world.civs[c].name if c in world.civs else "?", "year": round(y), "fidelity": round(f, 2)}
             for c, y, f in e.heard_by]
    return {
        "kind": "signal", "id": e.id, "type": e.kind, "sender": sender.name if sender else "unknown",
        "origin": world.star_name(e.origin), "origin_id": e.origin,
        "toward": world.star_name(e.toward) if e.toward is not None else None,
        "facts": {"power": f"{fmt_num(e.power_w)} W", "gain": fmt_num(e.gain),
                  "sent": f"year {e.start_year:.0f} for {e.duration:g} yr",
                  "front": f"{max(0.0, r):.1f} ly out", "shape": f"beam at {world.star_name(e.toward)}" if e.toward is not None else "broadcast in all directions"},
        "message": e.message, "reached": reached, "pending": pending[:20], "heard_by": heard,
    }
