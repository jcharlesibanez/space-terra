"""The verbs a civilization can use. They are physics-level, not goal-level.

Each verb returns a short human-readable result, or raises ActionError with an explanation
that contains the numbers needed to do better.
"""

from __future__ import annotations

from . import constants as K
from . import physics as P
from .civ import LABOR_KEYS, Civ
from .materials import fmt_num, fmt_pj, fmt_pop, fmt_t
from .world import World

MAX_ACTIVE_OBJECTS = 40


class ActionError(Exception):
    pass


def _obj(world: World, civ: Civ, object_id) -> object:
    try:
        oid = int(object_id)
    except (TypeError, ValueError):
        raise ActionError(f"object_id must be a number like 3, got {object_id!r}")
    obj = world.objects.get(oid)
    if obj is None or obj.owner != civ.id:
        mine = [o.id for o in world.civ_objects(civ) if o.status not in ("destroyed",)]
        raise ActionError(f"You have no object #{oid}. Your objects: {mine or 'none'}.")
    return obj


def _num(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ActionError(f"{name} must be a number, got {value!r}")
    if v != v or v in (float("inf"), float("-inf")):
        raise ActionError(f"{name} must be finite")
    return v


def _star(world: World, target) -> int:
    if isinstance(target, str) and not target.strip().lstrip("-").isdigit():
        for s in world.stars:
            if s.name.lower() == target.strip().lower():
                return s.id
        raise ActionError(f"No star named {target!r}. Use the numeric star id from your sky catalog.")
    sid = int(_num(target, "target_star"))
    if not 0 <= sid < len(world.stars):
        raise ActionError(f"Star id must be between 0 and {len(world.stars) - 1}.")
    return sid


# ------------------------------------------------------------------------------ verbs


def allocate_labor(world: World, civ: Civ, **fractions) -> str:
    clean: dict[str, float] = {}
    for k, v in fractions.items():
        if k not in LABOR_KEYS:
            raise ActionError(f"Unknown labor kind {k!r}. Valid: {', '.join(LABOR_KEYS)}.")
        clean[k] = max(0.0, _num(v, k))
    total = sum(clean.values())
    if total <= 0:
        raise ActionError("Give at least one positive fraction.")
    if total > 1.0 + 1e-6:
        clean = {k: v / total for k, v in clean.items()}
    civ.labor = clean
    idle = max(0.0, 1.0 - sum(clean.values()))
    return "Labor now: " + ", ".join(f"{k} {v:.0%}" for k, v in clean.items()) + (f", idle {idle:.0%}" if idle > 0.005 else "")


def assemble(world: World, civ: Civ, name: str = "", **materials) -> str:
    comp: dict[str, float] = {}
    for m, v in materials.items():
        if m not in K.MATERIALS:
            raise ActionError(f"Unknown material {m!r}. Materials: {', '.join(K.MATERIALS)}.")
        comp[m] = max(0.0, _num(v, m))
    if sum(comp.values()) <= 0:
        raise ActionError("An object needs some material (tonnes of volatiles, silicates, metals, fissiles, biomass).")
    # minds see stock rounded to 3 figures; asking for the displayed amount means "all of it"
    for m, v in comp.items():
        if civ.stocks[m] < v <= civ.stocks[m] * 1.005:
            comp[m] = civ.stocks[m]
    short = {m: (v, civ.stocks[m]) for m, v in comp.items() if v > civ.stocks[m] + 1e-9}
    if short:
        raise ActionError("Not enough material in stock: " + "; ".join(
            f"{m} wanted {fmt_t(w)}, have {fmt_t(h)}" for m, (w, h) in short.items()))
    active = [o for o in world.civ_objects(civ) if o.status in ("building", "ready")]
    if len(active) >= MAX_ACTIVE_OBJECTS:
        raise ActionError(f"You already have {len(active)} uninstalled objects; install, launch or scrap some first.")
    for m, v in comp.items():
        civ.stocks[m] -= v
    obj = world.new_object(civ, name or "unnamed", comp)
    rate = civ.workers_m("build") * K.BASE_BUILD_T * civ.eff("build")
    eta = obj.material_mass / rate if rate > 0 else float("inf")
    return (f"Assembly of #{obj.id} '{obj.name}' begun ({fmt_t(obj.material_mass)}). At current build labor "
            f"({fmt_t(rate)}/yr) it takes ~{fmt_num(eta)} years. Materials are committed.")


def deploy(world: World, civ: Civ, object_id) -> str:
    obj = _obj(world, civ, object_id)
    if obj.status != "ready":
        raise ActionError(f"#{obj.id} is {obj.status}; only finished objects at home can be installed.")
    if obj.star != civ.star:
        raise ActionError(f"#{obj.id} is not at your home star.")
    obj.status = "deployed"
    if obj.passengers_m:
        civ.population_m += obj.passengers_m
        obj.passengers_m = 0.0
    ls = civ.eff("life_support")
    return f"#{obj.id} installed at home. It now works for you: " + obj.describe(ls)


def board(world: World, civ: Civ, object_id, population_m) -> str:
    obj = _obj(world, civ, object_id)
    if obj.status != "ready" or obj.star != civ.star:
        raise ActionError(f"#{obj.id} must be finished, not installed, and at home to board it (it is {obj.status}).")
    n = _num(population_m, "population_m")
    if n < 0:
        # allow disembarking
        n = max(n, -obj.passengers_m)
    if n > civ.population_m - 2 * K.EXTINCT_BELOW_M:
        raise ActionError(f"You only have {fmt_pop(civ.population_m)}.")
    civ.population_m -= n
    obj.passengers_m += n
    room = obj.habitat_capacity_m(civ.eff("life_support"))
    warn = ""
    if obj.passengers_m > room:
        warn = (f" WARNING: its structure only has room for {fmt_pop(room)}; habitat room comes from paired metals "
                f"and volatiles ({fmt_t(K.HABITAT_T_PER_M / min(K.HABITAT_LS_CAP, civ.eff('life_support')))} of structure per million).")
    return f"#{obj.id} now carries {fmt_pop(obj.passengers_m)}.{warn}"


def inscribe(world: World, civ: Civ, object_id, text: str) -> str:
    obj = _obj(world, civ, object_id)
    if obj.status in ("inflight", "destroyed", "arrived"):
        raise ActionError(f"#{obj.id} is {obj.status} and out of reach.")
    obj.inscription = str(text)[:600]
    return f"#{obj.id} inscribed."


def scrap(world: World, civ: Civ, object_id) -> str:
    obj = _obj(world, civ, object_id)
    if obj.status not in ("building", "ready", "deployed") or obj.star != civ.star:
        raise ActionError(f"#{obj.id} is {obj.status} and cannot be taken apart.")
    for m, v in obj.composition.items():
        civ.stocks[m] += v
    civ.population_m += obj.passengers_m
    obj.status = "destroyed"
    obj.composition = {m: 0.0 for m in K.MATERIALS}
    return f"#{obj.id} taken apart; materials returned to stock."


def _launch_numbers(world: World, civ: Civ, obj, target: int, speed_c: float, decelerate: bool) -> dict:
    d = world.dist[civ.star][target]
    years = d / speed_c
    ls = civ.eff("life_support")
    need_v = obj.passengers_m * years * K.LIFE_VOLATILES_T_PER_MYR / ls
    need_b = obj.passengers_m * years * K.LIFE_BIOMASS_T_PER_MYR / ls
    ke = P.kinetic_energy_pj(obj.mass, speed_c)
    launch_pj = ke / civ.eff("launch")
    out = dict(distance_ly=d, years=years, mass_t=obj.mass, launch_pj=launch_pj, kinetic_pj=ke,
               life_volatiles_t=need_v, life_biomass_t=need_b, decel_prop_t=0.0, decel_fissiles_t=0.0,
               exhaust_c=civ.eff("propulsion"))
    if decelerate:
        arrival_mass = obj.mass - min(need_v, obj.composition["volatiles"]) - min(need_b, obj.composition["biomass"])
        ve = civ.eff("propulsion")
        prop = P.propellant_for_burn(arrival_mass, speed_c, ve)
        out["decel_prop_t"] = prop
        out["decel_fissiles_t"] = P.exhaust_energy_pj(prop, ve) / (K.FISSION_PJ_PER_T * civ.eff("fission"))
    return out


def _launch_problems(world: World, civ: Civ, obj, n: dict) -> list[str]:
    problems = []
    if n["launch_pj"] > civ.energy_pj:
        problems.append(f"departure needs {fmt_pj(n['launch_pj'])} from your energy reserve "
                        f"({fmt_pj(n['kinetic_pj'])} of kinetic energy at launch efficiency {civ.eff('launch'):.3g}); "
                        f"you have {fmt_pj(civ.energy_pj)}")
    vol_free = obj.composition["volatiles"] - n["life_volatiles_t"]
    if n["decel_prop_t"] > 0 and vol_free < n["decel_prop_t"]:
        problems.append(f"stopping at the destination needs {fmt_t(n['decel_prop_t'])} of volatiles as reaction mass "
                        f"aboard (exhaust velocity {n['exhaust_c']:.3g}c), but only {fmt_t(max(0, vol_free))} would be "
                        f"left after life support")
    if n["decel_fissiles_t"] > obj.composition["fissiles"]:
        problems.append(f"powering that braking burn needs {fmt_t(n['decel_fissiles_t'])} of fissiles aboard; "
                        f"it carries {fmt_t(obj.composition['fissiles'])}")
    return problems


def _launch_summary(world: World, civ: Civ, obj, target: int, n: dict) -> str:
    s = (f"#{obj.id} ({fmt_t(n['mass_t'])}) to {world.star_name(target)}: {n['distance_ly']:.2f} ly, "
         f"{n['years']:.0f} years in flight, departure energy {fmt_pj(n['launch_pj'])}")
    if n["decel_prop_t"]:
        s += f", braking needs {fmt_t(n['decel_prop_t'])} volatiles + {fmt_t(n['decel_fissiles_t'])} fissiles aboard"
    else:
        s += f", it would arrive without slowing, carrying {fmt_pj(n['kinetic_pj'])} of kinetic energy"
    if obj.passengers_m:
        s += (f"; {fmt_pop(obj.passengers_m)} aboard consume {fmt_t(n['life_volatiles_t'])} volatiles and "
              f"{fmt_t(n['life_biomass_t'])} biomass over the voyage, "
              f"and need room for {fmt_pop(obj.passengers_m)} (structure has room for "
              f"{fmt_pop(obj.habitat_capacity_m(civ.eff('life_support')))})")
    return s


def _check_launch_args(world: World, civ: Civ, object_id, target_star, speed_c):
    obj = _obj(world, civ, object_id)
    if obj.status != "ready" or obj.star != civ.star:
        raise ActionError(f"#{obj.id} is {obj.status}; only finished, uninstalled objects at home can be launched.")
    target = _star(world, target_star)
    if target == civ.star:
        raise ActionError("That is your own star.")
    v = _num(speed_c, "speed_c")
    if not 0 < v <= K.MAX_SPEED_C:
        raise ActionError(f"speed_c is a fraction of light speed, between 0 and {K.MAX_SPEED_C}.")
    return obj, target, v


def plan_launch(world: World, civ: Civ, object_id, target_star, speed_c, decelerate=False) -> str:
    obj, target, v = _check_launch_args(world, civ, object_id, target_star, speed_c)
    n = _launch_numbers(world, civ, obj, target, v, bool(decelerate))
    problems = _launch_problems(world, civ, obj, n)
    return "Calculation only: " + _launch_summary(world, civ, obj, target, n) + (
        ". Not currently possible: " + "; ".join(problems) if problems else ". Feasible now.")


def launch(world: World, civ: Civ, object_id, target_star, speed_c, decelerate=False) -> str:
    obj, target, v = _check_launch_args(world, civ, object_id, target_star, speed_c)
    decel = bool(decelerate) if not isinstance(decelerate, str) else decelerate.lower() in ("true", "yes", "1")
    n = _launch_numbers(world, civ, obj, target, v, decel)
    problems = _launch_problems(world, civ, obj, n)
    if problems:
        raise ActionError("Launch impossible: " + "; ".join(problems) + ".")
    civ.energy_pj -= n["launch_pj"]
    civ.experience["launch"] += n["kinetic_pj"]
    obj.status = "inflight"
    obj.target = target
    obj.origin = obj.star
    obj.launch_year = world.year
    obj.arrive_year = world.year + n["years"]
    obj.speed_c = v
    obj.decelerate = decel
    world.log("launch", f"The {civ.name} launch #{obj.id} '{obj.name}' ({fmt_t(obj.mass)}) from "
              f"{world.star_name(civ.star)} toward {world.star_name(target)} at {v:.3g}c"
              + (" with passengers" if obj.passengers_m else "") + ".",
              [civ.star, target], [civ.id], major=True)
    return "Launched. " + _launch_summary(world, civ, obj, target, n) + f". Arrival ~year {obj.arrive_year:.0f}."


def emit(world: World, civ: Civ, power_w, years, message: str = "", toward=None) -> str:
    ap = world.deployed_totals(civ)["aperture_m2"]
    if ap <= 0:
        raise ActionError("You have no installed aperture to radiate with. Installed metal acts as an antenna "
                          f"({K.APERTURE_M2_PER_T:g} m² per tonne).")
    pw = _num(power_w, "power_w")
    yrs = _num(years, "years")
    if pw <= 0 or not 0.01 <= yrs <= 1000:
        raise ActionError("power_w must be > 0 and years between 0.01 and 1000.")
    target = None
    if toward not in (None, "", "all", "none", "everywhere"):
        target = _star(world, toward)
        if target == civ.star:
            raise ActionError("That is your own star.")
    radiated = pw * yrs * K.YEAR_S / K.PJ
    cost = radiated / civ.eff("emit")
    if cost > civ.energy_pj:
        affordable = civ.energy_pj * civ.eff("emit") * K.PJ / (yrs * K.YEAR_S)
        raise ActionError(f"Radiating {fmt_num(pw)} W for {yrs:g} years costs {fmt_pj(cost)} "
                          f"(emit efficiency {civ.eff('emit'):.3g}); you have {fmt_pj(civ.energy_pj)}. "
                          f"Affordable power for that duration: {fmt_num(affordable)} W.")
    civ.energy_pj -= cost
    civ.experience["emit"] += radiated
    gain = 1.0 if target is None else 1.0 + K.GAIN_PER_M2 * ap
    world._emit(civ.star, civ.id, pw, gain, target, str(message)[:600], duration=yrs)
    where = f"beamed at {world.star_name(target)} (gain {fmt_num(gain)})" if target is not None else "in all directions"
    world.log("emission", f"The {civ.name} radiate {fmt_num(pw)} W {where.split(' (')[0]} for {yrs:g} years.",
              [civ.star] + ([target] if target is not None else []), [civ.id], major=False)
    return f"Radiating {fmt_num(pw)} W {where} for {yrs:g} years; cost {fmt_pj(cost)}. It travels at light speed."


def note(world: World, civ: Civ, text: str) -> str:
    civ.remember(f"[year {world.year:.0f}] {str(text)[:400]}")
    return "Remembered."


VERBS = {
    "allocate_labor": allocate_labor,
    "assemble": assemble,
    "deploy": deploy,
    "board": board,
    "inscribe": inscribe,
    "scrap": scrap,
    "plan_launch": plan_launch,
    "launch": launch,
    "emit": emit,
    "note": note,
}


def perform(world: World, civ: Civ, verb: str, args: dict) -> tuple[bool, str]:
    ok, result = _perform(world, civ, verb, args)
    world.action_log.append([civ.id, verb, args or {}, ok])
    return ok, result


def _perform(world: World, civ: Civ, verb: str, args: dict) -> tuple[bool, str]:
    fn = VERBS.get(verb)
    if fn is None:
        return False, f"Unknown verb {verb!r}. Verbs: {', '.join(VERBS)}, end_turn."
    try:
        return True, fn(world, civ, **(args or {}))
    except ActionError as e:
        return False, str(e)
    except TypeError as e:
        return False, f"Bad arguments for {verb}: {e}"
