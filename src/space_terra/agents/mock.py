"""A scripted stand-in for an LLM. It uses the same verbs, to exercise the rules headlessly."""

from __future__ import annotations

import random

from ..sim.actions import perform
from ..sim.civ import Civ
from ..sim.world import World


class MockAgent:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    async def turn(self, world: World, civ: Civ, lock=None) -> dict:
        from contextlib import nullcontext
        with lock or nullcontext():
            actions = self.act(world, civ)
        return {"year": world.year, "thoughts": ["(scripted policy)"], "actions": actions, "error": None, "seconds": 0.0}

    def act(self, world: World, civ: Civ) -> list[dict]:
        r = self.rng
        log: list[dict] = []

        def do(verb, **args):
            ok, res = perform(world, civ, verb, args)
            log.append({"verb": verb, "args": args, "ok": ok, "result": res})
            return ok, res

        fed = civ.stats.get("fed", 1.0)
        farm = min(0.9, max(0.15, civ.labor.get("farm", 0.5) * (1.15 if fed < 1.0 else 0.95)))
        rest = 1.0 - farm
        do("allocate_labor", farm=farm, build=rest * 0.4, extract_silicates=rest * 0.25,
           extract_metals=rest * 0.15, extract_volatiles=rest * 0.15, extract_fissiles=rest * 0.05)

        for o in world.civ_objects(civ, "ready"):
            if o.name.startswith("probe"):
                targets = [s.id for s in world.stars if s.id != civ.star]
                tgt = r.choice(targets)
                for v in (0.05, 0.02, 0.01, 0.005):
                    ok, _ = do("launch", object_id=o.id, target_star=tgt, speed_c=v, decelerate=r.random() < 0.5)
                    if ok:
                        break
            elif o.name.startswith("ark"):
                do("board", object_id=o.id, population_m=0.001)
                tgt = r.choice([s.id for s in world.stars if s.id != civ.star])
                for v in (0.02, 0.01, 0.005, 0.002):
                    ok, _ = do("launch", object_id=o.id, target_star=tgt, speed_c=v, decelerate=True)
                    if ok:
                        break
            else:
                do("deploy", object_id=o.id)

        building = world.civ_objects(civ, "building")
        if not building:
            sil = civ.stocks["silicates"]
            met = civ.stocks["metals"]
            if sil > 1e3:
                do("assemble", name="collector array", silicates=sil * 0.5, metals=min(met * 0.1, sil * 0.05))
            if civ.energy_pj > 1e5 and r.random() < 0.3 and civ.stocks["fissiles"] > 1:
                do("assemble", name="probe", metals=50, fissiles=min(civ.stocks["fissiles"], 20),
                   volatiles=min(civ.stocks["volatiles"], 2000))
                for o in world.civ_objects(civ, "building"):
                    if o.name == "probe" and not o.inscription:
                        do("inscribe", object_id=o.id, text=f"Greetings from the {civ.name}.")
            if civ.energy_pj > 1e6 and r.random() < 0.1 and civ.stocks["volatiles"] > 2e6:
                do("assemble", name="ark", metals=2e5, volatiles=min(civ.stocks["volatiles"], 3e6),
                   biomass=min(civ.stocks["biomass"], 1e6), fissiles=min(civ.stocks["fissiles"], 500))
        if civ.energy_pj > 1e4 and r.random() < 0.05:
            do("emit", power_w=1e9, years=1, message=f"We are the {civ.name}. We are here.",
               toward=r.choice([None] + sorted(civ.known_technosignatures)))
        return log
