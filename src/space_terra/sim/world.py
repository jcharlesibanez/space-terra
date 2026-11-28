"""The World: all state plus the seven rules, applied every tick."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import constants as K
from . import physics as P
from .civ import Civ
from .events import Event
from .galaxy import Star, generate_stars, make_name, make_species
from .materials import SimObject, fmt_num, fmt_pj, fmt_pop, fmt_t


@dataclass
class Emission:
    id: int
    origin: int  # star id
    source_civ: int | None
    start_year: float
    duration: float
    power_w: float
    gain: float
    toward: int | None  # star id or None (omnidirectional)
    message: str
    kind: str = "signal"  # signal | report
    report_for: int | None = None  # civ id the report is meant for
    heard_by: list[tuple[int, float, float]] = field(default_factory=list)  # (civ id, year, fidelity)

    def radius(self, year: float) -> float:
        return year - self.start_year


@dataclass
class WorldConfig:
    n_stars: int = 20
    seed: int = 1
    mix: dict[str, float] = field(default_factory=lambda: {"sapient": 0.15, "primitive": 0.3, "none": 0.55})
    years_per_tick: float = 10.0


class World:
    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.year = 0.0
        self.tick = 0
        self.stars, lives = generate_stars(self.rng, cfg.n_stars, cfg.mix)
        self.radius_ly = K.region_radius_ly(cfg.n_stars)
        n = len(self.stars)
        self.dist = [[math.dist(a.pos, b.pos) for b in self.stars] for a in self.stars]
        self.max_dist = max(max(row) for row in self.dist) if n > 1 else 1.0
        self.civs: dict[int, Civ] = {}
        self.objects: dict[int, SimObject] = {}
        self.emissions: list[Emission] = []
        self.past_emissions: list[Emission] = []  # recent, for UI
        self.events: list[Event] = []
        self.action_log: list[list] = []  # [civ id, verb, args, ok] in the order actions were taken this tick
        self._next_obj = 1
        self._next_civ = 1
        self._next_em = 1
        for star, life in zip(self.stars, lives):
            if life == "sapient":
                self._spawn_native(star, age=self.rng.random())

    def _prime(self, civ: Civ) -> None:
        """Fill in a new civ's stats with an (almost) zero-length economy step."""
        self._economy(civ, 1e-6)

    # ------------------------------------------------------------------ helpers
    def log(self, kind: str, text: str, stars=(), civs=(), major: bool = False) -> Event:
        ev = Event(self.tick, round(self.year, 2), kind, text, list(stars), list(civs), major)
        self.events.append(ev)
        return ev

    def notify(self, civ: Civ, text: str) -> None:
        if civ.alive:
            civ.inbox.append(f"[year {self.year:.0f}] {text}")

    def living_civs(self) -> list[Civ]:
        return [c for c in self.civs.values() if c.alive]

    def civs_at(self, star_id: int) -> list[Civ]:
        return [self.civs[i] for i in self.stars[star_id].civ_ids if self.civs[i].alive]

    def civ_objects(self, civ: Civ, status: str | None = None) -> list[SimObject]:
        objs = [self.objects[i] for i in civ.object_ids if i in self.objects]
        return [o for o in objs if status is None or o.status == status]

    def deployed_totals(self, civ: Civ) -> dict[str, float]:
        tot = {"collector_m2": 0.0, "aperture_m2": 0.0, "habitat_m": 0.0, "fissiles_t": 0.0}
        ls = civ.eff("life_support")
        for o in self.civ_objects(civ, "deployed"):
            tot["collector_m2"] += o.collector_m2
            tot["aperture_m2"] += o.aperture_m2
            tot["habitat_m"] += o.habitat_capacity_m(ls)
            tot["fissiles_t"] += o.composition["fissiles"]
        return tot

    def planet_capacity_for(self, civ: Civ) -> float:
        world = self.stars[civ.star].world
        others = sum(c.population_m for c in self.civs_at(civ.star) if c.id != civ.id)
        return max(0.0, world.capacity_m - others)

    def capacity(self, civ: Civ) -> float:
        return self.planet_capacity_for(civ) + self.deployed_totals(civ)["habitat_m"]

    def new_object(self, owner: Civ, name: str, composition: dict[str, float], built: bool = False) -> SimObject:
        comp = {m: float(composition.get(m, 0.0)) for m in K.MATERIALS}
        obj = SimObject(self._next_obj, name[:40] or f"object-{self._next_obj}", owner.id, owner.star, comp)
        if built:
            obj.built_t = obj.material_mass
            obj.status = "ready"
        self._next_obj += 1
        self.objects[obj.id] = obj
        owner.object_ids.append(obj.id)
        return obj

    def new_civ(self, star: Star, population_m: float, species, parent: Civ | None = None, name: str | None = None) -> Civ:
        civ = Civ(self._next_civ, name or species.name, species, star.id, self.year, population_m,
                  parent=parent.id if parent else None)
        self._next_civ += 1
        self.civs[civ.id] = civ
        star.civ_ids.append(civ.id)
        return civ

    def _spawn_native(self, star: Star, age: float) -> Civ:
        rng = self.rng
        species = make_species(rng)
        pop = 10 ** rng.uniform(1.0, 3.3) * (0.3 + age)
        civ = self.new_civ(star, pop, species)
        star.native_sapient = True
        star.world.complexity = K.SAPIENCE_THRESHOLD
        # older civilizations start with more accumulated experience and infrastructure
        for p, spec in K.PROCESSES.items():
            if p.startswith("extract") or p in ("farm", "build"):
                civ.experience[p] = spec["k"] * 30 * age**2
            elif p in ("collect", "fission", "receive"):
                civ.experience[p] = spec["k"] * 5 * age**3
            elif age > 0.85:
                civ.experience[p] = spec["k"] * rng.uniform(0, 1)
        works = {"silicates": 2e5 * age**3, "metals": 2e4 * age**3, "volatiles": 5e4 * age**3}
        if sum(works.values()) > 1:
            obj = self.new_object(civ, "ancestral works", works, built=True)
            obj.status = "deployed"
        civ.stocks.update({"silicates": 1e4 * age, "metals": 5e3 * age, "volatiles": 1e4 * age,
                           "biomass": pop * K.FOOD_NEED_T * 0.5})
        civ.energy_pj = 1e4 * age**2
        civ.remember(f"We are the {species.name} of {star.name}. Our recorded history begins in year {self.year:.0f}.")
        self.log("sapience", f"The {species.name} of {star.name} are a thinking species ({fmt_pop(pop)}).",
                 [star.id], [civ.id], major=self.tick > 0)
        self._prime(civ)
        return civ

    # ------------------------------------------------------------------ the tick
    def advance(self, dt: float | None = None) -> None:
        dt = dt or self.cfg.years_per_tick
        y0, y1 = self.year, self.year + dt
        for civ in self.living_civs():
            self._economy(civ, dt)
        self.year = y1
        self._flights(y0, y1)
        self._radiation(y0, y1, dt)
        self._observe(dt)
        self._life(dt)
        self._extinctions()
        self.tick += 1

    # rule 1-3: production, energy, building, population, learning
    def _economy(self, civ: Civ, dt: float) -> None:
        world = self.stars[civ.star].world
        total = sum(max(0.0, v) for v in civ.labor.values())
        if total > 1.0:
            civ.labor = {k: max(0.0, v) / total for k, v in civ.labor.items()}

        # extraction
        for m in K.EXTRACTABLE:
            p = f"extract_{m}"
            amt = min(world.deposits[m], civ.workers_m(p) * K.BASE_EXTRACT_T[m] * civ.eff(p) * dt)
            world.deposits[m] -= amt
            civ.stocks[m] += amt
            civ.experience[p] += amt

        # food
        n_here = max(1, len(self.civs_at(civ.star)))
        harvest_cap = world.biomass * K.NPP_HARVEST_FRACTION / n_here
        food = min(civ.workers_m("farm") * K.BASE_FOOD_T * civ.eff("farm"), harvest_cap)
        world.biomass = max(0.0, world.biomass - K.HARVEST_DAMAGE * food * dt)
        civ.experience["farm"] += food * dt
        need = civ.population_m * K.FOOD_NEED_T
        balance = (food - need) * dt
        if balance >= 0:
            civ.stocks["biomass"] += balance
            fed = 1.0
        else:
            draw = min(civ.stocks["biomass"], -balance)
            civ.stocks["biomass"] -= draw
            fed = (food * dt + draw) / max(need * dt, 1e-12)

        # energy
        dep = self.deployed_totals(civ)
        solar = dep["collector_m2"] * K.STARLIGHT_PJ_PER_M2_YR * civ.eff("collect") * dt
        civ.experience["collect"] += solar
        burn_frac = 1.0 - math.exp(-K.FISSILE_BURN_PER_YR * dt)
        burned = 0.0
        for o in self.civ_objects(civ, "deployed"):
            b = o.composition["fissiles"] * burn_frac
            o.composition["fissiles"] -= b
            o.built_t -= b
            burned += b
        fission = burned * K.FISSION_PJ_PER_T * civ.eff("fission")
        civ.experience["fission"] += fission
        produced = solar + fission
        civ.energy_pj = civ.energy_pj * math.exp(-K.ENERGY_DECAY_PER_YR * dt) + produced

        # building (muscle and fire cover a basic amount of construction energy)
        capacity = civ.workers_m("build") * K.BASE_BUILD_T * civ.eff("build") * dt
        free_pj = civ.population_m * 2.0 * dt
        built_total = 0.0
        for o in self.civ_objects(civ, "building"):
            if capacity <= 0:
                break
            step = min(capacity, o.material_mass - o.built_t)
            cost = step * K.BUILD_PJ_PER_T
            use_free = min(free_pj, cost)
            if cost - use_free > civ.energy_pj:
                step = (use_free + civ.energy_pj) / K.BUILD_PJ_PER_T
                cost = step * K.BUILD_PJ_PER_T
            free_pj -= min(free_pj, cost)
            civ.energy_pj -= max(0.0, cost - use_free)
            o.built_t += step
            capacity -= step
            built_total += step
            if o.complete:
                o.built_t = o.material_mass
                o.status = "ready"
                self.notify(civ, f"Assembly of #{o.id} '{o.name}' is complete.")
            if step <= 0:
                break
        civ.experience["build"] += built_total

        # population (logistic, bounded by food and room)
        cap = max(self.capacity(civ), 1e-9)
        pop = civ.population_m
        if fed >= 1.0 and pop <= cap:
            r = K.POP_GROWTH_PER_YR * (1.0 - pop / cap)
            pop *= math.exp(r * dt)
        else:
            target = min(cap, pop * min(fed, 1.0))
            pop = target + (pop - target) * math.exp(-K.POP_DECLINE_PER_YR * dt)
        civ.population_m = pop

        # passive learning: listening and living in habitats
        civ.experience["receive"] += dep["aperture_m2"] * dt
        civ.experience["life_support"] += min(pop, dep["habitat_m"]) * dt

        # leakage: a fixed fraction of the power a society uses escapes as radiation
        power_w = (produced / dt) * K.PJ / K.YEAR_S  # muscle and fire do not leak
        civ.leak_history.append((self.year, power_w * K.LEAK_FRACTION))
        civ.stats = {"food_t_yr": food, "food_need_t_yr": need, "fed": fed, "energy_pj_yr": produced / dt,
                     "solar_pj_yr": solar / dt, "fission_pj_yr": fission / dt, "built_t": built_total,
                     "capacity_m": cap, "leak_w": power_w * K.LEAK_FRACTION, **dep}

    # rule 4 + 6: motion and arrival
    def _flights(self, y0: float, y1: float) -> None:
        for obj in list(self.objects.values()):
            if obj.status == "inflight" and obj.arrive_year is not None and obj.arrive_year <= y1:
                self._arrive(obj)

    def _arrive(self, obj: SimObject) -> None:
        owner = self.civs.get(obj.owner)
        origin = self.stars[obj.star]
        target = self.stars[obj.target]
        travel = obj.arrive_year - obj.launch_year
        ls_eff = owner.eff("life_support") if owner else 1.0

        # life support during the trip
        survival = 1.0
        if obj.passengers_m > 0:
            need_v = obj.passengers_m * travel * K.LIFE_VOLATILES_T_PER_MYR / ls_eff
            need_b = obj.passengers_m * travel * K.LIFE_BIOMASS_T_PER_MYR / ls_eff
            have_v, have_b = obj.composition["volatiles"], obj.composition["biomass"]
            survival = min(1.0, have_v / need_v if need_v else 1.0, have_b / need_b if need_b else 1.0)
            obj.composition["volatiles"] = max(0.0, have_v - need_v)
            obj.composition["biomass"] = max(0.0, have_b - need_b)
            room = obj.habitat_capacity_m(ls_eff)
            survival = min(survival, room / obj.passengers_m)
            if owner:
                owner.experience["life_support"] += obj.passengers_m * travel
            obj.passengers_m *= max(0.0, survival)

        d = self.dist[origin.id][target.id]
        prefix = f"#{obj.id} '{obj.name}' of the {owner.name if owner else 'lost'} from {origin.name}"
        if obj.decelerate:
            ve = owner.eff("propulsion") if owner else K.PROCESSES["propulsion"]["base"]
            prop = P.propellant_for_burn(obj.mass, obj.speed_c, ve)
            prop = min(prop, obj.composition["volatiles"])
            e_ex = P.exhaust_energy_pj(prop, ve)
            fiss_used = min(obj.composition["fissiles"],
                            e_ex / (K.FISSION_PJ_PER_T * (owner.eff("fission") if owner else 0.01)))
            obj.composition["volatiles"] -= prop
            obj.composition["fissiles"] -= fiss_used
            if owner:
                owner.experience["propulsion"] += prop
            obj.built_t = obj.material_mass
            obj.status = "arrived"
            obj.star = target.id
            obj.speed_c = 0.0
            self._report(obj, owner, target, d, flyby=False)
            here = self.civs_at(target.id)
            for c in here:
                self.notify(c, f"An artificial object of {fmt_t(obj.mass)} arrived and slowed into our system from the "
                               f"direction of {origin.name}. Composition: {', '.join(f'{m} {fmt_t(v)}' for m, v in obj.composition.items() if v > 0)}."
                            + (f" It carries {fmt_pop(obj.passengers_m)} living beings." if obj.passengers_m > 1e-6 else "")
                            + (f' It bears an inscription: "{obj.inscription}"' if obj.inscription else ""))
            self.log("arrival", f"{prefix} decelerated into {target.name}.", [origin.id, target.id],
                     [obj.owner] + [c.id for c in here], major=bool(here) or obj.passengers_m > 0)
            if obj.passengers_m >= K.EXTINCT_BELOW_M and owner is not None:
                self._settle(obj, owner, target, survival)
            else:
                if obj.passengers_m > 0:
                    self.log("loss", f"The travellers aboard {prefix} did not survive the {travel:.0f}-year voyage.",
                             [target.id], [obj.owner], major=True)
                    obj.passengers_m = 0.0
                self._deposit(obj, target)
        else:
            ke = P.kinetic_energy_pj(obj.mass, obj.speed_c)
            self._report(obj, owner, target, d, flyby=True)
            frac = 1.0 - math.exp(-ke / K.IMPACT_SCALE_PJ)
            here = self.civs_at(target.id)
            for c in here:
                lost = c.population_m * frac
                c.population_m -= lost
                for m in c.stocks:
                    c.stocks[m] *= 1.0 - frac
                for o in self.civ_objects(c):
                    if o.status in ("deployed", "ready", "building") and self.rng.random() < frac:
                        o.status = "destroyed"
                self.notify(c, f"An object struck our world at {obj.speed_c:.3f}c from the direction of {origin.name}, "
                               f"releasing {fmt_pj(ke)}. We lost {fmt_pop(lost)} ({100 * frac:.2g}% of everything).")
            w = target.world
            if w.complexity is not None and not target.native_sapient:
                w.complexity *= 1.0 - frac
            w.biomass *= 1.0 - frac
            obj.status = "destroyed"
            obj.star = target.id
            if obj.passengers_m > 0:
                self.log("loss", f"{prefix} carried {fmt_pop(obj.passengers_m)} into {target.name} at full speed. None survived.",
                         [target.id], [obj.owner], major=True)
            major = frac > 1e-3 and bool(here)
            self.log("impact", f"{prefix} struck {target.name} at {obj.speed_c:.3f}c ({fmt_pj(ke)}"
                     + (f"; {100 * frac:.2g}% devastation" if frac > 1e-4 else "") + ").",
                     [origin.id, target.id], [obj.owner] + [c.id for c in here], major=major)

    def _deposit(self, obj: SimObject, target: Star) -> None:
        """Unmanned objects that stop at a star become part of that system."""
        w = target.world
        for m in K.EXTRACTABLE:
            w.deposits[m] += obj.composition[m]
        if obj.composition["biomass"] > 0:
            if w.complexity is None and not self.civs_at(target.id):
                w.complexity = 0.001
                self.log("panspermia", f"Life from elsewhere takes hold on the lifeless world of {target.name}.",
                         [target.id], [obj.owner], major=True)
            w.biomass = min(w.biomass + obj.composition["biomass"], max(w.biomass_cap, w.biomass))
        obj.composition = {m: 0.0 for m in K.MATERIALS}
        obj.built_t = 0.0

    def _settle(self, obj: SimObject, parent: Civ, target: Star, survival: float) -> None:
        world = target.world
        kin = next((c for c in self.civs_at(target.id) if c.species is parent.species), None)
        if kin is not None:
            self._join(obj, parent, kin, target, survival)
            return
        name = f"{parent.species.name} of {target.name}"
        civ = self.new_civ(target, obj.passengers_m, parent.species, parent=parent, name=name)
        civ.experience = dict(parent.experience)
        civ.labor = {"farm": 0.6, "build": 0.2, "extract_metals": 0.1, "extract_volatiles": 0.1}
        civ.memory = list(parent.memory[-15:])
        civ.remember(f"We are settlers from {self.stars[parent.star].name}, founded at {target.name} in year "
                     f"{self.year:.0f} by {fmt_pop(obj.passengers_m)} survivors ({100 * survival:.0f}% of those who left).")
        # the vessel becomes the settlers' first habitat; its biomass seeds their farms
        parent.object_ids.remove(obj.id)
        obj.owner = civ.id
        civ.object_ids.append(obj.id)
        obj.passengers_m = 0.0
        obj.status = "deployed"
        bio = obj.composition["biomass"]
        obj.composition["biomass"] = 0.0
        obj.built_t = obj.material_mass
        if world.complexity is None:
            world.biomass_cap = max(world.biomass_cap, K.BIOMASS_CAP_BARREN_T)
        civ.stocks["biomass"] += bio * 0.5
        world.biomass += bio * 0.5
        self._prime(civ)
        self.log("settlement", f"Settlers of the {parent.name} found a new society at {target.name} "
                 f"({fmt_pop(civ.population_m)}).", [parent.star, target.id], [parent.id, civ.id], major=True)

    def _join(self, obj: SimObject, parent: Civ, kin: Civ, target: Star, survival: float) -> None:
        """Settlers arriving where their own species already lives join that society instead of founding another."""
        arrived = obj.passengers_m
        kin.population_m += arrived
        if parent.id != kin.id:
            parent.object_ids.remove(obj.id)
            obj.owner = kin.id
            kin.object_ids.append(obj.id)
        obj.passengers_m = 0.0
        obj.status = "deployed"
        bio = obj.composition["biomass"]
        obj.composition["biomass"] = 0.0
        obj.built_t = obj.material_mass
        kin.stocks["biomass"] += bio
        self.notify(kin, f"{fmt_pop(arrived)} of our own kind arrived aboard #{obj.id} '{obj.name}' from "
                         f"{self.stars[parent.star].name} and joined us ({100 * survival:.0f}% survived the voyage).")
        self.log("settlement", f"Settlers of the {parent.name} join the {kin.name} at {target.name} "
                 f"(+{fmt_pop(arrived)}).", [parent.star, target.id], [parent.id, kin.id], major=False)

    def _report(self, obj: SimObject, owner: Civ | None, target: Star, d: float, flyby: bool) -> None:
        """An object with an aperture and a power source beams home what it sees."""
        if owner is None or obj.aperture_m2 <= 0 or obj.composition["fissiles"] <= 0:
            return
        w = target.world
        here = self.civs_at(target.id)
        parts = [f"Report from #{obj.id} '{obj.name}' {'passing through' if flyby else 'arrived at'} {target.name} "
                 f"({target.spectral}-type) in year {self.year:.0f}.",
                 f"World deposits: " + ", ".join(f"{m} {fmt_t(v)}" for m, v in w.deposits.items()) + ".",
                 f"Biosphere: {'none' if w.complexity is None else f'present, biomass {fmt_t(w.biomass)}'}."]
        for c in here:
            dep = self.deployed_totals(c)
            parts.append(f"Inhabited by the {c.name}: {fmt_pop(c.population_m)}, using ~{fmt_pj(c.stats.get('energy_pj_yr', 0))}/yr, "
                         f"{len(self.civ_objects(c, 'deployed'))} structures, aperture {fmt_num(dep['aperture_m2'])} m².")
        if not here:
            parts.append("No inhabitants.")
        power = obj.composition["fissiles"] * K.REPORT_W_PER_T_FISSILE
        gain = 1.0 + K.GAIN_PER_M2 * obj.aperture_m2
        self._emit(target.id, None, power, gain, owner.star, " ".join(parts), duration=1.0, kind="report",
                   report_for=owner.id)

    def _emit(self, origin: int, source_civ: int | None, power_w: float, gain: float, toward: int | None,
              message: str, duration: float, kind: str = "signal", report_for: int | None = None) -> Emission:
        em = Emission(self._next_em, origin, source_civ, self.year, duration, power_w, gain, toward, message, kind,
                      report_for)
        self._next_em += 1
        self.emissions.append(em)
        return em

    # rule 5: radiation propagates at c and falls off as 1/r^2
    def _radiation(self, y0: float, y1: float, dt: float) -> None:
        keep = []
        for em in self.emissions:
            r0, r1 = y0 - em.start_year, y1 - em.start_year
            for s in self.stars:
                if s.id == em.origin:
                    continue
                if em.toward is not None and s.id != em.toward:
                    continue
                d = self.dist[em.origin][s.id]
                if r0 < d <= r1:
                    self._receive(em, s, d)
            if r1 - em.duration <= self.max_dist + 1:
                keep.append(em)
            else:
                self.past_emissions.append(em)
        self.emissions = keep
        self.past_emissions = self.past_emissions[-50:]

    def _receive(self, em: Emission, star: Star, d: float) -> None:
        origin = self.stars[em.origin]
        for civ in self.civs_at(star.id):
            ap = self.deployed_totals(civ)["aperture_m2"]
            if ap <= 0:
                continue
            rx = P.received_power_w(em.power_w, em.gain, d, ap)
            s = P.snr(rx, civ.eff("receive")) * math.sqrt(max(em.duration, 0.01))
            if s < 1.0:
                continue
            fid = P.fidelity(s)
            text = P.garble(em.message, fid, self.rng)
            em.heard_by.append((civ.id, self.year, fid))
            if em.kind == "report" and em.report_for == civ.id:
                self.notify(civ, f"Telemetry received (SNR {s:.3g}): {text}")
                self.log("report", f"The {civ.name} receive a report from their object at {origin.name}.",
                         [em.origin, star.id], [civ.id])
                continue
            direction = "a beam aimed at us" if em.toward == star.id else "a broadcast"
            self.notify(civ, f"Structured signal detected from {origin.name} ({d:.1f} ly away), {direction}, "
                             f"SNR {s:.3g}, sent ~{em.start_year:.0f}. Decoded ({100 * fid:.0f}% fidelity): \"{text}\"")
            # only the first signal from a given system is history; later ones reach the inbox only
            if em.origin in civ.heard_from:
                continue
            civ.heard_from.add(em.origin)
            src = self.civs.get(em.source_civ) if em.source_civ else None
            self.log("contact", f"First contact: the {civ.name} at {star.name} receive a signal from "
                     f"{src.name if src else origin.name} ({100 * fid:.0f}% legible).",
                     [em.origin, star.id], [civ.id] + ([src.id] if src else []), major=True)

    def _observe(self, dt: float) -> None:
        """Passive observation: technosignatures (leakage) and biosignatures, both light-delayed."""
        for civ in self.living_civs():
            ap = self.deployed_totals(civ)["aperture_m2"]
            if ap <= 0:
                continue
            skill = civ.eff("receive")
            for s in self.stars:
                if s.id == civ.star:
                    continue
                d = self.dist[civ.star][s.id]
                if s.world.complexity is not None and s.id not in civ.known_biosignatures:
                    if ap * skill >= K.BIOSIG_M2_PER_LY2 * d * d:
                        civ.known_biosignatures.add(s.id)
                        self.notify(civ, f"Spectra of {s.name} ({d:.1f} ly) show the chemical signature of a living world.")
                        self.log("biosignature", f"The {civ.name} detect life at {s.name}.", [civ.star, s.id], [civ.id])
                if s.id in civ.known_technosignatures:
                    continue
                for other in self.civs.values():
                    if other.star != s.id:
                        continue
                    leak = other.leak_at(self.year - d)
                    if leak <= 0:
                        continue
                    snr = P.snr(P.received_power_w(leak, 1.0, d, ap), skill) * math.sqrt(dt)
                    if snr >= 1.0:
                        civ.known_technosignatures.add(s.id)
                        self.notify(civ, f"Persistent artificial radiation detected from {s.name} ({d:.1f} ly away): "
                                         f"roughly {fmt_num(leak)} W leaking from that system as of ~{self.year - d:.0f}. "
                                         f"Something there uses energy on an industrial scale.")
                        self.log("technosignature", f"The {civ.name} detect artificial radiation from {s.name}.",
                                 [civ.star, s.id], [civ.id, other.id], major=True)
                        break

    # rule 7: life
    def _life(self, dt: float) -> None:
        for s in self.stars:
            w = s.world
            if w.biomass > 0:
                w.biomass += K.BIOMASS_REGROWTH_PER_YR * w.biomass * (1 - w.biomass / w.biomass_cap) * dt
                w.biomass = max(0.0, w.biomass)
            if w.complexity is None or s.native_sapient:
                continue
            c = w.complexity
            c += K.LIFE_DRIFT_PER_YR * w.stability * min(1.0, w.biomass / w.biomass_cap) * dt
            c += K.LIFE_NOISE_PER_SQRT_YR * math.sqrt(dt) * self.rng.gauss(0, 1)
            if self.rng.random() < K.LIFE_EXTINCTION_PER_YR * dt:
                c *= self.rng.uniform(0.1, 0.7)
                self.log("mass extinction", f"A mass extinction strikes the biosphere of {s.name}.", [s.id])
            w.complexity = max(0.0, c)
            if w.complexity >= K.SAPIENCE_THRESHOLD and w.capacity_m > 0:
                self._spawn_native(s, age=0.0)
            elif w.capacity_m == 0 and w.complexity > 0.3:
                # seeded worlds slowly become habitable as life terraforms them
                w.capacity_m = 10 ** self.rng.uniform(2, 3.5)
                w.biomass_cap = max(w.biomass_cap, 10 ** self.rng.uniform(11, 12))

    def _extinctions(self) -> None:
        for civ in self.living_civs():
            if civ.population_m < K.EXTINCT_BELOW_M:
                civ.alive = False
                civ.death_year = self.year
                self.log("extinction", f"The {civ.name} of {self.stars[civ.star].name} are gone.", [civ.star], [civ.id],
                         major=True)

    # ------------------------------------------------------------------ misc
    def star_name(self, sid: int) -> str:
        return self.stars[sid].name

    def new_species_name(self) -> str:
        return make_name(self.rng)
