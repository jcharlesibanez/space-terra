"""Civilization state. A civ is a population at one star with stocks, objects and skills."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import constants as K
from .galaxy import Species
from .materials import empty_stock
from .physics import wright

LABOR_KEYS = ("farm", "build", "extract_volatiles", "extract_silicates", "extract_metals", "extract_fissiles")


@dataclass
class Civ:
    id: int
    name: str
    species: Species
    star: int
    founded_year: float
    population_m: float
    parent: int | None = None
    alive: bool = True
    stocks: dict[str, float] = field(default_factory=empty_stock)
    energy_pj: float = 0.0
    labor: dict[str, float] = field(default_factory=lambda: {"farm": 0.85, "build": 0.05,
                                                              "extract_silicates": 0.05, "extract_metals": 0.05})
    experience: dict[str, float] = field(default_factory=lambda: {p: 0.0 for p in K.PROCESSES})
    object_ids: list[int] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    inbox: list[str] = field(default_factory=list)
    last_turn: dict = field(default_factory=dict)
    turn_history: list[dict] = field(default_factory=list)
    known_technosignatures: set[int] = field(default_factory=set)  # star ids
    known_biosignatures: set[int] = field(default_factory=set)
    heard_from: set[int] = field(default_factory=set)  # star ids whose deliberate signals we have decoded
    # rolling stats from the last tick (per year)
    stats: dict[str, float] = field(default_factory=dict)
    leak_history: list[tuple[float, float]] = field(default_factory=list)  # (year, watts)
    death_year: float | None = None

    # --- skills -------------------------------------------------------------------
    def x(self, process: str) -> float:
        return self.experience[process] / K.PROCESSES[process]["k"]

    def eff(self, process: str) -> float:
        p = K.PROCESSES[process]
        own = self.x(process)
        others = sum(self.x(q) for q in K.PROCESSES if q != process)
        return wright(own + K.SPILLOVER * others, p["base"], p["b"], p["cap"])

    def skills(self) -> dict[str, float]:
        return {p: self.eff(p) for p in K.PROCESSES}

    def workers_m(self, key: str) -> float:
        return self.population_m * K.LABOR_FRACTION * self.labor.get(key, 0.0)

    def leak_at(self, year: float) -> float:
        """Leakage power this civ was emitting at a given (past) year. Binary search on history."""
        h = self.leak_history
        if not h or year < h[0][0]:
            return 0.0
        lo, hi = 0, len(h) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if h[mid][0] <= year:
                lo = mid
            else:
                hi = mid - 1
        return h[lo][1]

    def remember(self, note: str, limit: int = 30) -> None:
        self.memory.append(note)
        if len(self.memory) > limit:
            self.memory = self.memory[-limit:]
