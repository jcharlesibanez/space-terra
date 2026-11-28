"""Procedural generation of the star field, worlds and species."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from . import constants as K

_SYL_A = ["ka", "ve", "tor", "ul", "sa", "rin", "mo", "ae", "zu", "ith", "ol", "ne", "dra", "ce", "ix",
          "yr", "pha", "lo", "ser", "qua", "eth", "un", "bal", "osh", "ti", "mar", "eon", "ry", "gal", "vok"]
_GREEK = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta", "Eta", "Theta", "Iota", "Kappa", "Lambda",
          "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho", "Sigma", "Tau", "Upsilon", "Phi", "Chi", "Psi", "Omega"]


def make_name(rng: random.Random, syllables: tuple[int, int] = (2, 3)) -> str:
    n = rng.randint(*syllables)
    return "".join(rng.choice(_SYL_A) for _ in range(n)).capitalize()


@dataclass
class World:
    deposits: dict[str, float]
    biomass: float
    biomass_cap: float
    complexity: float | None  # None = lifeless
    capacity_m: float  # how many (millions) the open surface can house
    stability: float

    @property
    def life(self) -> str:
        return "none" if self.complexity is None else "life"


@dataclass
class Star:
    id: int
    name: str
    pos: tuple[float, float, float]
    spectral: str
    luminosity: float
    world: World
    native_sapient: bool = False  # sapience has arisen here (from the start or later)
    civ_ids: list[int] = field(default_factory=list)


@dataclass
class Species:
    name: str
    body: str
    habitat: str
    temperament: str
    values: list[str]

    def describe(self) -> str:
        return (f"The {self.name}: {self.body}, evolved {self.habitat}. "
                f"Temperament: {self.temperament}. Cultural values: {', '.join(self.values)}.")


_BODIES = ["six-limbed endotherms", "colonial filter-feeding swarms", "tall crystalline-shelled grazers",
           "burrowing tool-users with echolocation", "winged predators", "slow, long-lived arboreal thinkers",
           "amphibious tentacled foragers", "radially symmetric tide-pool dwellers", "furred pack hunters",
           "photosynthetic semi-mobile beings", "armored ice-sea divers", "gliding gas-bladder drifters"]
_HABITATS = ["in deep oceans", "on wind-scoured plateaus", "in a world-spanning forest", "around volcanic vents",
             "on a tidally locked twilight band", "in vast cave networks", "on an archipelago world",
             "on frozen tundra", "in humid river deltas", "under a perpetually clouded sky"]
_TEMPERS = ["cautious and consensus-driven", "curious and restless", "proud and competitive", "patient and contemplative",
            "fearful of the unknown", "playful and experimental", "hierarchical and disciplined",
            "communal and generous", "secretive and suspicious", "ambitious and expansionist"]
_VALUES = ["survival of the lineage", "knowledge for its own sake", "harmony with the homeworld", "glory",
           "the beauty of mathematics", "ancestor memory", "freedom", "order", "kinship", "trade and exchange",
           "solitude", "craftsmanship", "honesty", "endurance", "the sacredness of life", "mastery of energy"]


def make_species(rng: random.Random) -> Species:
    return Species(
        name=make_name(rng, (2, 3)) + rng.choice(["i", "ans", "ar", "en", "ites", "oi"]),
        body=rng.choice(_BODIES),
        habitat=rng.choice(_HABITATS),
        temperament=rng.choice(_TEMPERS),
        values=rng.sample(_VALUES, 3),
    )


def _lognormal(rng: random.Random, lo: float, hi: float) -> float:
    return 10 ** rng.uniform(math.log10(lo), math.log10(hi))


def make_world(rng: random.Random, spectral: str, life: str) -> World:
    stability = K.SPECTRAL_TYPES[spectral]["stability"] * rng.uniform(0.6, 1.0)
    deposits = {
        "volatiles": _lognormal(rng, 1e9, 1e12),
        "silicates": _lognormal(rng, 1e11, 1e13),
        "metals": _lognormal(rng, 1e9, 1e11),
        "fissiles": _lognormal(rng, 1e4, 1e6),
    }
    if life == "none":
        return World(deposits, 0.0, K.BIOMASS_CAP_BARREN_T, None, 0.0, stability)
    cap = _lognormal(rng, 3e11, 3e12)
    complexity = rng.uniform(0.05, 0.75) if life == "primitive" else K.SAPIENCE_THRESHOLD
    return World(deposits, cap * rng.uniform(0.7, 1.0), cap, complexity,
                 capacity_m=_lognormal(rng, 2e3, 2e4), stability=stability)


def generate_stars(rng: random.Random, n: int, mix: dict[str, float]) -> tuple[list[Star], list[str]]:
    """Returns stars and their life assignment ('sapient' | 'primitive' | 'none')."""
    radius = K.region_radius_ly(n)
    positions: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
    tries = 0
    while len(positions) < n:
        tries += 1
        p = (rng.uniform(-radius, radius), rng.uniform(-radius, radius), rng.uniform(-radius, radius))
        if math.dist(p, (0, 0, 0)) > radius:
            continue
        sep = K.MIN_SEPARATION_LY if tries < 50_000 else 0.3
        if all(math.dist(p, q) >= sep for q in positions):
            positions.append(p)

    # life assignment: guarantee at least one sapient world
    total = sum(mix.values()) or 1.0
    n_sap = max(1, round(n * mix.get("sapient", 0) / total))
    n_pri = round(n * mix.get("primitive", 0) / total)
    n_pri = min(n_pri, n - n_sap)
    lives = ["sapient"] * n_sap + ["primitive"] * n_pri + ["none"] * (n - n_sap - n_pri)
    rng.shuffle(lives)

    types = list(K.SPECTRAL_TYPES)
    weights = [K.SPECTRAL_TYPES[t]["w"] for t in types]
    used: set[str] = set()
    stars = []
    for i, (pos, life) in enumerate(zip(positions, lives)):
        spectral = rng.choices(types, weights)[0]
        if life != "none" and spectral == "A":
            spectral = "G"
        name = make_name(rng)
        while name in used:
            name = make_name(rng)
        used.add(name)
        if rng.random() < 0.3:
            name = f"{rng.choice(_GREEK)} {name}"
        lum = K.SPECTRAL_TYPES[spectral]["lum"] * rng.uniform(0.7, 1.3)
        stars.append(Star(i, name, pos, spectral, lum, make_world(rng, spectral, life), life == "sapient"))
    return stars, lives
