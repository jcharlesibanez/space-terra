"""Objects are nothing more than bags of materials. What they can do follows from what they contain."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import constants as K


def empty_stock() -> dict[str, float]:
    return {m: 0.0 for m in K.MATERIALS}


@dataclass
class SimObject:
    id: int
    name: str
    owner: int  # civ id
    star: int  # star where it currently is (or departed from)
    composition: dict[str, float]
    built_t: float = 0.0  # assembly progress, tonnes
    status: str = "building"  # building | ready | deployed | inflight | arrived | destroyed
    passengers_m: float = 0.0
    inscription: str = ""
    # flight
    target: int | None = None
    origin: int | None = None  # star it was launched from
    launch_year: float | None = None
    arrive_year: float | None = None
    speed_c: float = 0.0
    decelerate: bool = False
    reserved_life_volatiles: float = 0.0
    reserved_life_biomass: float = 0.0
    history: list[str] = field(default_factory=list)

    # --- derived properties ---------------------------------------------------
    @property
    def material_mass(self) -> float:
        return sum(self.composition.values())

    @property
    def mass(self) -> float:
        return self.material_mass + self.passengers_m * K.PASSENGER_T_PER_M

    @property
    def complete(self) -> bool:
        return self.built_t >= self.material_mass - 1e-9

    @property
    def collector_m2(self) -> float:
        return self.composition["silicates"] * K.COLLECTOR_M2_PER_T

    @property
    def aperture_m2(self) -> float:
        return self.composition["metals"] * K.APERTURE_M2_PER_T

    def habitat_capacity_m(self, life_support_eff: float) -> float:
        structure = 2.0 * min(self.composition["metals"], self.composition["volatiles"])
        return structure * min(K.HABITAT_LS_CAP, life_support_eff) / K.HABITAT_T_PER_M

    def describe(self, life_support_eff: float = 1.0) -> str:
        comp = ", ".join(f"{m} {fmt_t(v)}" for m, v in self.composition.items() if v > 0) or "empty"
        caps = []
        if self.collector_m2:
            caps.append(f"collector {fmt_num(self.collector_m2)} m²")
        if self.aperture_m2:
            caps.append(f"aperture {fmt_num(self.aperture_m2)} m²")
        hab = self.habitat_capacity_m(life_support_eff)
        if hab > 0:
            caps.append(f"habitat for {fmt_pop(hab)}")
        if self.passengers_m:
            caps.append(f"carrying {fmt_pop(self.passengers_m)}")
        if self.inscription:
            caps.append(f'inscribed "{self.inscription[:60]}"')
        status = self.status
        if status == "building":
            status = f"building {100 * self.built_t / max(self.material_mass, 1e-9):.0f}%"
        return f"#{self.id} '{self.name}' [{status}] total {fmt_t(self.mass)} ({comp})" + (
            f"; {'; '.join(caps)}" if caps else ""
        )


# --- formatting helpers used by prompts/UI ------------------------------------------


def fmt_num(x: float) -> str:
    if x == 0:
        return "0"
    ax = abs(x)
    if ax >= 1e15 or ax < 1e-3:
        return f"{x:.2e}"
    for div, suf in ((1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k")):
        if ax >= div:
            return f"{x / div:.3g}{suf}"
    return f"{x:.3g}"


def fmt_t(x: float) -> str:
    return f"{fmt_num(x)} t"


def fmt_pj(x: float) -> str:
    return f"{fmt_num(x)} PJ"


def fmt_pop(m: float) -> str:
    n = m * 1e6
    if n >= 1e9:
        return f"{n / 1e9:.3g} billion"
    if n >= 1e6:
        return f"{n / 1e6:.3g} million"
    if n >= 1e3:
        return f"{n / 1e3:.3g} thousand"
    return f"{n:.0f} individuals"
