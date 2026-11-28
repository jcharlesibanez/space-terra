"""Every tunable number in the simulation lives here.

Units used throughout the sim:
    time        years
    distance    light-years (ly)
    speed       fraction of c   (so light travels 1 ly / yr)
    mass        tonnes (t)
    energy      petajoules (PJ = 1e15 J)
    population  millions of individuals (M)
    power       watts (W) -- only for radiation
"""

from __future__ import annotations

import math

# --- physical constants -------------------------------------------------------
C_M_S = 2.99792458e8
LY_M = 9.4607e15
YEAR_S = 3.15576e7
PJ = 1e15
MC2_PJ_PER_T = 1000.0 * C_M_S**2 / PJ  # ~89,875 PJ of rest energy per tonne
FISSION_PJ_PER_T = 82_000.0  # complete fission of 1 t of fissile material
STARLIGHT_PJ_PER_M2_YR = 1361.0 * YEAR_S / PJ  # habitable-zone flux, per m^2 per year

MATERIALS: tuple[str, ...] = ("volatiles", "silicates", "metals", "fissiles", "biomass")
EXTRACTABLE: tuple[str, ...] = ("volatiles", "silicates", "metals", "fissiles")

# --- rule 1: conservation / what materials do -----------------------------------
COLLECTOR_M2_PER_T = 1000.0  # deployed silicate thin film
APERTURE_M2_PER_T = 100.0  # deployed or carried metal acting as antenna / aperture
HABITAT_T_PER_M = 1e8  # structure tonnes per million residents (before life-support skill)
HABITAT_LS_CAP = 20.0  # life-support skill improves habitat density at most this much
FISSILE_BURN_PER_YR = 0.05  # fraction of deployed fissiles consumed per year
BUILD_PJ_PER_T = 0.002  # energy to assemble one tonne
ENERGY_DECAY_PER_YR = 0.02  # stored energy leaks away

# --- rule 2: learning by doing (Wright's law with spillover) ---------------------
# eff = min(cap, base * (1 + x_eff) ** b), x = cumulative / k,
# x_eff = x_own + SPILLOVER * sum(x_other)
SPILLOVER = 0.05
PROCESSES: dict[str, dict[str, float]] = {
    # name                base     k        b      cap     meaning of eff
    "extract_volatiles": dict(base=1.0, k=1e8, b=0.45, cap=500.0),  # multiplier on base rate
    "extract_silicates": dict(base=1.0, k=1e8, b=0.45, cap=500.0),
    "extract_metals": dict(base=1.0, k=2e7, b=0.45, cap=500.0),
    "extract_fissiles": dict(base=1.0, k=2e4, b=0.45, cap=500.0),
    "farm": dict(base=1.0, k=1e10, b=0.35, cap=40.0),
    "build": dict(base=1.0, k=1e7, b=0.45, cap=1000.0),
    "collect": dict(base=0.02, k=1e4, b=0.35, cap=0.45),  # fraction of starlight -> energy
    "fission": dict(base=0.01, k=1e5, b=0.4, cap=0.9),  # fraction of fission energy captured
    "launch": dict(base=0.01, k=1e4, b=0.4, cap=0.5),  # home energy -> kinetic energy
    "propulsion": dict(base=0.002, k=1e5, b=0.35, cap=0.1),  # exhaust velocity, fraction of c
    "emit": dict(base=0.05, k=1e3, b=0.4, cap=0.8),  # energy -> radiated power
    "receive": dict(base=1.0, k=1e7, b=0.5, cap=1e4),  # divides receiver noise floor
    "life_support": dict(base=1.0, k=10.0, b=0.5, cap=200.0),  # recycling factor
}

# base rates per million workers per year (multiplied by eff)
BASE_EXTRACT_T: dict[str, float] = {
    "volatiles": 2e5,
    "silicates": 3e5,
    "metals": 5e4,
    "fissiles": 50.0,
}
BASE_BUILD_T = 1e5
BASE_FOOD_T = 1.4e6  # food per million farmers per year
FOOD_NEED_T = 5e5  # food per million people per year
LABOR_FRACTION = 0.5  # share of population that works

# --- rule 3: population ---------------------------------------------------------
POP_GROWTH_PER_YR = 0.02
POP_DECLINE_PER_YR = 0.08
EXTINCT_BELOW_M = 1e-4  # 100 individuals

# --- rule 4: motion -------------------------------------------------------------
MAX_SPEED_C = 0.99
PASSENGER_T_PER_M = 1e5  # mass of a million travellers (bodies + personal kit)
LIFE_VOLATILES_T_PER_MYR = 1e6  # per million person-years, before recycling
LIFE_BIOMASS_T_PER_MYR = 5e5

# --- rule 5: radiation ----------------------------------------------------------
NOISE_FLOOR_W = 1e-21  # receiver noise before 'receive' skill
GAIN_PER_M2 = 100.0  # beam gain per m^2 of transmitting aperture
LEAK_FRACTION = 1e-5  # share of a civ's power use that leaks as detectable radiation
FULL_FIDELITY_SNR = 100.0  # SNR at which messages arrive intact
BIOSIG_M2_PER_LY2 = 1e4  # aperture*skill needed to see biosignatures at distance d
REPORT_W_PER_T_FISSILE = 1e6  # transmit power of an arriving object's report beacon

# --- rule 6: arrival ------------------------------------------------------------
IMPACT_SCALE_PJ = 1e8  # ~ dinosaur-killer; damage fraction = 1 - exp(-E / scale)

# --- rule 7: life ---------------------------------------------------------------
LIFE_DRIFT_PER_YR = 2.0e-4  # mean complexity gain per year on an ideal world
LIFE_NOISE_PER_SQRT_YR = 3.0e-3
LIFE_EXTINCTION_PER_YR = 2.0e-5
SAPIENCE_THRESHOLD = 1.0
BIOMASS_REGROWTH_PER_YR = 0.1  # logistic regrowth rate (also net primary productivity)
BIOMASS_CAP_BARREN_T = 1e8  # enclosed agriculture on a lifeless world
NPP_HARVEST_FRACTION = 0.1  # max fraction of biomass harvestable per year
HARVEST_DAMAGE = 0.2  # biomass destroyed per tonne of food taken (the rest is regrowth)

# --- galaxy ---------------------------------------------------------------------
STAR_DENSITY_PER_LY3 = 0.004
MIN_SEPARATION_LY = 1.5
SPECTRAL_TYPES: dict[str, dict[str, float]] = {
    #     weight  luminosity  life stability   (hex colour, warm -> deep red)
    "A": dict(w=0.02, lum=20.0, stability=0.3),
    "F": dict(w=0.04, lum=3.0, stability=0.8),
    "G": dict(w=0.08, lum=1.0, stability=1.0),
    "K": dict(w=0.16, lum=0.4, stability=1.0),
    "M": dict(w=0.70, lum=0.04, stability=0.6),
}
STAR_COLORS = {"A": "#ffe4e4", "F": "#ffc4c0", "G": "#ff9c90", "K": "#ff6a58", "M": "#d8352a"}


def region_radius_ly(n_stars: int) -> float:
    """Radius of a sphere that holds n stars at realistic local density."""
    return (3.0 * n_stars / (4.0 * math.pi * STAR_DENSITY_PER_LY3)) ** (1.0 / 3.0)
