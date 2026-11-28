"""Pure physics helpers. No simulation state lives here."""

from __future__ import annotations

import math
import random

from . import constants as K


def gamma(beta: float) -> float:
    return 1.0 / math.sqrt(1.0 - beta * beta)


def kinetic_energy_pj(mass_t: float, beta: float) -> float:
    """Relativistic kinetic energy (gamma - 1) m c^2, in PJ."""
    return (gamma(beta) - 1.0) * mass_t * K.MC2_PJ_PER_T


def rocket_mass_ratio(beta: float, exhaust_c: float) -> float:
    """Relativistic rocket: m0/m1 = exp(rapidity / v_exhaust)."""
    return math.exp(math.atanh(beta) / exhaust_c)


def propellant_for_burn(total_mass_t: float, beta: float, exhaust_c: float) -> float:
    """Propellant that a vehicle of total (wet) mass must expel to change speed by beta."""
    ratio = rocket_mass_ratio(beta, exhaust_c)
    return total_mass_t * (1.0 - 1.0 / ratio)


def exhaust_energy_pj(propellant_t: float, exhaust_c: float) -> float:
    """Energy carried away by the exhaust (relativistic KE of the propellant)."""
    return kinetic_energy_pj(propellant_t, exhaust_c)


def distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.dist(a, b)


def received_power_w(power_w: float, gain: float, distance_ly: float, aperture_m2: float) -> float:
    """Inverse-square law: power collected by an aperture at a distance."""
    d_m = max(distance_ly, 1e-6) * K.LY_M
    flux = power_w * gain / (4.0 * math.pi * d_m * d_m)
    return flux * aperture_m2


def snr(received_w: float, receive_skill: float) -> float:
    return received_w / (K.NOISE_FLOOR_W / receive_skill)


def fidelity(snr_value: float) -> float:
    """0 at SNR 1 (barely detected), 1 at FULL_FIDELITY_SNR."""
    if snr_value <= 1.0:
        return 0.0
    return min(1.0, math.log10(snr_value) / math.log10(K.FULL_FIDELITY_SNR))


def garble(text: str, fid: float, rng: random.Random) -> str:
    """Replace characters by noise with probability (1 - fidelity). Spaces survive."""
    if fid >= 1.0:
        return text
    out = []
    for ch in text:
        if ch == " " or rng.random() < fid:
            out.append(ch)
        else:
            out.append("░")
    return "".join(out)


def wright(cumulative_x: float, base: float, b: float, cap: float) -> float:
    return min(cap, base * (1.0 + max(0.0, cumulative_x)) ** b)
