"""
Hayward black hole: pure physics, no BlackHawk.

Conventions (match BlackHawk's C code, see rH_hayward / temp_hayward):
  l  : normalized Hayward parameter, l = (3 sqrt(3) / 4) * ell / (G M), 0 <= l < 1
       (l = 1 is the extremal BH with T = 0).
  ell: physical Hayward length. In this project ell is held FIXED during evaporation,
       so l grows as M shrinks: l(M) = l0 * M0 / M, and the BH stops at the remnant
       mass M_ext = l0 * M0 (where l = 1).
"""
import numpy as np

from .constants import G, GRAM_TO_GEV


def _checkL(l):
    l = np.asarray(l, dtype=float)
    if np.any(l < 0) or np.any(l >= 1):
        raise ValueError("Hayward parameter l must satisfy 0 <= l < 1.")
    return l


def remnantMass(M0, l0):
    """Mass (same units as M0) at which a BH with initial (M0, l0) stops evaporating."""
    _checkL(l0)
    return l0 * M0


def horizonRadius(M_gram, l):
    """Outer horizon r_H in GeV^-1 (l = 0: Schwarzschild, r_H = 2GM)."""
    l = _checkL(l)
    GM = G * np.asarray(M_gram, dtype=float) * GRAM_TO_GEV  # GeV^-1
    return 2.0 / 3.0 * GM * (1.0 + 2.0 * np.cos(np.arccos(1.0 - 2.0 * l**2) / 3.0))


def hawkingTemperature(M_gram, l):
    """Hawking temperature in GeV (l = 0: 1/(8 pi G M); l -> 1: T -> 0)."""
    l = _checkL(l)
    GM = G * np.asarray(M_gram, dtype=float) * GRAM_TO_GEV
    rh = horizonRadius(M_gram, l)
    return (1.0 - 16.0 / 9.0 * l**2 * GM**2 / rh**2) / (4.0 * np.pi * rh)


def haywardMassGrid(M0, l0, n_points, x_min=1.5e-2):
    """
    Mass grid for evaporation at fixed physical ell, dense near the remnant mass.

    The grid is log-spaced in x = M / M_ext - 1, from x0 = 1/l0 - 1 (i.e. M = M0) down to
    x_min. The last point stays a factor (1 + x_min) above M_ext: at M_ext the temperature
    vanishes and the evaporation time diverges, so the remnant itself is never reached.

    Returns M (descending, same units as M0) and l(M) = l0 M0 / M = 1 / (1 + x).
    """
    if not (0 < l0 < 1):
        # l0 = 0 (Schwarzschild) has no remnant; use a log grid in M instead.
        raise ValueError("haywardMassGrid needs 0 < l0 < 1.")
    if n_points < 2:
        raise ValueError("n_points must be >= 2.")
    x0 = 1.0 / l0 - 1.0
    if not (0 < x_min < x0):
        raise ValueError(f"Need 0 < x_min < 1/l0 - 1 = {x0:.3g}.")

    M_ext = remnantMass(M0, l0)
    x = np.geomspace(x0, x_min, n_points)
    M = M_ext * (1.0 + x)
    M[0] = M0  # remove rounding: the first grid point is exactly the initial mass
    l = 1.0 / (1.0 + x)
    l[0] = l0
    return M, l