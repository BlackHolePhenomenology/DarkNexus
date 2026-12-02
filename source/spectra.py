"""
Integrals over BlackHawk spectra: energy integrals (rates) and time integrals (numbers).
No file access and no cosmology here.

Units: E in GeV; spectra in GeV^-1 s^-1 (per BH, for a Dirac distribution normalized to
1 BH per cm^3, see blackhawk_interface); times in s.
"""

import warnings

import numpy as np
from scipy.integrate import trapezoid
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from .constants import GEV_TO_GRAM


def _energyIntegral(E, F):
    """
    int F dE along the last axis of F, done as int (E F) d ln E with the trapezoid rule.
    """
    E = np.asarray(E, dtype=float)
    F = np.asarray(F, dtype=float)
    if E.ndim != 1 or F.shape[-1] != len(E):
        raise ValueError("Energy axis of the spectrum does not match E.")
    if np.any(E <= 0) or np.any(np.diff(E) <= 0):
        raise ValueError("Energies must be positive and strictly increasing.")
    return trapezoid(F * E, np.log(E), axis=-1)


def checkEnergyCoverage(E, F, rel_tol=1e-4, label=""):
    """
    Warn if the energy grid cuts off a relevant part of the spectrum.

    Criterion: the integrand per d ln E, E * F, must be small at both ends of the grid
    compared to its maximum. This is the problem that made dM/dt collapse at low masses
    when Emax was too small (T_H grows as M falls; for Hayward near l -> 1, T_H -> 0 and
    Emin becomes the problem instead).
    """
    E = np.asarray(E, dtype=float)
    w = np.asarray(F, dtype=float) * E
    if w.ndim == 1:
        w = w[None, :]
    peak = w.max(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        low = np.where(peak > 0, w[:, 0] / peak, 0.0)
        high = np.where(peak > 0, w[:, -1] / peak, 0.0)
    if np.any(low > rel_tol):
        warnings.warn(
            f"{label}: spectrum not negligible at Emin = {E[0]:.3g} GeV "
            f"(edge/peak = {low.max():.1e}); lower Emin."
        )
    if np.any(high > rel_tol):
        warnings.warn(
            f"{label}: spectrum not negligible at Emax = {E[-1]:.3g} GeV "
            f"(edge/peak = {high.max():.1e}); raise Emax."
        )


def calcdNdtArray(energy_steps, number_matrix):
    """Emission rate dN/dt [s^-1] for every row (time or mass) of d2N/dEdt[row, energy]."""
    return _energyIntegral(energy_steps, number_matrix)


def integratedNdt(t, dNdt):
    """Total number N = int dN/dt dt over the full time range."""
    t = np.asarray(t, dtype=float)
    dNdt = np.asarray(dNdt, dtype=float)
    if t.shape != dNdt.shape or len(t) < 2:
        raise ValueError("t and dNdt must have the same length (>= 2).")
    if np.any(np.diff(t) <= 0):
        raise ValueError(
            "t must be strictly increasing (run utils.trimSpectrumData first)."
        )
    # The spline in linear t agrees with the trapezoid rule to ~1e-3 on BlackHawk's time grid.
    return CubicSpline(t, dNdt).integrate(t[0], t[-1]).item()


def integrateSpectrum(E, t, N):
    """Total number of particles emitted per BH over the time table: int dt int dE N."""
    return integratedNdt(t, calcdNdtArray(E, N))


def calcInstantaneousdMdt(spectra, check_coverage=True):
    """
    |dM/dt| in g/s from an instantaneous PRIMARY spectra table
    (column 0 = energy [GeV], other columns = all emitted species).

    Energy conservation: |dM/dt| = sum_species int E d2N/dEdt dE. All species must be in the
    table, including the DM and (if enabled) the graviton; secondary spectra do not conserve
    energy and must not be used here.
    """
    E = spectra.iloc[:, 0].to_numpy(dtype=float)
    total = spectra.iloc[:, 1:].sum(axis=1).to_numpy(dtype=float)  # GeV^-1 s^-1
    if check_coverage:
        checkEnergyCoverage(E, E * total, label="dM/dt")  # power spectrum E * dN/dE
    power = _energyIntegral(E, E * total)  # GeV/s
    return float(power) * GEV_TO_GRAM  # g/s


def cumulativeEmission(t, dNdt):
    """N(t_k) = int_0^{t_k} Gamma dt per BH, on the BH-age grid of the mass grid."""
    if np.any(np.diff(t) <= 0):
        raise ValueError("BH ages must be strictly increasing.")
    return cumulative_trapezoid(dNdt, t, initial=0.0)
