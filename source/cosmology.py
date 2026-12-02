from functools import cache
import warnings

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from source.constants import GEV_TO_S, MPL, TRH
from source.paths import GEFF_FILE  # absolute path, independent of the working directory

# ---------------------------------------------------------------------------
# Conventions (same names as in the rest of the project):
#   T        : bath temperature in GeV
#   MPL      : REDUCED Planck mass, 2.435e18 GeV  (H = sqrt(rho / (3 MPL^2)))
#   GEV_TO_S : hbar = 6.582119569e-25 GeV*s. Multiplying converts
#              GeV^-1 -> s  and  1/s -> GeV (both are the same factor).
#   TRH      : temperature at which the PBHs are assumed to exist, i.e. BH age tau = 0
#   GEFF_FILE: columns are  T [GeV] | h_eff (entropy d.o.f.) | g_eff (energy d.o.f.)
# ---------------------------------------------------------------------------


@cache
def _load_table():
    """Read the d.o.f. table once and build smooth interpolators in ln T."""
    # comment="#" lets the file contain commented header lines
    data = pd.read_csv(GEFF_FILE, sep=r"\s+", header=None, comment="#")
    arr = data.iloc[:, :3].to_numpy(dtype=float)

    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{GEFF_FILE}: table contains NaN/inf entries")
    if np.any(arr <= 0):
        raise ValueError(f"{GEFF_FILE}: T, h_eff and g_eff must all be positive")

    arr = arr[np.argsort(arr[:, 0])]
    T, h, g = arr[:, 0], arr[:, 1], arr[:, 2]
    if np.any(np.diff(T) <= 0):
        raise ValueError(f"{GEFF_FILE}: duplicate temperatures in the table")

    lnT = np.log(T)
    # Interpolate ln(h), ln(g) against ln(T) with a monotonicity-preserving cubic
    # (PCHIP): the result is C^1, so d ln h / d ln T is continuous, which a
    # linear np.interp does not give (its slope jumps at every table node).
    ln_h = PchipInterpolator(lnT, np.log(h))
    ln_g = PchipInterpolator(lnT, np.log(g))
    dln_h = ln_h.derivative()  # d ln h / d ln T, exact derivative of the interpolant
    return lnT[0], lnT[-1], ln_h, ln_g, dln_h


def _as_T(T):
    """Validate temperatures and return them as a float array."""
    T = np.asarray(T, dtype=float)
    if not np.all(np.isfinite(T)) or np.any(T <= 0):
        raise ValueError("Temperatures must be finite and positive (GeV).")
    return T


def _clipped_lnT(T):
    """ln T clipped to the table range (constant extrapolation, like np.interp).
    Below the table (T < ~20 eV) h_eff and g_eff really are constant. Above
    the table, a constant is only right if the table reaches the full SM value,
    so we warn."""
    lo, hi, *_ = _load_table()
    lnT = np.log(_as_T(T))
    if np.any(lnT > hi * (1 + 1e-12)):
        warnings.warn(
            f"T = {np.exp(np.max(lnT)):.3e} GeV is above the top of the table "
            f"({np.exp(hi):.3e} GeV); using the last tabulated value."
        )
    return np.clip(lnT, lo, hi)


def geff(T):
    """Energy-density d.o.f. g_rho(T): rho = pi^2/30 * geff * T^4."""
    _, _, _, ln_g, _ = _load_table()
    return np.exp(ln_g(_clipped_lnT(T)))


def heff(T):
    """Entropy d.o.f. h_eff(T) (= g_s): s = 2 pi^2/45 * heff * T^3."""
    _, _, ln_h, _, _ = _load_table()
    return np.exp(ln_h(_clipped_lnT(T)))


def dlnh_dlnT(T):
    """d ln h_eff / d ln T (analytic derivative of the interpolant, 0 outside the table)."""
    lo, hi, _, _, dln_h = _load_table()
    lnT = np.log(_as_T(T))
    inside = (lnT >= lo) & (lnT <= hi)
    return np.where(inside, dln_h(np.clip(lnT, lo, hi)), 0.0)


def _entropy_factor(T):
    """1 + T h'/(3h) = 1 + (1/3) d ln h / d ln T. Must be > 0 (T falls as the universe expands)."""
    f = 1.0 + dlnh_dlnT(T) / 3.0
    if np.any(f <= 0):
        raise ValueError(
            "1 + T h'/(3h) <= 0: h_eff(T) table is too steep or non-physical here."
        )
    return f


def rho(T):
    """Radiation energy density in GeV^4 (uses g_rho, NOT h_eff)."""
    return np.pi**2 / 30 * geff(T) * _as_T(T) ** 4


def s(T):
    """Entropy density in GeV^3 (uses h_eff, NOT g_rho)."""
    return 2 * np.pi**2 / 45 * heff(T) * _as_T(T) ** 3


def H(T):
    """Hubble rate in GeV. Bath only: valid while PBHs/matter do not contribute to H."""
    return np.sqrt(rho(T) / (3 * MPL**2))


def dTdt(T):
    """dT/dt in GeV^2 (negative: the bath cools). From entropy conservation s a^3 = const:
        dT/dt = -H T / (1 + T h'/(3h))"""
    T = _as_T(T)
    return -H(T) * T / _entropy_factor(T)


def absdtdT(T):
    """|dt/dT| = (1 + T h'/(3h)) / (H T) in GeV^-2, the Jacobian from t to T."""
    T = _as_T(T)
    return _entropy_factor(T) / (H(T) * T)


def computeTau(T_min, n_points=4000):
    """
    BH age tau(T) = t(T) - t(TRH) in seconds on a log-spaced grid T_min ... TRH.

    tau(T) = int_T^TRH dT' |dt/dT'| = int (1 + T h'/(3h)) / H  d ln T'
    The integral is accumulated starting at TRH, so tau is a sum of positive
    terms and stays accurate right below TRH (subtracting 'total - partial'
    would lose all digits there).

    Returns (T ascending, tau in s); tau[-1] = 0 at T = TRH.
    """
    if not (0 < T_min < TRH):
        raise ValueError("Need 0 < T_min < TRH.")
    if n_points < 2:
        raise ValueError("n_points must be >= 2.")

    lnT = np.linspace(np.log(T_min), np.log(TRH), n_points)  # ascending
    T = np.exp(lnT)

    integrand = _entropy_factor(T) / H(T)  # GeV^-1 per unit d ln T

    # reversed lnT is decreasing -> increments negative -> minus sign makes them positive
    cum = -cumulative_trapezoid(integrand[::-1], lnT[::-1], initial=0.0)
    tau = cum[::-1] * GEV_TO_S  # GeV^-1 -> s (tau[-1] is exactly 0)
    return T, tau


def integrateBHYield(T, Gamma, Y_PBH, Gamma_in_per_s=True):
    """
    Yield of chi from BH evaporation, no collision term:

        Y_chi(T) = Y_PBH * int_T^TRH Gamma(T') |dt/dT'| dT'
                 = Y_PBH * int Gamma * |dt/dT| * T  d ln T'

    T      : temperature grid (GeV); its maximum must be TRH
             (use the grid returned by computeTau)
    Gamma  : chi emission rate PER BH, evaluated at the BH age tau(T) on the SAME grid
             (1/s if Gamma_in_per_s else GeV)
    Y_PBH  : n_PBH/s at TRH

    Returns (Y_final, T ascending, Y_cum). Y_cum[i] is the yield accumulated
    from TRH down to T[i]; Y_cum[0] = Y_final and Y_cum[-1] = 0.
    """
    T = _as_T(T)
    Gamma = np.asarray(Gamma, dtype=float)
    if T.shape != Gamma.shape or T.ndim != 1:
        raise ValueError("T and Gamma must be 1D arrays of the same length.")
    if not np.all(np.isfinite(Gamma)):
        raise ValueError("Gamma contains NaN/inf.")
    if np.any(Gamma < 0):
        raise ValueError("Gamma has negative entries (emission rates must be >= 0).")

    order = np.argsort(T)
    T, Gamma = T[order], Gamma[order]
    if not np.isclose(T[-1], TRH, rtol=1e-6):
        raise ValueError(
            f"Highest grid temperature ({T[-1]:.6g} GeV) is not TRH ({TRH:.6g} GeV); "
            "the integral is accumulated from the top of the grid."
        )

    if Gamma_in_per_s:
        Gamma = Gamma * GEV_TO_S  # 1/s -> GeV

    lnT = np.log(T)
    # Gamma [GeV] * |dt/dT| [GeV^-2] * T [GeV] = dimensionless, per d ln T
    integrand = Gamma * absdtdT(T) * T

    cum = -cumulative_trapezoid(integrand[::-1], lnT[::-1], initial=0.0)[::-1]
    Y_cum = Y_PBH * cum
    return Y_cum[0], T, Y_cum