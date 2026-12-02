"""
PBH abundance: from the DM fraction f_PBH today to the PBH density at formation (TRH).
"""

import numpy as np

from .constants import GRAM_TO_GEV, RHO_DM0, S0, TRH, T_UNIVERSE
from .cosmology import s
from .blackhawk_interface import prepareBlackHawkParameterFile
from .hayward import haywardMassGrid, remnantMass
from .evaporation import calcHaywardSpectra, extractSpectrumData, calcTimeDependence
from .spectra import calcdNdtArray, cumulativeEmission
from .utils import trimSpectrumData

N_GRID = 500  # BlackHawk runs (one per grid mass)
TAIL_TOL = (
    1e-3  # allowed fraction of particles emitted beyond the last grid point (estimate)
)


def calcPBHYield(M_today_gram, fPBH):
    """
    Y_PBH = n_PBH / s, conserved from TRH to today (no PBH formation/merging, no entropy injection).

    M_today_gram: mass of ONE PBH TODAY in g. For a Hayward BH that has finished evaporating
        by today this is the remnant mass l0 * M0, not the initial mass.
    """
    if M_today_gram <= 0 or not (0 < fPBH):
        raise ValueError("Need M_today > 0 and fPBH > 0.")
    n_today = fPBH * RHO_DM0 / (M_today_gram * GRAM_TO_GEV)  # GeV^3
    return (
        n_today / S0
    )  # S0 uses h_eff = 3.909 exactly (a table lookup at T0 clamps to ~3.914)


def calcInitialnPBH(M_today_gram, fPBH):
    """PBH number density at T = TRH in GeV^3 (multiply by GEV3_TO_CM3 for cm^-3)."""
    return calcPBHYield(M_today_gram, fPBH) * s(TRH)


def computeEvaporationDMYield(mdm, mPBH, l0, fPBH, exportSpectrum=False):
    prepareBlackHawkParameterFile(mdm)

    # 1) evaporation: spectra on the mass grid -> Gamma(M), dM/dt(M) -> t(M)
    M, l = haywardMassGrid(mPBH, l0, N_GRID)
    folders = calcHaywardSpectra(M, l)
    E, N, dMdt = extractSpectrumData("DM", folders)
    t_full = calcTimeDependence(M, dMdt)  # s, BH age at each grid mass, t[0] = 0

    still_evaporating = t_full[-1] > T_UNIVERSE
    if still_evaporating:
        M_today = np.interp(T_UNIVERSE, t_full, M)
    else:
        M_today = remnantMass(mPBH, l0)

    # 2) DM emitted per BH up to today
    E, t, N, dMdt = trimSpectrumData(E, t_full, N, dMdt, mdm)
    dNdt = calcdNdtArray(E, N)  # DM particles per BH per s at each grid mass

    N_cum = cumulativeEmission(t, dNdt)
    N_tot = N_cum[-1]
    # Near the remnant Gamma falls steeply; Gamma * t at the last point estimates what
    # one more e-fold in time would add.
    age = t[-1] / T_UNIVERSE
    tail = -1
    if N_tot != 0:
        tail = dNdt[-1] * t[-1] / N_tot
        print(
            f"DM particles per BH: {N_tot:.4e}  (BH age at last grid point {age:.3e})"
        )
        if tail > TAIL_TOL:
            print(
                f"WARNING: emission still significant at the last grid point "
                f"(tail estimate {tail:.1e})."
            )

    # 3) PBH abundance: f_PBH refers to the REMNANTS today
    YPBH = calcPBHYield(M_today, fPBH)  # n_PBH / s, constant
    print(f"Y_PBH = {YPBH:.4e}  (remnant mass {M_today:.3e} g)")

    # 4) DM yield: final value needs no cosmology; Y(T) maps BH age to bath temperature
    return YPBH * N_tot, E, t, N, dNdt, tail, age


def omegah2(Y, m_GeV):
    """Relic density Omega h^2 of a stable species with yield Y and mass m [GeV]."""
    from .constants import H0, RHO_C0

    h = H0 / 100.0
    return Y * S0 * m_GeV / (RHO_C0 / h**2)
