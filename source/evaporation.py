"""
Building the time-dependent emission of a Hayward BH from instantaneous BlackHawk runs:
run BlackHawk on a mass grid, read the spectra, and turn dM/dt(M) into t(M).
"""

import shutil

import numpy as np

from . import blackhawk_interface as bif
from .hayward import hawkingTemperature
from .paths import BLACKHAWK_RESULTS
from .spectra import calcInstantaneousdMdt, checkEnergyCoverage


def calcHaywardSpectra(masses, ls, energy_range=None, prefix="hayward"):
    """
    Run BlackHawk_inst once per grid point (M [g], l).

    energy_range: None keeps Emin/Emax from the parameter file. A tuple (a, b) sets
        Emin = a * T_H and Emax = b * T_H for every grid mass, e.g. (1e-3, 1e3), so the
        grid follows the temperature. (Only use it if BlackHawk accepts the resulting
        range; the parameter names Emin/Emax are those of the BlackHawk manual.)

    Returns the list of result folders (inside blackhawk_v3.0/results), in grid order.
    """
    masses = np.asarray(masses, dtype=float)
    ls = np.asarray(ls, dtype=float)
    if masses.shape != ls.shape or masses.ndim != 1:
        raise ValueError("masses and ls must be 1D arrays of equal length.")

    folders = []
    for i, (M, l) in enumerate(zip(masses, ls)):
        # print(f"[{i + 1}/{len(masses)}] spectra for M = {M:.6e} g, l = {l:.6e}")
        bif.setBlackHawkParameter("Mmin", M)
        bif.setBlackHawkParameter("Mmax", M)
        bif.setBlackHawkParameter("l_hayward", l)
        if energy_range is not None:
            T_H = float(hawkingTemperature(M, l))
            bif.setBlackHawkParameter("Emin", energy_range[0] * T_H)
            bif.setBlackHawkParameter("Emax", energy_range[1] * T_H)

        # Index first: unique and sorts in grid order.
        folder = f"{prefix}_{i:04d}_M{M:.6e}"
        bif.setBlackHawkParameter("destination_folder", folder)
        try:
            bif.runBlackHawk()
        except Exception as err:
            raise RuntimeError(
                f"BlackHawk failed at grid point {i} (M = {M:.6e} g, l = {l:.6e}); "
                f"{len(folders)} earlier folders are kept in {BLACKHAWK_RESULTS}."
            ) from err
        folders.append(folder)
    return folders


def _safeResultFolder(folder):
    """Absolute path of a result folder, refusing anything that is not strictly inside results/."""
    root = BLACKHAWK_RESULTS.resolve()
    path = (BLACKHAWK_RESULTS / folder).resolve()
    if not folder or path == root or root not in path.parents:
        raise ValueError(f"Refusing to touch '{path}': not a subfolder of {root}.")
    return path


def extractSpectrumData(particle, folders, delete=True):
    """
    Read the instantaneous primary spectra of all folders (in grid order).

    Returns
      E    : energy grid [GeV] (must be identical in all folders)
      N    : d2N/dEdt of `particle` per BH [GeV^-1 s^-1], shape (n_folders, n_E)
      dMdt : |dM/dt| [g/s] per grid point, from ALL species

    delete: remove the result folders afterwards. They are deleted only after every folder
        was read successfully, so a failure never leaves you with half the data deleted.
    """
    if len(folders) == 0:
        raise ValueError("No folders given.")
    E, N, dMdt = None, [], []
    for folder in folders:
        _safeResultFolder(folder)
        spectra = bif.getInstantaneousPrimarySpectra(folder)
        if particle not in spectra.columns:
            raise KeyError(
                f"'{particle}' not in {folder}; columns: {list(spectra.columns)}"
            )

        E_here = spectra.iloc[:, 0].to_numpy(dtype=float)  # column 0 is the energy
        if E is None:
            E = E_here
        elif not np.allclose(E_here, E, rtol=1e-6, atol=0):
            raise ValueError(
                f"{folder}: energy grid differs from the first folder. "
                "Use extractSpectrumData only with a common grid."
            )

        N_here = spectra[particle].to_numpy(dtype=float)
        N_here = np.clip(N_here, 0, None)  # lower bound 0, no upper bound
        checkEnergyCoverage(E, N_here, label=f"{particle} in {folder}")
        N.append(N_here)
        dMdt.append(calcInstantaneousdMdt(spectra))

    dMdt = np.array(dMdt)
    if np.any(dMdt <= 0):
        raise ValueError("Non-positive dM/dt found; check the spectra.")

    if delete:
        for folder in folders:
            shutil.rmtree(_safeResultFolder(folder))
    return E, np.array(N), dMdt


def calcTimeDependence(M, dMdt, method="powerlaw"):
    """
    Time t(M_k) in s since the first grid mass, from dt = dM / |dM/dt|.

    M    : grid masses [g], strictly decreasing
    dMdt : |dM/dt| [g/s] at the grid masses, > 0

    method "powerlaw" (default): between two grid points |dM/dt| = A M^p, integrated exactly.
        Exact for Schwarzschild (p = -2) for any spacing, and accurate near the Hayward
        remnant, where the rate falls steeply.
    method "trapezoid": trapezoid rule for M/|dM/dt| in ln M (old version; slightly biased
        high because the integrand is convex).
    """
    M = np.asarray(M, dtype=float)
    R = np.asarray(dMdt, dtype=float)
    if M.shape != R.shape or M.ndim != 1 or len(M) < 2:
        raise ValueError("M and dMdt must be 1D arrays of equal length (>= 2).")
    if np.any(np.diff(M) >= 0):
        raise ValueError("M must be strictly decreasing.")
    if np.any(R <= 0) or not np.all(np.isfinite(R)):
        raise ValueError("dMdt must be finite and positive.")

    M1, M2 = M[:-1], M[1:]  # M1 > M2
    if method == "trapezoid":
        y = M / R
        dt = 0.5 * (y[:-1] + y[1:]) * np.log(M1 / M2)
    elif method == "powerlaw":
        p = np.log(R[:-1] / R[1:]) / np.log(M1 / M2)
        q = 1.0 - p
        # dt = int_M2^M1 M^-p / A dM, written relative to M1 to avoid overflow of M^q:
        # = (M1 / R1) * (1 - (M2/M1)^q) / q, and -> (M1 / R1) ln(M1/M2) for q -> 0
        r = M2 / M1
        small = np.abs(q * np.log(r)) < 1e-8
        q_safe = np.where(small, 1.0, q)
        dt = np.where(small, np.log(1.0 / r), (1.0 - r**q_safe) / q_safe) * (
            M1 / R[:-1]
        )
    else:
        raise ValueError("method must be 'powerlaw' or 'trapezoid'.")
    return np.concatenate([[0.0], np.cumsum(dt)])
