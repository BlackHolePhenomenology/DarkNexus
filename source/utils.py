from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from .paths import DATA_DIR, PLOT_DIR
from .constants import T_UNIVERSE


def _checkSpectrum(E, t, N):
    """Convert to float arrays and check that E[GeV], t[s], N[time, energy] are consistent."""
    E = np.asarray(E, dtype=float)
    t = np.asarray(t, dtype=float)
    N = np.asarray(N, dtype=float)
    if E.ndim != 1 or t.ndim != 1 or N.ndim != 2:
        raise ValueError("Need E (1D), t (1D) and N (2D).")
    if len(t) == 0 or len(E) == 0:
        raise ValueError("E and t must not be empty.")
    if N.shape != (len(t), len(E)):
        raise ValueError(
            f"N has shape {N.shape}, expected {(len(t), len(E))} = (len(t), len(E))."
        )
    if not (
        np.all(np.isfinite(E)) and np.all(np.isfinite(t)) and np.all(np.isfinite(N))
    ):
        raise ValueError("E, t or N contain NaN/inf.")
    return E, t, N


def trimSpectrumData(E, t, N, dMdt, E_min):
    """
    Keep only rows with strictly increasing time and energies E >= E_min.

    BlackHawk prints times with 6 digits, so near the end of the evaporation many rows carry
    the same time although the mass keeps falling. Those rows are dropped here (they have no
    duration at the printed precision, so they cannot be used as a function of t). Their
    spectra are lost; if you need the very last stage, integrate over the mass instead.
    """
    E, t, N = _checkSpectrum(E, t, N)

    # A row is kept only if its time exceeds ALL earlier times.
    keep = np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]] & (t <= T_UNIVERSE)
    if not keep.any():
        raise ValueError(f"No rows left: all times exceed t_max = {T_UNIVERSE:.3e} s.")
    t, N, dMdt = t[keep], N[keep], dMdt[keep]

    mask = E >= E_min
    if not mask.any():
        raise ValueError(
            f"No energies >= E_min = {E_min} GeV (largest E is {E.max()} GeV)."
        )
    return E[mask], t, N[:, mask], dMdt


def _dataPath(filename, suffix):
    if Path(filename).name != filename:
        raise ValueError("filename must be a plain name without directories.")
    return DATA_DIR / f"{filename}_{suffix}.csv"


def exportSpectrumData(E, t, N, filename):
    """Write E, t and N to data/<filename>_{E,t,N}.csv (full float precision)."""
    E, t, N = _checkSpectrum(E, t, N)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t": t}).to_csv(_dataPath(filename, "t"), index=False)
    pd.DataFrame({"E": E}).to_csv(_dataPath(filename, "E"), index=False)
    dfN = pd.DataFrame(N, columns=[f"N_{i}" for i in range(N.shape[1])])
    dfN.to_csv(_dataPath(filename, "N"), index=False)


def importSpectrumData(filename):
    """Inverse of exportSpectrumData; checks that the three files belong together."""
    # round_trip: read back exactly the floats that were written
    kw = dict(float_precision="round_trip")
    dft = pd.read_csv(_dataPath(filename, "t"), **kw)
    dfe = pd.read_csv(_dataPath(filename, "E"), **kw)
    dfN = pd.read_csv(_dataPath(filename, "N"), **kw)
    t = dft["t"].to_numpy(dtype=float)
    E = dfe["E"].to_numpy(dtype=float)
    N = dfN.to_numpy(dtype=float)
    return _checkSpectrum(E, t, N)


def loglogPlot(
    curves,
    title="Dark matter emission rate",
    figsize=(6, 4),
    save_as=None,
    show=True,
    ylabel=r"$\mathrm{d}N/\mathrm{d}t$",
):
    """
    curves: list of (t, dNdt, label) tuples, or (t, dNdt, label, color).
    Entries <= 0 cannot be shown on a log axis and are simply not drawn.
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=200)

    for curve in curves:
        t, dNdt, label, *rest = curve
        color = rest[0] if rest else None  # None -> matplotlib's default cycle
        ax.plot(t, dNdt, color=color, lw=1.8, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.grid(which="major", linestyle="-", linewidth=0.6, alpha=0.6)
    ax.grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.4)
    ax.minorticks_on()

    ax.set_xlabel(r"$t$ [s]", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13)

    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.legend(frameon=True, framealpha=0.9, loc="best")

    fig.tight_layout()
    if save_as:
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PLOT_DIR / save_as, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)  # avoids piling up open figures when plotting in a loop
    return fig, ax


def _edges(centers):
    """Cell edges for log-spaced cell centers (pcolormesh needs edges, not centers)."""
    lc = np.log10(centers)
    mid = 0.5 * (lc[1:] + lc[:-1])
    return 10 ** np.concatenate([[2 * lc[0] - mid[0]], mid, [2 * lc[-1] - mid[-1]]])


def plotRelicScan(csv_path, omega_target=None, n_decades=8, save_as=None, show=True):
    """
    Log-log map of m_DM over M_PBH with Omega_chi h^2 as color (log scale).

    omega_target: if given, draws the contour Omega_chi h^2 = omega_target, e.g.
        OMEGADMH2 - FPBH * OMEGADMH2 (the part of the DM that chi must make up).
    n_decades: color range spans this many decades below the maximum. Exponentially
        suppressed cells (heavy PBH, heavy DM) would otherwise stretch the scale over hundreds
        of decades; everything below the range is drawn in the darkest color.
    Cells with Omega <= 0 or NaN are left blank (grey) instead of breaking the log scale.
    """
    df = pd.read_csv(csv_path)
    grid = df.pivot(index="l0", columns="M_PBH_g", values="omega_DM_ext")
    grid = grid.sort_index().sort_index(axis=1)

    x = grid.columns.to_numpy(float)  # M_PBH [g]
    y = grid.index.to_numpy(float)  # m_DM [GeV]
    Z = grid.to_numpy(float)

    valid = np.isfinite(Z) & (Z > 0)
    n_bad = Z.size - valid.sum()
    if n_bad:
        print(
            f"{n_bad} of {Z.size} grid points have Omega <= 0 or NaN and are not shown."
        )
    if not valid.any():
        raise ValueError("No positive relic densities to plot.")
    Zm = np.ma.masked_where(~valid, Z)

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=200)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")  # masked cells in light grey
    mesh = ax.pcolormesh(
        _edges(x),
        _edges(y),
        Zm,
        cmap=cmap,
        shading="flat",
        norm=LogNorm(vmin=max(Zm.min(), Zm.max() / 10**n_decades), vmax=Zm.max()),
    )
    cbar = fig.colorbar(
        mesh, ax=ax, extend="min" if Zm.min() < Zm.max() / 10**n_decades else "neither"
    )
    cbar.set_label(r"$\Omega_\chi h^2$", fontsize=12)

    if omega_target is not None and Zm.min() < omega_target < Zm.max():
        cs = ax.contour(
            x,
            y,
            np.ma.log10(Zm),
            levels=[np.log10(omega_target)],
            colors="white",
            linewidths=1.5,
        )
        ax.clabel(
            cs, fmt=lambda v: rf"$\Omega_\chi h^2 = {omega_target:.3g}$", fontsize=8
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$M_\mathrm{PBH}$ [g]", fontsize=12)
    ax.set_ylabel(r"$\ell_0$", fontsize=12)
    ax.set_title("Dark matter relic density from PBH evaporation", fontsize=12)
    ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.tight_layout()
    if save_as:
        fig.savefig(save_as, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig, ax
