import numpy as np
import pandas as pd

from source import paths
from source.abundance import omegah2
from source.constants import OMEGADMH2
from source.cosmology import computeTau
from source.abundance import computeEvaporationDMYield
from source.relext_interface import runRelExt, setRelExtParameter, getRelExtOutput
from source.utils import plotRelicScan

# ---- run parameters ----
MPBH = 1e13  # g, initial PBH mass
FPBH = 0.1  # fraction of the DM in PBH remnants TODAY
L0 = 0.95  # initial normalized Hayward parameter (ell fixed -> remnant at L0 * MPBH)
T_MIN = 1e-20  # GeV, lowest bath temperature of the tau(T) grid
MDM = 1  # GeV, DM mass


def yieldVsTemperature(t, N_cum, YPBH, T_min):
    """
    Y_chi(T) = Y_PBH * N(tau(T)): the exact solution of the collision-free Boltzmann
    equation (the expansion cancels because n_chi and n_PBH both dilute as a^-3).
    """
    T, tau = computeTau(T_min)  # T ascending, tau[-1] = 0 at TRH
    if tau[0] < t[-1]:
        raise ValueError(
            f"tau(T_min) = {tau[0]:.3e} s is shorter than the evaporation table "
            f"({t[-1]:.3e} s); lower T_MIN."
        )
    # tau is decreasing in T; np.interp needs increasing x
    N_of_T = np.interp(
        tau, t, N_cum
    )  # tau > t[-1] -> N_cum[-1] (emission after the grid is neglected)
    return T, YPBH * N_of_T


def main():
    paths.checkPaths()

    # plotRelicScan(
    #    paths.DATA_DIR / "relic_scan_mdm_1.csv",
    #    omega_target=OMEGADMH2 - FPBH * OMEGADMH2,  # 0.096: the part chi must supply
    #    save_as=paths.PLOT_DIR / "relic_scan_mdm_1.png",
    # )
    # exit()

    mpbhs = np.geomspace(1e12, 1e15, 30)
    mdms = np.geomspace(1e1, 1e3, 30)
    rows = []

    for mdm in mdms:
        for mpbh in mpbhs:
            print("mdm:\t", mdm, "\nmpbh:\t", mpbh, "\nl0:\t", L0)
            Y_final, _, _, _, _, tail, age = computeEvaporationDMYield(
                mdm, mpbh, L0, FPBH
            )

            om_dm_ext = omegah2(Y_final, mdm)
            om_rem = FPBH * OMEGADMH2

            omegaGoal = OMEGADMH2 - om_dm_ext - om_rem
            if omegaGoal > 0:
                setRelExtParameter("examples/cxsm_example.dat", "MA1", mdm)
                om_dm = runRelExt(
                    "cxsm",
                    "examples/cxsm_example.dat",
                    "res.dat",
                    "{:.9f}".format(omegaGoal),
                )
            else:
                # PBH evaporation and remnants alone already reach (or overshoot) the
                # observed DM density: no bath contribution can fix this point.
                print(
                    f"WARNING: evaporation + remnants give Omega h^2 = "
                    f"{om_dm_ext + om_rem:.4e} >= {OMEGADMH2}; RelExt is skipped."
                )
                om_dm = np.nan

            print(
                f"Omega h^2: ext = {om_dm_ext:.4e}, bath = {om_dm:.4e}, remnants = {om_rem:.4e}, "
                f"total = {om_dm_ext + om_rem + om_dm:.4e} (observed {OMEGADMH2})"
            )
            # getRelExtOutput("res.dat") |
            outputrow = {
                "l0": L0,
                "M_PBH_g": mpbh,
                "m_DM_GeV": mdm,
                "omega_DM_ext": om_dm_ext,
                "tail": tail,
                "PBH_age": age,
                "omega_PBH": om_rem,
                "omega_DM": om_dm,  # NaN where RelExt was skipped (omegaGoal <= 0)
                "omega_total": om_dm_ext + om_rem + om_dm,
            }
            rows.append(outputrow)
    df = pd.DataFrame(rows)
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.DATA_DIR / "relic_scan_full.csv", index=False, float_format="%.10e")


if __name__ == "__main__":
    main()
