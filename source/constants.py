import numpy as np

# ---------------------------------------------------------------------------
# Unit conventions (natural units, hbar = c = k_B = 1; energies in GeV)
#   masses in g, times in s, lengths in cm are converted with the factors below.
#   Always multiply by the factor named in the comment
# ---------------------------------------------------------------------------

# Conversion factors
GEV_TO_GRAM = 1.78266192e-24  # 1 GeV/c^2 in g        -> multiply a mass in GeV to get g
GRAM_TO_GEV = 1 / GEV_TO_GRAM  # 5.609589e23 GeV/g     -> multiply a mass in g to get GeV
GEV_TO_S = 6.582119569e-25  # hbar [GeV s]: multiply a time in GeV^-1 to get s, or a rate in s^-1 to get GeV
K_TO_GEV = 8.617333262145e-14  # k_B [GeV/K]: multiply a temperature in K to get GeV
HBARC_GEV_CM = 1.973269804e-14  # hbar*c [GeV cm]: multiply a length in GeV^-1 to get cm
GEV_TO_CM = HBARC_GEV_CM  # kept for backwards compatibility; NOTE: it converts GeV^-1 -> cm
                          # (a quantity in GeV is turned into cm^-1 by DIVIDING by it)
GEV3_TO_CM3 = 1 / HBARC_GEV_CM**3  # 1.3015e41: multiply a number density in GeV^3 to get cm^-3
CM3_TO_GEV3 = HBARC_GEV_CM**3  # 7.683e-42: multiply a number density in cm^-3 to get GeV^3
MPC_TO_KM = 3.085677581491367e19  # 1 Mpc in km

# Cosmological parameters
H0 = 67.4  # km/s/Mpc
H0_GEV = H0 / MPC_TO_KM * GEV_TO_S  # Hubble constant in GeV (1.44e-42 for h = 0.674)
G = 6.70883e-39  # GeV^-2 (Newton's constant, = 1/M_Pl^2 with M_Pl = 1.220890e19 GeV)
MPL = np.sqrt(1 / (8 * np.pi * G))  # GeV, REDUCED Planck mass (2.4353e18), used in H = sqrt(rho/(3 MPL^2))
RHO_C0 = 3 * H0_GEV**2 * MPL**2  # GeV^4, critical density today = 3 H0^2/(8 pi G) (~3.68e-47)
OMEGADMH2 = 0.1200  # Omega_DM h^2 (Planck 2018): the physical quantity
OMEGADM = OMEGADMH2 / (H0 / 100) ** 2  # Omega_DM for the chosen H0 (0.264 for h = 0.674)
RHO_DM0 = OMEGADM * RHO_C0  # GeV^4, DM energy density today
TTODAY = 2.7255 * K_TO_GEV  # GeV
HEFF0 = 2 + 7 / 8 * 6 * 4 / 11  # entropy d.o.f. today = 3.909 (photons + neutrinos at T_nu = (4/11)^(1/3) T)
S0 = 2 * np.pi**2 / 45 * HEFF0 * TTODAY**3  # GeV^3, entropy density today (2891 cm^-3)
T_UNIVERSE = 13.787e9 * 3.15576e7

# Input parameters
TRH = 5000.0  # GeV, Reheating temperature; PBHs are assumed to exist at TRH (BH age tau = 0)