"""
Compute whole-system Frenkel-Ladd free energy for a multicomponent Ti-Al-V alloy.

Required input files for each temperature T:
  data/total_forward_{T}K.dat
  data/total_backward_{T}K.dat

Optional diagnostic files:
  data/Ti_forward_{T}K.dat, etc.  (not used in final F)

Usage:
  python integrate_total_multicomponent.py
"""

import numpy as np
import scipy.constants as sc

# ----------------------------- User input ---------------------------------- #
# Temperatures [K]
T = np.array([300.0, 500.0, 700.0])

# Number of atoms of each species in the full alloy cell
N_Ti = 72609
N_Al = 8587
N_V  = 3032
Ntot = N_Ti + N_Al + N_V

# Atomic masses [g/mol]
m_Ti = 47.867
m_Al = 26.981538
m_V  = 50.9415

# Einstein spring constants [eV/A^2] for each temperature
# Use the same values as in the LAMMPS runs
k_Ti = np.array([0.0, 0.0308, 0.0])   # replace 300K and 700K values
k_Al = np.array([0.0, 0.1586, 0.0])   # replace 300K and 700K values
k_V  = np.array([0.0, 0.0583, 0.0])   # replace 300K and 700K values

# Actual full-cell box volume [A^3] at each temperature
# IMPORTANT: replace with real values from your simulations
V_box = np.array([0.0, 0.0, 0.0])

# Whether to include an approximate CM correction
# Keep False unless you want continuity with the original single-k workflow.
USE_CM_CORRECTION = True

# Approximate effective spring constant for CM term:
# composition-weighted average
def effective_k(k_ti, k_al, k_v):
    return (N_Ti * k_ti + N_Al * k_al + N_V * k_v) / Ntot
# -------------------------------------------------------------------------- #

# Physical constants
kB   = sc.value("Boltzmann constant in eV/K")
eV   = sc.value("electron volt")
hbar = sc.value("Planck constant over 2 pi in eV s")
mu   = sc.value("atomic mass constant")
pi   = np.pi


def read_work(Tval):
    """Read total forward/backward work and compute reversible work."""
    fwd = f"data/total_forward_{int(Tval)}K.dat"
    bwd = f"data/total_backward_{int(Tval)}K.dat"

    dE_f, lam_f = np.loadtxt(fwd, unpack=True)
    dE_b, lam_b = np.loadtxt(bwd, unpack=True)

    I_f = np.trapz(dE_f, lam_f)
    I_b = np.trapz(dE_b, lam_b)

    # Same convention as the original script
    Wrev = 0.5 * (I_f - I_b)
    return I_f, I_b, Wrev


def harmonic_free_energy(Tval, k_ti, k_al, k_v):
    """Multicomponent Einstein reference free energy."""
    omega_ti = np.sqrt(k_ti * eV / (m_Ti * mu)) * 1.0e10
    omega_al = np.sqrt(k_al * eV / (m_Al * mu)) * 1.0e10
    omega_v  = np.sqrt(k_v  * eV / (m_V  * mu)) * 1.0e10

    F_ti = 3.0 * N_Ti * kB * Tval * np.log(hbar * omega_ti / (kB * Tval))
    F_al = 3.0 * N_Al * kB * Tval * np.log(hbar * omega_al / (kB * Tval))
    F_v  = 3.0 * N_V  * kB * Tval * np.log(hbar * omega_v  / (kB * Tval))

    return F_ti + F_al + F_v


def cm_correction_approx(Tval, V, k_ti, k_al, k_v):
    """
    Approximate CM correction for continuity with the original single-k form.
    This uses a composition-weighted effective spring constant.
    It is practical, but not a formally exact multi-k constrained correction.
    """
    k_eff = effective_k(k_ti, k_al, k_v)
    return (kB * Tval) * np.log((Ntot / V) * (2.0 * pi * kB * Tval / (Ntot * k_eff)) ** (1.5))


# ----------------------------- Main calculation ----------------------------- #
I_forw = np.zeros_like(T)
I_back = np.zeros_like(T)
Wrev   = np.zeros_like(T)
Fharm  = np.zeros_like(T)
Fcm    = np.zeros_like(T)
Ftot   = np.zeros_like(T)
f_atom = np.zeros_like(T)

for i, Ti_val in enumerate(T):
    # Reversible work from total files
    I_forw[i], I_back[i], Wrev[i] = read_work(Ti_val)

    # Harmonic reference
    Fharm[i] = harmonic_free_energy(Ti_val, k_Ti[i], k_Al[i], k_V[i])

    # Optional CM correction
    if USE_CM_CORRECTION:
        if V_box[i] <= 0.0:
            raise ValueError(f"V_box[{i}] must be set to a positive actual cell volume.")
        Fcm[i] = cm_correction_approx(Ti_val, V_box[i], k_Ti[i], k_Al[i], k_V[i])
    else:
        Fcm[i] = 0.0

    # Total free energy of the whole alloy cell
    Ftot[i] = Fharm[i] + Wrev[i] + Fcm[i]

    # Free energy per atom
    f_atom[i] = Ftot[i] / Ntot

# Save detailed output
out = np.column_stack([
    T, I_forw, I_back, Wrev, Fharm, Fcm, Ftot, f_atom
])

header = (
    "T[K]  I_forward[eV]  I_backward[eV]  Wrev[eV]  "
    "Fharm_total[eV]  Fcm[eV]  Ftotal[eV]  F_per_atom[eV/atom]"
)

np.savetxt("free_energy_total_TiAlV.dat", out, header=header, fmt="%.8f")

print("Saved: free_energy_total_TiAlV.dat")