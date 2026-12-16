"""
  This script collects the data from forward and backward switchings and computed the absolute free energy for each temperature.

  Usage:
    python integrate.py
"""

from numpy import *
import scipy.constants as sc

# Input parameters.
T = array([300, 400, 500, 600, 700]) # [K].
a=array([2.5609, 2.5648, 2.5692, 2.5739, 2.5790])
k = array([1.20645, 1.1879, 1.1409, 1.1043, 1.0617]) # [eV/A^2].
m=26.981538
natoms=78732
# Physical constants.
kB = sc.value('Boltzmann constant in eV/K')
eV = sc.value('electron volt')
hbar = sc.value('Planck constant over 2 pi in eV s')
mu = sc.value('atomic mass constant')

################################################################################
# Lambda integration [Eq.(12) in the paper].
################################################################################


################################################################################

W = zeros(len(T)) # Reversible work for each temperature.
for i in range(len(T)):
  # Forward integration.
  dE, lamb = loadtxt('../Al_forward_%dK.dat' % T[i], unpack=True)
  I_forw = trapz(dE,lamb)
  # Backward integration.
  dE, lamb = loadtxt('../Al_backward_%dK.dat' % T[i], unpack=True)
  I_back = trapz(dE,lamb)
  # Compute reversible work.
  W[i] = (I_forw-I_back) / 2




################################################################################
# Compute free energy.
################################################################################

# Define harmonic reference system free energy [Eq.(15) in the paper].
omega = sqrt(k*eV/(m*mu)) * 1.0e+10 # [1/s].
F_harm = 3*natoms*kB*T * log(hbar*omega/(kB*T)) # [eV].

# Fixed center of mass correction [Eq.(24) in the paper].
V = ((a)**3/2) * natoms # Total volume.
F_CM = (kB*T)*log((natoms/V) * (2*pi*kB*T / (natoms*k))**(3/2)) # [eV].

# Compute absolute free energy per atom [Eq.(16) in the paper] and save data.
F = (F_harm + W + F_CM) / natoms # [eV/atom].
savetxt('../free_energy_Al.txt', transpose([T,F]),
        header='T [K] F [eV/atom]', fmt='%4d %.4f')
