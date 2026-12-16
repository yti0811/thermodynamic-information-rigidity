"""
  This script collects the data from forward and backward switchings and computed the absolute free energy for each temperature.

  Usage:
    python integrate.py
"""

from numpy import *
import scipy.constants as sc

# Input parameters.
T = array([300,500,700]) # [K].
#a = array([2.585120784832652 ,  2.590328104477764  , 2.595425509509752  , 2.601002893660525  , 2.606662870326385]) # [A].
a=array([2.5941, 2.5998, 2.6057])
a1=array([2.5676, 2.5730, 2.5783])
a2=array([2.5598, 2.5652, 2.5702])
k = array([0.068279, 0.09856, 0.11775]) # [eV/A^2].
k1 = array([0.16855, 0.24720 ,0.30672]) # [eV/A^2].
k2 = array([0.10247, 0.084517, 0.068191 ]) # [eV/A^2].
#m = 55.845 # Iron mass [g/mol].
#1 47.867  # Ti
#2 26.981538  # Al
#natoms = 250 # Number of atoms.
#a=2.8
#T=100
#k=0.466178884605349
m=47.867
m1=26.981538
m2=50.9415
natoms=72609
natoms1=8587
natoms2=3032
 #Ti=2.875, Al=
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
  dE, lamb = loadtxt('../Ti_forward_%dK.dat' % T[i], unpack=True)
  I_forw = trapz(dE,lamb)
  # Backward integration.
  dE, lamb = loadtxt('../Ti_backward_%dK.dat' % T[i], unpack=True)
  I_back = trapz(dE,lamb)
  # Compute reversible work.
  W[i] = (I_forw-I_back) / 2

W1 = zeros(len(T)) # Reversible work for each temperature.
for i in range(len(T)):
  # Forward integration.
  dE1, lamb1 = loadtxt('../Al_forward_%dK.dat' % T[i], unpack=True)
  I_forw1 = trapz(dE1,lamb1)
  # Backward integration.
  dE1, lamb1 = loadtxt('../Al_backward_%dK.dat' % T[i], unpack=True)
  I_back1 = trapz(dE1,lamb1)
  # Compute reversible work.
  W1[i] = (I_forw1-I_back1) / 2

W2 = zeros(len(T)) # Reversible work for each temperature.
for i in range(len(T)):
  # Forward integration.
  dE2, lamb2 = loadtxt('../V_forward_%dK.dat' % T[i], unpack=True)
  I_forw2 = trapz(dE2,lamb2)
  # Backward integration.
  dE2, lamb2 = loadtxt('../V_backward_%dK.dat' % T[i], unpack=True)
  I_back2 = trapz(dE2,lamb2)
  # Compute reversible work.
  W2[i] = (I_forw2-I_back2) / 2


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
savetxt('../free_energy_Ti.dat', transpose([T,F]),
        header='T [K] F [eV/atom]', fmt='%4d %.4f')

omega1 = sqrt(k1*eV/(m1*mu)) * 1.0e+10 # [1/s].
F_harm1 = 3*natoms1*kB*T * log(hbar*omega1/(kB*T)) # [eV].

# Fixed center of mass correction [Eq.(24) in the paper].
V1 = ((a1)**3/2) * natoms1 # Total volume.
F_CM1 = (kB*T)*log((natoms1/V1) * (2*pi*kB*T / (natoms1*k1))**(3/2)) # [eV].

# Compute absolute free energy per atom [Eq.(16) in the paper] and save data.
F1 = (F_harm1 + W1 + F_CM1) / natoms1 # [eV/atom].
savetxt('../free_energy_Al.dat', transpose([T,F1]),
        header='T [K] F1 [eV/atom]', fmt='%4d %.4f')

omega2 = sqrt(k2*eV/(m2*mu)) * 1.0e+10 # [1/s].
F_harm2 = 3*natoms2*kB*T * log(hbar*omega2/(kB*T)) # [eV].

# Fixed center of mass correction [Eq.(24) in the paper].
V2 = ((a2)**3/2) * natoms2 # Total volume.
F_CM2 = (kB*T)*log((natoms2/V2) * (2*pi*kB*T / (natoms2*k2))**(3/2)) # [eV].

# Compute absolute free energy per atom [Eq.(16) in the paper] and save data.
F2= (F_harm2 + W2 + F_CM2) / natoms2 # [eV/atom].
savetxt('../free_energy_V.dat', transpose([T,F2]),
        header='T [K] F2 [eV/atom]', fmt='%4d %.4f')