import numpy as np
import matplotlib
import scipy.integrate as scp
from scipy import optimize as opt 
from astropy.cosmology import Planck18
from astropy.cosmology import FlatLambdaCDM
from astropy.constants import c, G, m_p
from astropy import units as u
import emcee
from scipy import interpolate

import FRBs_library

# Unit transforms
pc = u.pc.to(u.cm)           # pc  = 3.085677581491367e+18 cm
Mpc = u.Mpc.to(u.cm)         # Mpc = 3.085677581491367e+24 cm


# Fixed Parameters
H0 = Planck18.H0.value       # 67.66 km / (Mpc s)
H0_cgs = H0 * 1e5 / Mpc      # s^-1
h = H0 / 100.0

Omega_m = Planck18.Om0       # 0.30966
Omega_L = Planck18.Ode0      # 0.6888463055445441
Omega_b = 0.02237 / h**2

f_IGM = 0.84                 # fraction of electrons in IGM
mp = m_p.cgs.value           # 1.67262192369e-24 g
chi_e = 0.88                 # value from paper

# General Constants
G = G.cgs.value              # 6.674299999999999e-08 cm3 / (g s2)
c = c.to('cm/s').value       # 2.99792458e10 cm/s 

