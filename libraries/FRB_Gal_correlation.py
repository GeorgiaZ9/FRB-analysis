import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy import interpolate

from . import constants

class FRB_Gal_correlation:

    def __init__(self):
        pass

    def n_z(self, z, a):
        return 0.5 * a**3 * z**2 * np.exp(-a * z)

    def generate_populations(self, parents, MEAN_GALAXIES, SIGMA_CLUSTER):

        rng = np.random.default_rng(12345)

        point_x = []
        point_y = []

        for x0, y0 in parents:

            n = rng.poisson(MEAN_GALAXIES)

            x = x0 + rng.normal(0, SIGMA_CLUSTER, n)
            y = y0 + rng.normal(0, SIGMA_CLUSTER, n)

            point_x.append(x)
            point_y.append(y)

        point_x = np.concatenate(point_x)
        point_y = np.concatenate(point_y)

        return np.column_stack([point_x, point_y])
    
    def C_ll(self, z_l, z_h, a_FRB, a_g, k, Pk, l_max, N):
        """
        Calculate angular power spectrum

        From txt:
        k = Pk[:, 0]
        Pk = Pk[:, 1]
        """
        Omega_m = constants.Omega_m
        cosmo = FlatLambdaCDM(H0=constants.H0, Om0=Omega_m)
        
        z = np.linspace(z_l, z_h, 1000)
        l = np.linspace(0, l_max, N)
        chi = cosmo.comoving_distance(z).value
    
        # Extrapolate C_ll
        f = interpolate.interp1d(np.log10(k), np.log10(Pk), kind='linear', fill_value='extrapolate')
    
        pref = (self.E(z, Omega_m)/constants.c) * self.n_z(z, a_FRB) * self.n_z(z, a_g) / chi**2
        
    
        C_ell = np.zeros(len(l))
        C_ell[0] = 0
        C_ell[1] = 0
    
        for i, ell in enumerate(l):
            
           k = ell/chi 
           
           Pk2 = 10**f(np.log10(k))
           integr = pref*Pk2
    
           C_ell[i] = np.trapezoid(integr, z)
    
        return ell, C_ell
    