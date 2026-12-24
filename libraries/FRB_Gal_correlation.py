import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy import interpolate
from scipy.spatial.distance import cdist

from . import constants, FRBs_library, realization

class FRB_Gal_correlation:

    def __init__(self):
        self.FRB = FRBs_library.FRBs_library()
        self.realization = realization.realization()
        pass
    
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
    
        pref = (self.FRB.E(z, Omega_m)/constants.c) * self.realization.n_z(z, a_FRB) * self.realization.n_z(z, a_g) / chi**2
        
    
        C_ell = np.zeros(len(l))
        C_ell[0] = 0
        C_ell[1] = 0
    
        for i, ell in enumerate(l):
            
           k = ell/chi 
           
           Pk2 = 10**f(np.log10(k))
           integr = pref*Pk2
    
           C_ell[i] = np.trapezoid(integr, z)
    
        return ell, C_ell


    def xi_LS(self, galaxies, frbs, random_galaxies, random_frbs, bins, auto=False):

        # DD = np.sqrt((galaxies[:, 0] - frbs[:, 0])**2 + (galaxies[:, 1] - frbs[:, 1])**2)

        DD_dist = cdist(galaxies, frbs)
        DR_dist = cdist(galaxies, random_frbs)
        RD_dist = cdist(random_galaxies, frbs)
        RR_dist = cdist(random_galaxies, random_frbs)
        
        if auto:
            np.fill_diagonal(DD_dist, np.inf)
            np.fill_diagonal(RR_dist, np.inf)

        DD = np.histogram(DD_dist, bins=bins)[0]
        DR = np.histogram(DR_dist, bins=bins)[0]
        RD = np.histogram(RD_dist, bins=bins)[0]
        RR = np.histogram(RR_dist, bins=bins)[0]

        DD = DD / (len(galaxies) * (len(frbs) - int(auto)))
        DR = DR / (len(galaxies) * len(random_frbs))
        RD = RD / (len(random_galaxies) * len(frbs))
        RR = RR / (len(random_galaxies) * (len(random_frbs) - int(auto)))
        
        xi = (DD - DR - RD + RR) / RR
        
        return xi

    def xi_mm(self, delta_m, r, bins, L, N_GRID, two_D=False):

        a = L / N_GRID # size of 1 pixel
        r_max = r[-1] # maximum separation
        n_rings = len(bins) - 1
        dr = np.diff(bins) # width of each of the 80 separation bins
        # N_b = 2*np.pi *r *dr / a**2 #expected number of pixels in each ring

        xi_mm   = np.zeros(n_rings)
        counts  = np.zeros(n_rings, dtype=int)
        bias = np.zeros(n_rings)

        F_m = np.fft.fft2(delta_m - delta_m.mean()) # Basically the power spectrum
        xi_mm_2D = np.fft.ifft2(np.abs(F_m)**2).real / delta_m.size # Inverse fourier to calculate the autocorrelation xi_mm in 2D.

        lag = np.fft.fftfreq(N_GRID, d=1.0/N_GRID)      # 0, 1, ..., N/2-1, -N/2, ..., -1  (in pixels)
        dist = a * np.sqrt(lag[:, None]**2 + lag[None, :]**2)   # same shape as xi_mm_2D, in bins units

        # We have to project the 2D into 1D by averaging over the radial distance r = sqrt(x^2 + y^2) of the cells i and j.
        for b in range(n_rings):
            in_ring   = (dist >= bins[b]) & (dist < bins[b+1]) & (dist > 0)
            counts[b] = in_ring.sum()
            xi_mm[b]  = xi_mm_2D[in_ring].mean() if counts[b] > 0 else np.nan
        
        if two_D:
            return xi_mm, xi_mm_2D, F_m
        return xi_mm, F_m


