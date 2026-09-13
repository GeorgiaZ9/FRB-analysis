import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy import interpolate
from scipy.spatial.distance import cdist

from . import constants, FRBs_library

class FRB_Gal_correlation:

    def __init__(self):
        self.FRB = FRBs_library.FRBs_library()
        pass
        
    def n_z(self, z, a):
        return 0.5 * a**3 * z**2 * np.exp(-a * z)

    def construct_halo(self, L, N_halo, seed=12345):
        """
        Construct a halo as a uniform distribution of (x,y) points in a square box of length L.
        A fixed random seed is used for the generation of points.

        Parameters
        ----------
        L : float
            Side length of the square region in which the halo is
            constructed.

        N_halo : int
            Number of points used to represent the halo.

        Returns
        -------
        numpy.ndarray
            Array of shape (N_halo, 2) containing the x and y
            coordinates of the halo points.
        """

        rng = np.random.default_rng(seed)

        parent_x = rng.uniform(0, L, N_halo)
        parent_y = rng.uniform(0, L, N_halo)

        parents = np.column_stack([parent_x, parent_y])
        return parents

    def generate_populations(self, parents, mean, sigma, seed=12345):

        """
        Generate a population (e.g. FRB or galaxy population) in a set of parent halo positions.

        Parameters
        ----------

        parents : numpy.ndarray
            Array of shape (N_halo, 2) containing the x and y
            coordinates of the parent halos.

        mean : float 
            Mean number of objects (e.g. FRBs, galaxies) generated around each parent halo.

        sigma : float
            Standard deviation of the Gaussian spatial distribution
            of objects around each parent halo. This determines the
            characteristic size of each galaxy cluster.

        Return
        ------
        numpy.ndarray
            Array of shape (N_galaxies, 2) containing the x and y
            coordinates of all generated objects. For this, a Poisson distribution is used.
        """

        rng = np.random.default_rng(seed)

        point_x = []
        point_y = []

        for x0, y0 in parents:

            n = rng.poisson(mean)

            x = x0 + rng.normal(0, sigma, n)
            y = y0 + rng.normal(0, sigma, n)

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
    
        pref = (self.FRB.E(z, Omega_m)/constants.c) * self.n_z(z, a_FRB) * self.n_z(z, a_g) / chi**2
        
    
        C_ell = np.zeros(len(l))
        C_ell[0] = 0
        C_ell[1] = 0
    
        for i, ell in enumerate(l):
            
           k = ell/chi 
           
           Pk2 = 10**f(np.log10(k))
           integr = pref*Pk2
    
           C_ell[i] = np.trapezoid(integr, z)
    
        return ell, C_ell


    def xi_LS(self, galaxies, frbs, random_galaxies, random_frbs, bins):

        # DD = np.sqrt((galaxies[:, 0] - frbs[:, 0])**2 + (galaxies[:, 1] - frbs[:, 1])**2)

        DD_dist = cdist(galaxies, frbs)
        DR_dist = cdist(galaxies, random_frbs)
        RD_dist = cdist(random_galaxies, frbs)
        RR_dist = cdist(random_galaxies, random_frbs)

        DD = np.histogram(DD_dist, bins=bins)[0]
        DR = np.histogram(DR_dist, bins=bins)[0]
        RD = np.histogram(RD_dist, bins=bins)[0]
        RR = np.histogram(RR_dist, bins=bins)[0]

        DD = DD / (len(galaxies) * len(frbs))
        DR = DR / (len(galaxies) * len(random_frbs))
        RD = RD / (len(random_galaxies) * len(frbs))
        RR = RR / (len(random_galaxies) * len(random_frbs))
        
        xi = (DD - DR - RD + RR) / RR
        
        return xi
    