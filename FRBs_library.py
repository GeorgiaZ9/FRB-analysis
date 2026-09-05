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


class FRB_constants:
    def __init__(self):
        """
        Includes constants used in cgs system.
        """

        # Unit transforms
        self.pc = u.pc.to(u.cm)       # pc  = 3.085677581491367e+18 cm
        self.Mpc = u.Mpc.to(u.cm)     # Mpc = 3.085677581491367e+24 cm

        # Fixed Parameters
        self.H0 = Planck18.H0.value          # 67.66 km / (Mpc s)
        self.H0_cgs = self.H0 * 1e5 / self.Mpc    # s^-1

        self.Omega_m = Planck18.Om0    # 0.30966
        self.Omega_L = Planck18.Ode0   # 0.6888463055445441
        self.f_IGM = 0.84              # fraction of electrons in IGM

        h = self.H0 / 100.0
        self.Omega_b = 0.02237 / h**2

        self.G = G.cgs.value                 # 6.674299999999999e-08 cm3 / (g s2)
        self.c = c.to('cm/s').value          # 2.99792458e10 cm/s 
        self.mp = m_p.cgs.value              # 1.67262192369e-24 g
        self.chi_e = 0.88              # value from paper


class FRBs_library:
    def __init__(self):
        
        self.constants = FRB_constants()
    
    def F(self, z, a=7.0):
        return 1 - np.exp(-a*z)*(1 + a*z + (a*z)**2/2)
    
    # helper function 
    def F_minus_u(self, z, u, a):
        return self.F(z, a=a) - u

    def inverse_transform_Sample(self, N=100, a=7.0, seed=None):
        """
        Generate a mock sample of FRB redshifts using inverse transform sampling.

        Parameters
        ----------
        N : int
            Number of mock FRBs
        a : float
            Parameter controlling the exponential decay

        Returns
        -------
        numpy.ndarray
            Array of length N containing mock FRB redshifts
        """

        FRB_sample = []

        if seed is not None:
            np.random.seed(42)

        # sample size = 100 FRBs
        for i in range(N):
            u = np.random.uniform(0, 1)

            # solve F(z) - u = 0
            z = opt.brentq(self.F_minus_u, 0, 10, args=(u, a))

            FRB_sample.append(z)

        return np.array(FRB_sample)
    
    def E(self, z, Omega_m):
        """
        Calculates the Hubble parameter E(z) = H(z)/H0 [dimensionless].
        """
        
        return np.sqrt(Omega_m * (1 + z)**3 + (1 - Omega_m))
    
    def integrand_LSS(self, z, Omega_m):
        return (1 + z) / self.E(z, Omega_m)
    
    def DM_LSS_mean(self, z, H0,  Omega_m):
        H0_cgs = H0 * 1e5 / self.constants.Mpc
        h = H0 / 100.0
        Omega_b = 0.02237 / h**2

        # We need to infer H0 and Omega_b
        self.constant_LSS  = (3* self.constants.c* Omega_b* H0_cgs* self.constants.chi_e) / (8*np.pi*self.constants.G*self.constants.mp)
        result, _ = scp.quad(self.integrand_LSS, 0, z,  args=(Omega_m,))

        mean = self.constant_LSS* result/self.constants.pc
        return mean

    def DM_LSS_th(self, z, H0,  Omega_m):
        """
        Calculates a gaussian using the theoretical DM_LSS(Z) function as the mean,
        and a linear interpolation for sigma, calculated from the values:
        σ(z=0) = 40 pc / cm^3 and σ(z=1) = 180 pc / cm^3
        """

        mean = self.DM_LSS_mean(z, H0,  Omega_m)
        sigma = 140*z + 40 # pc / cm^3

        return np.random.normal(mean, sigma)
    
    def DM_host_mean(self, z):
        return 100.0 / (1.0 + z)
    
    def DM_host_th(self, z):
        """
        Returns a gaussian using a mean somewhat similar to our milky way,
        and a standard deviation σ = 50/(1 + z)
        """

        mean = self.DM_host_mean(z) # pc / cm^3
        sigma = 50/(1 + z) # pc / cm^3

        return np.random.normal(mean, sigma)

    def log_likelihood(self, z, DM_obs, H0, Omega_m):
    
        mean   = self.DM_host_mean(z) + self.DM_LSS_mean(z, H0, Omega_m)
        sigma2 = 30**2 + (50/(1+z))**2 + (40+140*z)**2
        return -0.5*np.log(2*np.pi*sigma2) - 0.5*(DM_obs - mean)**2 / sigma2
    
    def total_log_likelihood(self, z_arr, DM_arr, H0, Omega_m):
        return sum(self.log_likelihood(z_i, dm_i, H0, Omega_m)
                for z_i, dm_i in zip(z_arr, DM_arr))
    
    def log_prior(self, theta):
        H0, Omega_m = theta
        if not (40 < H0 < 100):       return -np.inf  # impossible
        if not (0.1 < Omega_m < 0.9): return -np.inf  # impossible
        return 0.0
    
    def log_prob(self, theta, z_arr, DM_obs_arr):
        H0, Omega_m = theta

        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf  # reject this step immediately

        return lp + self.total_log_likelihood(z_arr, DM_obs_arr, H0, Omega_m)


    def n_z(self, z, a):
        return 0.5 * a**3 * z**2 * np.exp(-a * z)

    def C_ll(self, z_l, z_h, a_FRB, a_g, k, Pk, l_max, N):
        """
        Calculate angular power spectrum

        From txt:
        k = Pk[:, 0]
        Pk = Pk[:, 1]
        """
        Omega_m = self.constants.Omega_m
        cosmo = FlatLambdaCDM(H0=self.constants.H0, Om0=Omega_m)
        
        z = np.linspace(z_l, z_h, 1000)
        l = np.linspace(0, l_max, N)
        chi = cosmo.comoving_distance(z).value

        # Extrapolate C_ll
        f = interpolate.interp1d(np.log10(k), np.log10(Pk), kind='linear', fill_value='extrapolate')

        pref = (self.E(z, Omega_m)/self.constants.c) * self.n_z(z, a_FRB) * self.n_z(z, a_g) / chi**2
        

        C_ell = np.zeros(len(l))
        C_ell[0] = 0
        C_ell[1] = 0

        for i, ell in enumerate(l):
            
            k = ell/chi 
            
            Pk2 = 10**f(np.log10(k))
            integr = pref*Pk2

            C_ell[i] = np.trapezoid(integr, z)

        return ell, C_ell


        
