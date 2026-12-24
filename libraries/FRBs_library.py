import numpy as np
import scipy.integrate as scp
from scipy import optimize as opt

from . import constants

class FRBs_library:
    def __init__(self):
        pass
    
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
        Calculates the Hubble parameter E(z) = H(z)/H0 [dimensionless] for a flat ΛCDM 
        cosmology without radiation.

        Parameters
        ----------
        z       : float
                  redshift
        Omega_m : dimensionless matter density
        
        Returns
        -------
        float or numpy.ndarray
        Dimensionless Hubble parameter E(z).

        """
        
        return np.sqrt(Omega_m * (1 + z)**3 + (1 - Omega_m))
    
    def integrand_LSS(self, z, Omega_m):
        return (1 + z) / self.E(z, Omega_m)
    
    def DM_LSS_mean(self, z, H0,  Omega_m):
        """
        Calculates the mean Dispersion Measure (DM) contribution from the Large-Scale Structure. 
        
        H0 and Omega_m are treated as dynamical parameters because
        they are varied during the cosmological inference.

        Parameters
        ----------
        z : float
        Source redshift.

        H0 : float
            Hubble constant at z = 0, in units of km s^-1 Mpc^-1.

        Omega_m : float
            Present-day matter density parameter, Ω_m. Dimensionless.

        Returns
        -------
        float
        Mean LSS dispersion measure to redshift z, in pc cm^-3.
        """

        H0_cgs = H0 * 1e5 / constants.Mpc
        h = H0 / 100.0
        Omega_b = 0.02237 / h**2

        # We need to infer H0 and Omega_b
        constant_LSS  = (3* constants.c* Omega_b* H0_cgs* constants.chi_e) / (8*np.pi*constants.G*constants.mp)
        result, _ = scp.quad(self.integrand_LSS, 0, z,  args=(Omega_m,))

        mean = constant_LSS* result/constants.pc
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
        """
        Calculates the mean Dispersion Measure (DM) contribution from the host galaxy. It depends only on
        the redshift of the host galaxy.

        Parameters
        ----------
        z : float
            Source redshift.

        Returns
        -------
        float
            Mean LSS dispersion measure to redshift z, in pc cm^-3.
        """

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
        """
        Estimation of the logarithm of the prior probability for the cosmological variables 
        used in bayesian inference H0 and Omega_m.

        Prameters
        ----------
        theta : array-like
            Parameter vector containing:

            H0 : float
                Hubble constant at z = 0, in units of km s^-1 Mpc^-1.

            Omega_m : float
                Present-day dimensionless matter density parameter.

        Returns
        -------
        float
        Logarithm of the prior probability. Returns 0.0 if 40 < H0 < 100 and 0.1 < Omega_m < 0.9, 
        or else it returns 0.0.
        """
        H0, Omega_m = theta
        if not (40 < H0 < 100):       return -np.inf  # impossible
        if not (0.1 < Omega_m < 0.9): return -np.inf  # impossible
        return 0.0
    
    def log_prob(self, theta, z_arr, DM_obs_arr):
        """
        Estimation of the posterior of the cosmological parameters given the observed 
        FRB dispersion measures. 

        The posterior is given by:

        log P(theta | data) = log P(theta) + log L(data | theta)

        Where the log-likelihood is calculated as:

        log L = -1/2 * sum_i [
            (DM_obs_i - DM_th_i)^2 / sigma_i^2
            + log(2*pi*sigma_i^2)
        ]
        
        Prameters
        ----------
        theta : array-like
            Parameter vector containing:
        
            H0 : float
                Hubble constant at z = 0, in units of km s^-1 Mpc^-1.
        
            Omega_m : float
                Present-day dimensionless matter density parameter.
            
        z_arr : array-like
            Array of FRB source redshifts.

        DM_obs_arr : array-like
            Array of observed dispersion measures in pc cm^-3.
        
        Returns
        -------
        float
        Logarithm of the posterior probability . Returns -inf if the parameters lie 
        outside the allowed prior ranges.
        """
        H0, Omega_m = theta

        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf  # reject this step immediately

        return lp + self.total_log_likelihood(z_arr, DM_obs_arr, H0, Omega_m)

    