import numpy as np
import scipy.integrate as scp
from scipy import optimize as opt

from . import constants

class HMF_library:
    def __init__(self):
        pass

    def sigma2_M(self, k, Pk, M):
        """Return dimensionless sigma^2 at the redshift of Pk.

        Requires M in Msun, k in Mpc^-1, and Pk in Mpc^3.
        """

        R_cm = (2 * constants.G * (M* constants.M_sun) / (constants.Omega_m * constants.H0_cgs**2))**(1/3)
        R = R_cm / constants.Mpc # R in Mpc

        kR = k[:, None] * R[None, :]    # k in Mpc^(-1) or h/Mpc? kR should be dimensionless           
        window = 3 * (np.sin(kR) - kR*np.cos(kR)) / kR**3

        integrand = window**2 * Pk[:, None] * k[:, None]**2

        return scp.simpson(integrand, x=k, axis=0) / (2*np.pi**2)

    def dsigma2_dM(self, k, Pk, M):
        """Return d(sigma^2)/dM in Msun^-1; use sigma2_M input units."""

        R_cm = (2 * constants.G * (M* constants.M_sun) / (constants.Omega_m * constants.H0_cgs**2))**(1/3)
        R = R_cm / constants.Mpc # R in Mpc

        kR = k[:, None] * R[None, :]

        W = 3 * (np.sin(kR) - kR*np.cos(kR)) / kR**3
        dW_dR = (3 / kR**4) * ((kR**2 - 3)*np.sin(kR) + 3*kR*np.cos(kR)) * k[:, None]

        integrand = 2 * W * dW_dR * Pk[:, None] * k[:, None]**2

        dsigma2_dR = scp.simpson(integrand, x=k, axis=0)

        return dsigma2_dR / (2 * np.pi**2) * R / (M * 3)

    def dndM_PS(self, k, Pk, M, delta_c=1.686):
        """Return dn/dM in Mpc^-3 Msun^-1; use sigma2_M input units."""

        rho_crit_cgs = 3 * constants.H0_cgs**2 / (8 * np.pi * constants.G)
        rho_m = constants.Omega_m * rho_crit_cgs * constants.Mpc**3 / constants.M_sun
        sigma2 = self.sigma2_M(k, Pk, M)
        nu = delta_c / np.sqrt(sigma2)
        f_PS = np.sqrt(2 / np.pi) * nu * np.exp(-0.5 * nu**2)

        slope = np.abs(self.dsigma2_dM(k, Pk, M)) / (2 * sigma2)
        return (rho_m / M) * f_PS * slope 

    
    def F_minus_u(self, mass, u, M, cumulative):
        return np.interp(mass, M, cumulative) - u


    def inverse_transform_Sample(self, k, Pk, M, N=100, seed=42):
        """Generate N mock halo masses."""

        Mass_sample = []
        rng = np.random.default_rng(seed)

        dndM = self.dndM_PS(k, Pk, M)
        cumulative = scp.cumulative_trapezoid(dndM, x=M, initial=0)
        cumulative = cumulative / cumulative[-1]  # now a normalized CDF

        for i in range(N):
            u = rng.uniform(0, 1)

            mass = opt.brentq(
                self.F_minus_u,
                M[0], M[-1],
                args=(u, M, cumulative)
            )

            Mass_sample.append(mass)

        return np.array(Mass_sample)
    
    def bias_h(self, k, Pk, M, delta_c=1.686):

        return 1 + (delta_c/self.sigma2_M(k, Pk, M)) - (1/delta_c)