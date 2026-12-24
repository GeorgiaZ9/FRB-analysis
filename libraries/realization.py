import numpy as np
from scipy.integrate import simpson
from scipy import interpolate
from scipy.signal import correlate

class realization:

    """Generate mock populations and Gaussian random-field realizations."""

    @staticmethod
    def make_pk_interpolator(k, Pk):
        """Build a log-log interpolator from a tabulated power spectrum.

        The returned callable accepts scalars or arrays. Non-positive query
        wavenumbers return zero; positive values outside the table retain the
        notebooks' log-log linear extrapolation. Build it once per spectrum.
        """
        k = np.asarray(k, dtype=float)
        Pk = np.asarray(Pk, dtype=float)
        if k.ndim != 1 or Pk.shape != k.shape or k.size < 2:
            raise ValueError("k and Pk must be matching 1D arrays with at least two points.")
        if not (np.all(np.isfinite(k)) and np.all(np.isfinite(Pk))):
            raise ValueError("k and Pk must contain only finite values.")
        if np.any(k <= 0) or np.any(Pk <= 0) or np.any(np.diff(k) <= 0):
            raise ValueError("k must be positive and strictly increasing; Pk must be positive.")

        log_pk_int = interpolate.interp1d(
            np.log10(k), np.log10(Pk), kind="linear", fill_value="extrapolate"
        )

        def pk_int(kval):
            kval = np.asarray(kval, dtype=float)
            positive = kval > 0
            power = np.zeros_like(kval)
            power[positive] = 10.0 ** log_pk_int(np.log10(kval[positive]))
            return power.item() if power.ndim == 0 else power

        return pk_int
        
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

    @staticmethod
    def construct_halo_from_Pk(kspace_field, L, N_GRID, N_HALO, 
        b_halo=2.0, sigma_delta=0.1,
        bias="scalar",
        M=np.geomspace(1e10, 1e16, 31),
        n_mass_bins=60,
        k=None, Pk=None, hmf=None,
        ):
        """
        Construct a halo distribution of (x, y) points in a square box of length L out of an input matter power spectrum.
        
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
        config_field = (np.fft.ifft2(kspace_field) * kspace_field.size**0.5).real

        if config_field.shape != (N_GRID, N_GRID):
            raise ValueError("kspace_field must have shape (N_GRID, N_GRID).")

        delta_m = config_field - config_field.mean()
        # std = delta_m.std()

        # if std == 0:
        #     raise ValueError("Cannot rescale a field with zero variance.")

        # delta_m = sigma_delta * delta_m / std

        if bias == 'scalar':
            # One bias for the whole halo population.
            # weights = np.maximum(1 + b_halo * delta_m, 0.0)
            # lambda_halo = N_HALO * weights / weights.sum()
            # N_halo_grid = np.random.poisson(lambda_halo)

            log_w = b_halo * delta_m # delta_m must be gaussian!!!
            weights = np.exp(log_w - log_w.max())     # log-normal, always > 0
            lambda_halo = N_HALO * weights / weights.sum()
            N_halo_grid = np.random.poisson(lambda_halo)

            iy, ix = np.repeat(
                np.indices(N_halo_grid.shape).reshape(2, -1),
                N_halo_grid.ravel(),
                axis=1,
            )

            x_halo = (ix + np.random.random(len(ix))) * L / N_GRID
            y_halo = (iy + np.random.random(len(iy))) * L / N_GRID

            parents = np.column_stack([x_halo, y_halo])
            halo_masses = None
            biases = None
            

        elif bias == 'mass-dependent':
            M_mid = np.sqrt(M[:-1] * M[1:])
            
            # Total abundance over the entire mass range.
            m_total = np.geomspace(M[0], M[-1], 4097)
            A_total = simpson(hmf.dndM_PS(k, Pk, m_total), x=m_total)

            parents_all = []
            masses_all = []

            biases = []
            for j in range(len(M_mid)):
                
                m = np.geomspace(M[j], M[j + 1], 65)
                dndM = hmf.dndM_PS(k, Pk, m)

                A_j = simpson(dndM, x=m)

                b_j = simpson(dndM * hmf.bias_h(k, Pk, m), x=m) / A_j
                biases.append(b_j)

                N_j = N_HALO * A_j / A_total
                
                log_w = b_j * delta_m # delta_m must be Gaussian!!!!
                weights = np.exp(log_w - log_w.max())
                lambda_halo = N_j * weights / weights.sum()
                N_halo_grid = np.random.poisson(lambda_halo)

                iy, ix = np.repeat(
                    np.indices(N_halo_grid.shape).reshape(2, -1),
                    N_halo_grid.ravel(),
                    axis=1,
                )

                x_halo = (ix + np.random.random(len(ix))) * L / N_GRID
                y_halo = (iy + np.random.random(len(iy))) * L / N_GRID

                parents_all.append(np.column_stack([x_halo, y_halo]))
                
                # sampled_masses = hmf.inverse_transform_Sample(k, Pk, m, N=len(ix), seed=np.random.randint(0, 2**31 - 1))
                
                # masses_all.append(sampled_masses)
                masses_all.append(np.full(len(ix), M_mid[j]))

            parents = np.concatenate(parents_all, axis=0)
            halo_masses = np.concatenate(masses_all)

        return parents, delta_m, biases, halo_masses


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


    
    @staticmethod
    def power_law(k, n=-3):
        """
        Power-law spectrum.
        
        Parameters
        ------
        k : float
            wavenumber
        n : float
            power law index
            
        Returns
        ------
        result : power spectrum at given wavenumber k
        """
        return (k+1e-3)**n #offset to prevent division by zero for small k

    
    @staticmethod
    def gen_2Dgaussian_field(N, Lx, Ly, pk):
        """Return Hermitian Fourier coefficients with discrete mean power pk(k).

        pk must accept an array of wavenumbers. The zero mode is fixed to zero.
        """
        # Wavenumber of each Fourier mode generated from https://numpy.org/doc/2.5/reference/generated/numpy.fft.fftfreq.html
        kx = 2 * np.pi * np.fft.fftfreq(N, d=Lx / N)
        ky = 2 * np.pi * np.fft.fftfreq(N, d=Ly / N)
        k = np.sqrt(kx[:, None]**2 + ky[None, :]**2)

        # Leave the zero mode at zero so the resulting map has mean zero.
        amplitude = np.zeros_like(k)
        nonzero = k > 0
        amplitude[nonzero] = np.sqrt(pk(k[nonzero]))


        # Real noise gives Hermitian Fourier coefficients; the real, even
        # amplitude preserves their symmetry.
        noise = np.random.standard_normal((N, N))
        field = np.fft.fft2(noise, norm="ortho") * amplitude
        return field
    