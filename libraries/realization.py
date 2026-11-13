import numpy as np
from scipy.integrate import simpson

class realization:

    """Generate mock populations and Gaussian random-field realizations."""
        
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
        method="Gaussian", bias="scalar",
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

        if method == 'Gaussian':
            pass
        elif method == 'log-normal':
            sigma2 = np.var(delta_m)
            delta_m = np.exp(delta_m - sigma2 / 2) - 1
        else:
            raise ValueError("method must be 'Gaussian' or 'log-normal'.")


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
            

        elif bias == 'mass-dependent':
            M_mid = np.sqrt(M[:-1] * M[1:])

            # Total abundance over the entire mass range.
            m_total = np.geomspace(M[0], M[-1], 4097)
            A_total = simpson(hmf.dndM_PS(k, Pk, m_total), x=m_total)

            parents_all = []
            masses_all = []

            for j in range(len(M_mid)):
                
                m = np.geomspace(M[j], M[j + 1], 65)
                dndM = hmf.dndM_PS(k, Pk, m)

                A_j = simpson(dndM, x=m)
                b_j = simpson(dndM * hmf.bias_h(k, Pk, m), x=m) / A_j
                N_j = N_HALO * A_j / A_total

                # Generate halos from this mass bin.
                # weights = np.maximum(1 + b_j * delta_m, 0.0)
                # lambda_halo = N_j * weights / weights.sum()
                # delta_m is the original, mean-zero Gaussian field.
                # N_halo_grid = np.random.poisson(lambda_halo)
                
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
                masses_all.append(np.full(len(ix), M_mid[j]))

            parents = np.concatenate(parents_all, axis=0)
            halo_masses = np.concatenate(masses_all)

        return parents, delta_m, halo_masses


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
        """
        Routine to generate a realisation of a Gaussian field for a given power spectrum.
        
        Parameters
        ------
        N : int
            number of points for the grid
        Lx : float 
            size of the box in x direction
        Ly : float
            size of the box in y direction
        pk : callable
            function that provides the power spectrum p(k). Must return a scalar.
        
        Returns
        ------
        field : NxN array with the values of the Gaussian field delta(k) in Fourier space
        """

        field = np.zeros((N,N), dtype = complex)

        dkx = (2.*np.pi)/Lx # 2π/L
        dky = (2.*np.pi)/Ly # 2π/L

        for ix in range(0, N):
            if ix <= N/2:
                kx = ix*dkx
            else:
                kx = (ix-N)*dkx
        
            for iy in range(0, N):
                if iy <= N/2:
                    ky = iy*dky
                else:
                    ky = (iy-N)*dky
                # absolute value of the k vector
                kval = (kx**2 + ky**2)**0.5
            
                # draw amplitude of each k mode from a zero-mean normal distribution with width given by pk
                field[ix, iy] = np.random.normal(0.,(pk(kval))**0.5) + np.random.normal(0.,(pk(kval))**0.5)*1j
                
        # Now ensure Hermitian symmetry: \delta(-k) = \delta^*(k)
        # Note that \delta_n = \delta_{n+N} and therefore we have to set \delta(2dk,-dk) = \delta^*(2dk,dk)
        for ix in range(int(N/2+1), N):
        
            jx = N-ix
        
            field[ix, 0] = field[jx, 0].real - field[jx, 0].imag*1j
            field[0, ix] = field[0, jx].real - field[0, jx].imag*1j

            for iy in range(1, N):
            
                jy = N-iy
            
                field[ix, iy] = field[jx, jy].real - field[jx, jy].imag*1j

        field[0, 0] =0.0

        return field

        
