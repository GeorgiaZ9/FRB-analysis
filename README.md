# FRB-analysis

A notebook-based project for simulating fast radio bursts (FRBs) and exploring their use in cosmology. This is a 2 dimensional toy model, which has served as a proof of concept for understanding halo bias, sampling, correlation functions and the reconstruction of clustering statistics. It generates mock FRB samples, models their dispersion measures (DM), infers cosmological parameters, and investigates correlations between FRBs and galaxies.

## Project description

- Generates mock FRB redshifts and dispersion measures, including large-scale structure and host-galaxy contributions.
- Estimates the Hubble constant (`H0`) and matter density parameter (`Omega_m`) using MCMC sampling with `emcee`.
- Creates mock FRB and galaxy populations around halo centres and estimates their spatial cross-correlation.
- Generates two-dimensional Gaussian random fields from a power spectrum.

## Folder structure

| File | Purpose |
| --- | --- |
| `notebooks/FRB_inference.ipynb` | Mock FRB redshifts and DMs, cosmological inference, and halo-mass-function sampling. |
| `notebooks/FRB_G_uniform_halos.ipynb` | Correlation experiments with uniformly distributed halo centres. |
| `notebooks/FRB_G_const_bias.ipynb` | Gaussian matter-field simulations with log-normal halo intensity from `data/Pk.txt`, using one constant halo bias. |
| `notebooks/FRB_G_Mass_dependent_bias.ipynb` | Gaussian matter-field simulations with log-normal halo intensity from `data/Pk.txt`, using mass-dependent halo bias. |
| `libraries/constants.py` | Physical constants, unit conversions, and reference cosmological parameters based on Astropy's Planck18 cosmology. |
| `libraries/FRBs_library.py` | Redshift sampling, DM models, likelihoods, priors, and posterior evaluation. |
| `libraries/FRB_Gal_correlation.py` | Angular power-spectrum calculation and a Landy–Szalay cross-correlation estimator. |
| `libraries/realization.py` | Mock halo positions, clustered populations, and Gaussian random-field generation. |
| `libraries/HMF_library.py` | Mass variance, Press-Schechter halo abundance, mass sampling, and halo bias. |

## Simulation notebook layout

Both power-spectrum notebooks follow the same order: imports and input spectrum, parameters and random catalogues, and a Gaussian matter-field simulation with log-normal halo intensity. Each simulation includes the spatial map, cross-correlations, and the halo correlation ratio. Variables ending in `_G` hold the Gaussian-field results.

Run the main notebooks with `notebooks/` as the working directory, from top to bottom. Their imports and data paths use `..` to access the project folder. Change the parameter cell to configure the simulation. These notebooks retain the current 2D toy construction; projecting the 3D matter spectrum to a calibrated angular spectrum is a separate modelling step.

## Setup

Use Python with NumPy 2.0 or newer (`np.trapezoid` is used in the code). From the project folder, create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the required packages and start JupyterLab:

```bash
python -m pip install "numpy>=2.0" scipy astropy matplotlib emcee corner tqdm jupyterlab
jupyter lab
```


