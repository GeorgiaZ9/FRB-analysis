# FRB-analysis

A notebook-based project for simulating fast radio bursts (FRBs) and exploring their use in cosmology. It generates mock FRB samples, models their dispersion measures (DM), infers cosmological parameters, and investigates correlations between FRBs and galaxies.

## Project description

- Generates mock FRB redshifts and dispersion measures, including large-scale structure and host-galaxy contributions.
- Estimates the Hubble constant (`H0`) and matter density parameter (`Omega_m`) using MCMC sampling with `emcee`.
- Creates mock FRB and galaxy populations around halo centres and estimates their spatial cross-correlation.
- Generates two-dimensional Gaussian random fields from a power spectrum.

## Folder structure

| File | Purpose |
| --- | --- |
| `FRB_emcee.ipynb` | Main analysis: DM modelling, mock-data inference of `H0` and `Omega_m`, and correlation experiments for populations in shared or independent halos. |
| `FRB_G_correlation.ipynb` | Constructs halo using Gaussian random fields. |
| `libraries/constants.py` | Physical constants, unit conversions, and reference cosmological parameters based on Astropy's Planck18 cosmology. |
| `libraries/FRBs_library.py` | Redshift sampling, DM models, likelihoods, priors, and posterior evaluation. |
| `libraries/FRB_Gal_correlation.py` | Angular power-spectrum calculation and a Landy–Szalay cross-correlation estimator. |
| `libraries/realization.py` | Mock halo positions, clustered populations, and Gaussian random-field generation. |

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

## Running the analysis

1. Launch JupyterLab from the `FRB-analysis` folder so local imports and paths such as `data/Pk.txt` resolve correctly.
2. Open `FRB_emcee.ipynb` for the main simulation and inference workflow, or `FRB_G_correlation.ipynb` for the Gaussian-field exploration.
3. Run cells in order from the top. Adjust sample sizes, model parameters, or random seeds in the relevant cells to explore different cases.
4. Inspect the plots and inference results directly in the notebooks.

The MCMC and repeated correlation calculations can take time. For an initial exploration, reduce the sampling steps or population sizes. Pairwise-distance calculations in the correlation estimator can also use substantial memory for large catalogues.

