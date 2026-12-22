# Indian Ocean wave-height bias correction

Research code for *Bias Correction of CMIP6-Forced Monthly Mean Significant Wave Height in the Indian Ocean Using Satellite Altimetry*.

This repository compares statistical and machine learning corrections of monthly mean significant wave height against satellite altimetry. The wave simulations use ACCESS-CM2 and EC-Earth3 forcing under SSP1-2.6 and SSP5-8.5. We fit the corrections on 2015-2020 and evaluate them on 2021-2025.

A free-running climate simulation can put a strong monsoon in a different year from the observations. For that reason, the analysis examines interannual variability and offshore exposure alongside paired monthly errors. The exposure analysis supports regional screening. Monthly means cannot resolve storm peaks or design wave heights.

## Start here

Use Python 3.12 and a fresh checkout. Use the launcher to select the forcing and working directory for each script. Run commands from the directory containing [run.py](run.py). On Windows, use a short checkout path to allow room for nested output directories.

```sh
python check_release.py
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash. Then run

```sh
python -m pip install -r requirements.txt
python -m pip check
python run.py --help
```

The offline check uses only the Python standard library. It checks the scripts, input manifest, coastline data and selected settings. It does not download data or train models. [requirements.txt](requirements.txt) records direct dependencies from the reference environment. Use a compatible PyTorch build for your hardware.

## Obtain the inputs

Simulation fields, satellite data and trained weights are excluded. Use your own [Copernicus Marine](https://marine.copernicus.eu/) account and keep credentials outside the checkout.

```sh
python run.py probe
python run.py waves
copernicusmarine login
python run.py obs
python run.py verify
```

- **probe** downloads January 2015 for each forcing and pathway, four files in total. Check this sample before starting the larger transfer.
- **waves** completes the 992 monthly NetCDF files from [CSIRO Phase 1](https://hdl.handle.net/102.100.100/432508). These cover every month in 2015-2025 and June through September in 2026-2034 and 2041-2060. Existing files are skipped. Rerun after an interrupted download.
- **obs** requests daily 2-degree `VAVH_DAILY_MEAN` fields from Copernicus Marine and copies the two files to the second model directory. The table below gives the original inputs. Availability and processing versions can change.
- **verify** checks 996 paths against the SHA-256 values in [inputs.json](inputs.json), including both copies of the satellite fields. Missing files stop the run. Changed bytes trigger a warning. Check coverage, units and processing version before continuing if a provider has revised or re-encoded a file.

| Stream | Dataset ID | Local file |
| --- | --- | --- |
| Multi-year | `cmems_obs-wave_glo_phy-swh_my_multi-l4-2deg_P1D-m` | `swh_obs_global_2004_2020.nc` |
| Near-real-time | `cmems_obs-wave_glo_phy-swh_nrt_multi-l4-2deg_P1D-m` | `swh_obs_global_2021_2025.nc` |

If you have the original satellite files, place them under `data/altimeter_swh/raw/` in both `runs/access_cm2/` and `runs/ec_earth3/` and skip the login and observation download. A newer product with different coverage cannot be substituted without checking the effect on results.

## Reproduce the analysis

After verifying the data, run the following stages in order, or use `python run.py all` for the same sequence. The full run can take hours and may overwrite earlier results. Load only trusted, locally fitted model files.

```sh
python run.py process
python run.py fit
python run.py plots
python run.py analyse
```

| Stage | What it does |
| --- | --- |
| process | Prepares wave and satellite fields and pairs them on the 2-degree grid. |
| fit | Refits the benchmark, seasonal-anomaly and shuffled-row experiments using the 12 archived parameter selections in [settings](settings/). |
| plots | Generates bias, regional and error-distribution diagnostics. |
| analyse | Compares seasonal variability, monsoon exposure and projected changes. Generates maps, bootstrap estimates and the native-grid consistency check. |

For a fresh parameter search, replace `fit` with `python run.py retune` and continue with `plots` and `analyse`. Running `fit` or `all` afterwards restores the archived settings. The `shuffled_rows` experiment shuffles only the training rows. Validation and test periods remain chronological.

## Repository layout

| Directory | Contents |
| --- | --- |
| [workflow](workflow/) | Eight shared stages for preparing observations and simulations, fitting corrections and evaluating errors |
| [experiments/seasonal_anomaly](experiments/seasonal_anomaly/) | Fitting and tuning with the seasonal cycle separated from anomalies |
| [experiments/shuffled_rows](experiments/shuffled_rows/) | Repeated tuning and fitting after shuffling the training rows |
| [settings](settings/) | Selected parameters by forcing, experiment and scenario |
| [analysis](analysis/) | Regional variability, sensitivity tests, exposure screening and maps |

## Where to find results

The launcher creates `runs/access_cm2/` and `runs/ec_earth3/`. Each contains its own data and predictions. The two models share the same workflow. Run the commands above from the repository root so that `run.py` sets the model, scenario and working directory correctly.

- **Benchmark predictions** are in `runs/<forcing>/results/bias_correction/<scenario>/final/test_corrections.csv`.
- **Experiment predictions** are in `runs/<forcing>/experiments/<experiment>/results/bias_correction/<scenario>/final/test_corrections.csv`. Use `seasonal_anomaly` or `shuffled_rows` for the experiment, and `ssp126` or `ssp585` for the scenario.
- **Cross-model summaries** appear in `reports/`. Start with `monsoon_shortlists.csv`, `monsoon_anomalies.csv`, `regional_spread.csv` and `offshore_case_values.csv`.
- **ACCESS-CM2 diagnostics** include `reports/grid_check.csv`, `reports/monthly_diagnostics/` and `reports/sensitivity_checks/`. Maps are saved in `reports/figures/`. [Coastline coordinates](analysis/coastline.json) come from Natural Earth at 1:50 million scale.

Generated data, fitted models and reports are ignored by Git.

## Reference checks

| Quantity per forcing and pathway | Expected value |
| --- | ---: |
| Retained ocean cells | 626 |
| Paired cell-months, 2015-2025 | 82,632 |
| Test rows including interpolated March 2023 | 37,560 |
| Test rows excluding March 2023 | 36,934 |
| Training climatology RMSE on observed test months | About 0.2148 m |

The historical altimeter climatology identifies 35 of 36 high-exposure cells in the monsoon screening comparison. For the matched grid consistency check, inspect `max_residual` in `grid_check.csv` against a tolerance of 1e-10 m. Agreement after re-aggregation measures conservation at the coarse scale.

The archived settings record hyperparameters. Fitting starts from scratch, so results can vary across hardware and library builds. In a repeat fit for ACCESS-CM2 under SSP1-2.6, Ridge and MLP reproduced the reference scores at the reported precision. XGBoost and U-Net differed, with U-Net RMSE about 0.272 m compared with 0.257 m in the reference run. Full retuning across all four combinations and a fresh authenticated satellite download have not been independently verified.
