"""Read-only scientific audit of saved wave-correction results.

Run with the existing scientific Python environment. All writes are confined to
this directory. No pipeline is imported, no existing model is fitted, and input
file hashes are checked again on exit. Existing training climatologies (including
their original target filling) are used for the two additional fixed baselines.
"""
from pathlib import Path
import hashlib
import json
import platform
import re
import sys
import traceback

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import wasserstein_distance

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parents[1] / "reports/sensitivity_checks"
OUT.mkdir(parents=True, exist_ok=True)
SCENARIOS = ("ssp126", "ssp585")
KEY = ["ym", "lat", "lon"]
GROUP = ["lat", "lon", "month"]
REGIONS = {"Whole ROI": (-31, 25, 51, 100),
           "Arabian Sea": (5, 25, 51, 75),
           "Bay of Bengal": (5, 25, 80, 100),
           "Equatorial IO": (-5, 5, 51, 100),
           "South tropical IO": (-31, -5, 51, 100)}
VARIANTS = {"Main": "results/bias_correction/{sc}/final",
            "Exp01": "experiments/seasonal_anomaly/results/bias_correction/{sc}/final",
            "Exp02": "experiments/shuffled_rows/results/bias_correction/{sc}/final"}
RAW = "Raw model"
CLIM = "Observed training climatology"
DELTA = "Local seasonal mean correction"
CORE = [RAW, CLIM, DELTA, "Main: 5. EQM (per-cell)", "Main: MLP",
        "Main: LightGBM", "Main: XGBoost", "Exp01: Ridge", "Exp01: MLP",
        "Exp02: MLP"]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return value


def output(name):
    dest = (OUT / name).resolve()
    if dest.parent != OUT:
        raise ValueError("Audit output escaped its dedicated directory")
    return dest


def save_json(name, value):
    output(name).write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding="utf-8")


def save_csv(name, records):
    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    frame.to_csv(output(name), index=False)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def protected_inputs():
    paths = set()
    for folder in ("experiments", "results"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix.lower() in {".py", ".csv", ".json", ".joblib", ".tex", ".bib", ".pdf", ".png"}:
                paths.add(path)
    for sc in SCENARIOS:
        paths.add(ROOT / f"data/final_swh_processed/paired_swh_{sc}_2015-2025.csv")
        paths.add(ROOT / f"data/cowclip_phase1/{sc}/ACCESS-CM2/ww3.201501_hs_mean.nc")
    paths.update((ROOT / "data/altimeter_swh/raw").glob("*.nc"))
    return sorted(paths)


def load_csv(path):
    d = pd.read_csv(path, parse_dates=["time"])
    d["ym"] = d.time.dt.to_period("M").astype(str)
    d["year"] = d.time.dt.year
    d["month"] = d.time.dt.month
    assert not d.duplicated(KEY).any(), str(path)
    return d.sort_values(KEY).reset_index(drop=True)


def metrics(y, p, weights=None):
    y, p = np.asarray(y, float), np.asarray(p, float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid], p[valid]
    w = np.ones(len(y)) if weights is None else np.asarray(weights, float)[valid]
    e = p - y
    mse = np.average(e * e, weights=w)
    obsvar = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    result = {"n": len(y), "RMSE": np.sqrt(mse), "MAE": np.average(abs(e), weights=w),
              "Bias": np.average(e, weights=w), "R2": 1 - mse / obsvar,
              "negative_predictions": int((p < 0).sum())}
    if weights is None:
        for q in (0.9, 0.95, 0.99, 0.999):
            result[f"P{100*q:g}"] = np.quantile(abs(e), q)
    return result


def region_mask(d, bounds):
    a, b, c, e = bounds
    return d.lat.between(a, b).to_numpy() & d.lon.between(c, e).to_numpy()


def observation_audit():
    print("Reconstructing pre-fill monthly coverage from the raw satellite files...", flush=True)
    parts, metadata = [], {}
    for stream, name in [("MY", "swh_obs_global_2004_2020.nc"), ("NRT", "swh_obs_global_2021_2025.nc")]:
        path = ROOT / "data/altimeter_swh/raw" / name
        with xr.open_dataset(path) as ds:
            times = pd.DatetimeIndex(ds.time.values)
            attrs = {str(k): str(v) for k, v in ds.attrs.items()}
            metadata[stream] = {"file": str(path.relative_to(ROOT)), "attributes": attrs,
                                "variable_attributes": {str(k): str(v) for k, v in ds.VAVH_DAILY_MEAN.attrs.items()},
                                "actual_time_start": str(times.min()), "actual_time_end": str(times.max()),
                                "n_time_records": len(times), "duplicate_days": int(times.normalize().duplicated().sum())}
            da = ds.VAVH_DAILY_MEAN.sel(time=slice("2015-01-01", "2025-12-31"),
                                      latitude=slice(-31, 25), longitude=slice(51, 100)).load()
            days = da.resample(time="1MS").count("time")
            mean = da.resample(time="1MS").mean("time", skipna=True)
            frame = xr.Dataset({"n_valid_days": days, "original_obs_monthly": mean}).to_dataframe().reset_index()
            frame = frame.rename(columns={"latitude": "lat", "longitude": "lon"})
            frame["ym"] = pd.to_datetime(frame.time).dt.to_period("M").astype(str)
            frame["stream"] = stream
            parts.append(frame.drop(columns="time"))
            if stream == "NRT":
                march = ds.VAVH_DAILY_MEAN.sel(time=slice("2023-03-01", "2023-03-31"))
                metadata[stream]["march_2023_time_records"] = march.sizes["time"]
                metadata[stream]["march_2023_global_finite_values"] = int(march.notnull().sum().values)
        print(f"  {stream}: {len(frame):,} ROI monthly grid entries checked", flush=True)
    cov = pd.concat(parts, ignore_index=True)
    assert not cov.duplicated(KEY).any(), "The raw streams have overlapping month/cell entries"
    metadata["continuity"] = {
        "overlap_months": sorted(set(parts[0].ym) & set(parts[1].ym)),
        "interpretation": "No coincident MY/NRT samples are available in these input files. Changes between nonoverlapping eras cannot identify calibration differences separately from real variability.",
        "merged_file_attributes_caveat": "Global attributes describe the merged download and are not necessarily per-record processing histories.",
        "gap_cause": "Zero valid values in the saved March field establish a gap in this input, not whether the provider archive or acquisition caused it."}
    model_meta = {}
    for sc in SCENARIOS:
        path = ROOT / f"data/cowclip_phase1/{sc}/ACCESS-CM2/ww3.201501_hs_mean.nc"
        with xr.open_dataset(path) as ds:
            attrs = {str(k): str(v) for k, v in ds.attrs.items()}
            model_meta[sc] = {"attributes": attrs, "hs_attributes": {str(k): str(v) for k, v in ds.hs.attrs.items()},
                              "ensemble_member_attributes": {k: v for k, v in attrs.items() if re.search("member|variant|ensemble|realization|nudg|initial", k, re.I)}}
    metadata["model_metadata"] = model_meta
    save_json("source_metadata.json", metadata)
    return cov, metadata


def decompose(d, y, p):
    frame = d[GROUP].copy()
    frame["y"], frame["p"] = y, p
    mu = frame.groupby(GROUP)[["y", "p"]].transform("mean")
    ay, ap = y - mu.y.to_numpy(), p - mu.p.to_numpy()
    mse = np.mean((p - y) ** 2)
    mean_mse = np.mean((mu.p.to_numpy() - mu.y.to_numpy()) ** 2)
    anomaly_mse = np.mean((ap - ay) ** 2)
    assert np.isclose(mse, mean_mse + anomaly_mse, rtol=1e-10, atol=1e-12)
    vp, vy = np.mean(ap * ap), np.mean(ay * ay)
    if vp < 1e-20:
        vp = 0.0
    cov = np.mean(ap * ay)
    return {"n": len(d), "RMSE": np.sqrt(mse), "local_seasonal_mean_error_RMSE": np.sqrt(mean_mse),
            "within_group_anomaly_RMSE": np.sqrt(anomaly_mse),
            "observed_anomaly_variance": vy, "prediction_anomaly_variance": vp,
            "anomaly_variance_ratio_to_observations": vp / vy,
            "anomaly_correlation_diagnostic_only": cov / np.sqrt(vp * vy) if vp > 0 else np.nan,
            "anomaly_R2_diagnostic": 1 - anomaly_mse / vy}


def bootstrap(d, predictions, valid, sc):
    months = pd.period_range("2021-01", "2025-12", freq="M").astype(str)
    n = pd.Series(valid.astype(int), index=d.ym).groupby(level=0).sum().reindex(months).to_numpy()
    sse = {}
    for name in CORE:
        errors = (predictions[name] - d.obs_swh.to_numpy()) ** 2
        sse[name] = pd.Series(np.where(valid, errors, 0.0), index=d.ym).groupby(level=0).sum().reindex(months).to_numpy()
    contrasts = [("Main: MLP", RAW), ("Main: MLP", CLIM), ("Main: MLP", DELTA),
                 ("Exp01: Ridge", CLIM), ("Exp01: MLP", CLIM), ("Main: MLP", "Main: LightGBM")]
    rows = []
    for length in (3, 6, 12):
        rng = np.random.default_rng(20261115 + length)
        starts = rng.integers(0, 60, (4000, int(np.ceil(60 / length))))
        indices = ((starts[:, :, None] + np.arange(length)) % 60).reshape(4000, -1)[:, :60]
        counts = n[indices].sum(axis=1)
        rmses = {name: np.sqrt(vals[indices].sum(axis=1) / counts) for name, vals in sse.items()}
        for a, b in contrasts:
            diffs = rmses[a] - rmses[b]
            point = np.sqrt(sse[a].sum() / n.sum()) - np.sqrt(sse[b].sum() / n.sum())
            lo, hi = np.quantile(diffs, [.025, .975])
            rows.append({"scenario": sc, "method_a": a, "method_b": b,
                         "difference_definition": "RMSE(a) minus RMSE(b); negative favours a",
                         "block_length_months": length, "replicates": 4000,
                         "RMSE_difference": point, "CI95_lower": lo, "CI95_upper": hi,
                         "bootstrap_fraction_a_lower": np.mean(diffs < 0)})
    return rows


def main():
    coverage, source_meta = observation_audit()
    metric_rows, verify_rows, coverage_rows, annual_rows, region_rows = [], [], [], [], []
    anomaly_rows, distribution_rows, boot_rows, ridge_rows = [], [], [], []
    prediction_audit, clim_audit, native_audit = {}, {}, {}
    for sc in SCENARIOS:
        print(f"Checking {sc}: saved predictions, fixed baselines and variability...", flush=True)
        paired = load_csv(ROOT / f"data/final_swh_processed/paired_swh_{sc}_2015-2025.csv")
        paired = paired.merge(coverage, on=KEY, how="left", validate="one_to_one")
        assert paired.n_valid_days.notna().all()
        direct = paired.n_valid_days.to_numpy() > 0
        delta_obs = (paired.loc[direct, "obs_swh"] - paired.loc[direct, "original_obs_monthly"]).abs()
        assert delta_obs.max() < 1e-5, "Observed monthly reconstruction does not match paired targets"
        train = paired[paired.year <= 2020].copy()
        test = paired[paired.year >= 2021].copy().sort_values(KEY).reset_index(drop=True)
        assert len(train) == 45072 and len(test) == 37560
        assert test.groupby("ym").size().eq(626).all()
        climatology = train.groupby(GROUP)[["obs_swh", "model_swh"]].mean().rename(columns={"obs_swh": "obs_clim", "model_swh": "model_clim"})
        test = test.merge(climatology.reset_index(), on=GROUP, validate="many_to_one")
        assert np.isfinite(test[["obs_clim", "model_clim"]].to_numpy()).all()
        predictions = {RAW: test.model_swh.to_numpy(), CLIM: test.obs_clim.to_numpy(),
                       DELTA: (test.model_swh + test.obs_clim - test.model_clim).to_numpy()}
        for variant, template in VARIANTS.items():
            base = ROOT / template.format(sc=sc)
            saved = load_csv(base / "test_corrections.csv")
            assert saved[KEY].equals(test[KEY])
            np.testing.assert_allclose(saved[["model_swh", "obs_swh"]], test[["model_swh", "obs_swh"]], rtol=0, atol=1e-12)
            stored = json.loads((base / "final_results.json").read_text())
            for method, original in stored.items():
                pred = saved.model_swh.to_numpy() + saved[method].to_numpy()
                label = f"{variant}: {method}"
                predictions[label] = pred
                calculated = metrics(test.obs_swh, pred)
                for field in ("RMSE", "MAE", "Bias", "R2", "P99"):
                    err = abs(calculated[field] - original[field])
                    verify_rows.append({"scenario": sc, "variant": variant, "method": method, "metric": field,
                                        "saved": original[field], "recomputed": calculated[field], "abs_difference": err})
                    assert err < 1e-8, (sc, variant, method, field, err)
            if variant == "Exp01":
                c = pd.read_csv(base / "climatology.csv").set_index(GROUP).sort_index()
                np.testing.assert_allclose(c.loc[climatology.index, ["obs_clim", "model_clim"]], climatology, rtol=0, atol=1e-12)
                clim_audit[sc] = {"matches_original_2015_2020_training_climatology": True,
                                  "n_cell_calendar_month_groups": len(climatology),
                                  "training_observations_per_group": train.groupby(GROUP).size().unique().tolist()}
        primary = test.n_valid_days.to_numpy() > 0
        views = {"original_all_targets": np.ones(len(test), dtype=bool),
                 "exclude_March_2023": test.ym.ne("2023-03").to_numpy(),
                 "primary_observed_targets": primary,
                 "coverage_at_least_5_days": test.n_valid_days.to_numpy() >= 5,
                 "coverage_at_least_10_days": test.n_valid_days.to_numpy() >= 10}
        monthly_valid = test.groupby("ym").n_valid_days.transform("sum").to_numpy()
        kind = np.where(primary, "observed", np.where(monthly_valid == 0, "whole_month_temporal_fill", "partial_month_spatial_fill"))
        cov_out = test[KEY + ["year", "month", "stream", "n_valid_days"]].copy()
        cov_out["target_provenance"] = kind
        if sc == SCENARIOS[0]:
            save_csv("test_target_coverage.csv", cov_out)
            save_csv("all_target_coverage.csv", paired[KEY + ["year", "month", "stream", "n_valid_days"]])
            save_csv("monthly_observation_coverage.csv", cov_out.groupby(["ym", "target_provenance"], as_index=False).agg(
                n_cell_months=("lat", "size"), median_valid_days=("n_valid_days", "median"), minimum_valid_days=("n_valid_days", "min")))
        coverage_rows.append({"scenario": sc, "training_filled_targets": int((train.n_valid_days == 0).sum()),
                              "test_filled_targets": int((~primary).sum()), "test_temporal_filled_targets": int((kind == "whole_month_temporal_fill").sum()),
                              "test_spatial_filled_targets": int((kind == "partial_month_spatial_fill").sum()),
                              "observed_targets": int(primary.sum()), "observed_targets_at_least_5_days": int(views["coverage_at_least_5_days"].sum()),
                              "observed_targets_at_least_10_days": int(views["coverage_at_least_10_days"].sum()),
                              "maximum_direct_monthly_reconstruction_difference_m": delta_obs.max()})
        for view, use in views.items():
            for name, pred in predictions.items():
                row = {"scenario": sc, "sample": view, "method": name, **metrics(test.obs_swh.to_numpy()[use], pred[use])}
                row["skill_vs_training_climatology"] = 1 - row["RMSE"] ** 2 / np.mean((predictions[CLIM][use] - test.obs_swh.to_numpy()[use]) ** 2)
                metric_rows.append(row)
        for name in CORE:
            pred = predictions[name]
            for year in range(2021, 2026):
                use = primary & test.year.eq(year).to_numpy()
                annual_rows.append({"scenario": sc, "method": name, "year": year, **metrics(test.obs_swh.to_numpy()[use], pred[use])})
            for region, bounds in REGIONS.items():
                use = primary & region_mask(test, bounds)
                sub = test.loc[use].copy()
                y, p = sub.obs_swh.to_numpy(), pred[use]
                region_rows.append({"scenario": sc, "method": name, "region": region, **metrics(y, p)})
                anomaly_rows.append({"scenario": sc, "method": name, "region": region, **decompose(sub, y, p)})
                for month in range(1, 13):
                    m = sub.month.eq(month).to_numpy()
                    yy, pp = y[m], p[m]
                    oq, pq = np.quantile(yy, [.1, .5, .9, .95, .99]), np.quantile(pp, [.1, .5, .9, .95, .99])
                    row = {"scenario": sc, "method": name, "region": region, "month": month, "n": int(m.sum()),
                           "observed_mean_swh": yy.mean(), "predicted_mean_swh": pp.mean(),
                           "observed_variance_swh": yy.var(), "predicted_variance_swh": pp.var(),
                           "wasserstein_distance_swh_m": wasserstein_distance(yy, pp)}
                    for q, a, c in zip((10, 50, 90, 95, 99), oq, pq):
                        row[f"observed_SWH_Q{q}"] = a
                        row[f"predicted_SWH_Q{q}"] = c
                        row[f"SWH_Q{q}_difference"] = c - a
                    distribution_rows.append(row)
            weights = np.cos(np.deg2rad(test.loc[primary, "lat"].to_numpy()))
            metric_rows.append({"scenario": sc, "sample": "primary_cos_latitude_weighted", "method": name,
                                **metrics(test.obs_swh.to_numpy()[primary], pred[primary], weights)})
        boot_rows.extend(bootstrap(test, predictions, primary, sc))
        model_anom = (test.model_swh - test.model_clim).to_numpy()
        corrected_ridge_anom = predictions["Exp01: Ridge"] - test.obs_clim.to_numpy()
        design = np.column_stack([model_anom, test.lat, test.lon, np.ones(len(test))])
        coefficients, *_ = np.linalg.lstsq(design, corrected_ridge_anom, rcond=None)
        ridge_rows.append({"scenario": sc, "diagnostic": "Recover the existing linear prediction function from saved test outputs; no correction model is fitted",
                           "retained_model_anomaly_coefficient": coefficients[0], "residual_correction_model_anomaly_coefficient": coefficients[0] - 1,
                           "latitude_coefficient": coefficients[1], "longitude_coefficient": coefficients[2], "intercept": coefficients[3],
                           "maximum_function_reconstruction_error_m": np.max(abs(design @ coefficients - corrected_ridge_anom))})
        try:
            import joblib
            fitted = joblib.load(ROOT / VARIANTS["Main"].format(sc=sc) / "models/mlp.joblib")
            scaler, estimator = fitted.named_steps["standardscaler"], fitted.named_steps["mlpregressor"]
            reproduced = test.model_swh.to_numpy() + fitted.predict(test[["model_swh", "lat", "lon", "month"]].to_numpy())
            prediction_audit[sc] = {"saved_MLP_prediction_max_difference": np.max(abs(reproduced - predictions["Main: MLP"])),
                                     "scaler_n_samples_seen": scaler.n_samples_seen_, "expected_training_rows": len(train),
                                     "scaler_mean_max_difference_from_training_only": np.max(abs(scaler.mean_ - train[["model_swh", "lat", "lon", "month"]].mean().to_numpy())),
                                     "random_state": estimator.random_state, "early_stopping": estimator.early_stopping,
                                     "validation_fraction": estimator.validation_fraction, "n_iter_no_change": estimator.n_iter_no_change,
                                     "actual_training_iterations": estimator.n_iter_}
        except Exception as exc:
            prediction_audit[sc] = {"saved_model_check_unavailable": str(exc)}
        nf = pd.read_csv(OUT.parent / 'grid_check.csv')
        case = nf[(nf.scenario == sc) & (~nf.pooled)]
        assert len(case)==60 and case.cells.sum()==37560 and case.max_residual.max()<1e-10
        native_audit[sc] = dict(n=int(case.cells.sum()), maximum_absolute_reaggregation_difference_m=case.max_residual.max())
        print(f"  {sc}: metrics and block resampling complete; {primary.sum():,} observed test targets", flush=True)
    save_csv("metrics.csv", metric_rows)
    save_csv("saved_results_reproduction.csv", verify_rows)
    save_csv("coverage_summary.csv", coverage_rows)
    save_csv("year_by_year.csv", annual_rows)
    save_csv("regional_scores.csv", region_rows)
    save_csv("anomaly_variance_and_error_decomposition.csv", anomaly_rows)
    save_csv("regional_monthly_SWH_distributions.csv", distribution_rows)
    save_csv("paired_temporal_block_uncertainty.csv", boot_rows)
    save_csv("ridge_anomaly_response.csv", ridge_rows)
    save_json("saved_model_and_scaler_audit.json", prediction_audit)
    save_json("climatology_reproduction.json", clim_audit)
    save_json("native_reaggregation_saved_checks.json", native_audit)
    methodological_notes = {
        "no_training": "Only saved corrections/model predictions and training means are used. No existing estimator is refitted; np.linalg.lstsq recovers an existing linear function for diagnosis.",
        "baseline_period": "2015-2020 only; same original training targets as saved fitted methods, including original fills",
        "primary_sample": "2021-2025 target cell-months with at least one finite original VAVH_DAILY_MEAN day, before this project's spatial or temporal fill",
        "anomalies": "Descriptive held-out anomalies are centred within each cell/calendar-month group using the common evaluation sample. Test means are used only for diagnostic decomposition, never baseline fitting or prediction.",
        "variance": "Population mean squared centred anomalies, equally weighted over retained cell-months; short sample uncertainty remains",
        "bootstrap": "4000 circular moving-block resamples of 60 calendar positions; lengths 3, 6, 12 months; complete spatial fields retained, excluded targets receive zero count. Conditional on fitted models; does not include training/tuning/observational uncertainty. Only five test years.",
        "weights": "Primary scores equal-cell-month; sensitivity scores use cos(latitude). No training weights are changed.",
        "distribution_quantiles": "SWH_Q columns are percentiles of monthly wave HEIGHT, not percentiles of absolute prediction error. P columns in metrics.csv remain absolute ERROR percentiles.",
        "selection_audit": "Current source uses fixed chronological validation, scaler pipelines and seed 42. Notes describe 2015-2020 drag screening but also flag its original numerical evidence as unreproducible. Test-informed historical decisions cannot be excluded from code alone.",
        "simulation": "WW3 metadata identify the scenario but omit the climate forcing member and initialization/nudging details; archive documentation is still needed."}
    save_json("methods_and_limits.json", methodological_notes)
    m = pd.DataFrame(metric_rows)
    compact = m[(m["sample"] == "primary_observed_targets") & m.method.isin(CORE)]
    save_csv("key_primary_scores.csv", compact)
    av = pd.DataFrame(anomaly_rows)
    lines = ["Sensitivity checks for the ACCESS-CM2 benchmark.", "",
             "PRIMARY OBSERVED-TARGET SCORES", compact[["scenario", "method", "n", "RMSE", "MAE", "Bias", "P99", "skill_vs_training_climatology"]].to_string(index=False),
             "", "WITHIN-TEST CELL/CALENDAR-MONTH ANOMALY VARIANCE", av[av.region.eq("Whole ROI")][["scenario", "method", "anomaly_variance_ratio_to_observations", "within_group_anomaly_RMSE"]].to_string(index=False),
             "", "TARGET COVERAGE", pd.DataFrame(coverage_rows).to_string(index=False),
             "", "RIDGE ANOMALY RESPONSE", pd.DataFrame(ridge_rows).to_string(index=False),
             "", "LIMITATIONS", *[f"{k}: {v}" for k, v in methodological_notes.items()]]
    output("audit_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [RAW, "Main: 5. EQM (per-cell)", "Main: MLP", CLIM, DELTA, "Exp01: Ridge", "Exp01: MLP"]
    short = ["Raw", "Per-cell EQM", "Main MLP", "Climatology", "Seasonal delta", "Anomaly Ridge", "Anomaly MLP"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    for j, sc in enumerate(SCENARIOS):
        vals = compact[compact.scenario.eq(sc)].set_index("method").loc[labels]
        axes[0, j].bar(np.arange(len(labels)), vals.RMSE, color="#0072B2")
        axes[0, j].set(title=sc.upper(), ylabel="Observed-target RMSE (m)")
        var = av[av.scenario.eq(sc) & av.region.eq("Whole ROI")].set_index("method").loc[labels]
        axes[1, j].bar(np.arange(len(labels)), var.anomaly_variance_ratio_to_observations, color="#009E73")
        axes[1, j].axhline(1, color="black", ls="--", lw=1)
        axes[1, j].set(ylabel="Anomaly variance / observed variance", xticks=np.arange(len(labels)), xticklabels=short)
        axes[1, j].tick_params(axis="x", labelrotation=35)
        for ax in axes[:, j]:
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output("baseline_and_variability_checks.png"), dpi=170)
    plt.close(fig)
    print("\n".join(lines[:4]), flush=True)


if __name__ == "__main__":
    print(f"Audit output directory: {OUT}", flush=True)
    paths = protected_inputs()
    print(f"Hashing {len(paths)} protected files ({sum(p.stat().st_size for p in paths)/1e6:.1f} MB)...", flush=True)
    initial = {str(p.relative_to(ROOT)): {"size": p.stat().st_size, "sha256": sha(p)} for p in paths}
    save_json("input_hashes_before.json", initial)
    save_json("environment.json", {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "xarray": xr.__version__})
    success = False
    try:
        main()
        success = True
    except Exception:
        output("audit_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        changed = [str(p.relative_to(ROOT)) for p in paths if sha(p) != initial[str(p.relative_to(ROOT))]["sha256"]]
        save_json("input_integrity_after.json", {"protected_files": len(paths), "changed_original_files": changed,
                                                "all_original_file_hashes_unchanged": not changed, "audit_completed": success})
        print(f"Original-file integrity: {len(changed)} changed files; audit completed={success}", flush=True)
        if changed:
            raise RuntimeError("Protected input file hash changed during audit")
