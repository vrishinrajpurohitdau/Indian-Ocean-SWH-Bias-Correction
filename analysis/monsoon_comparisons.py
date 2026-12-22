"""Reproduce the monsoon screening and regional anomaly comparisons from saved predictions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def top_cells(values):
    ordered = values.sort_values(ascending=False)
    assert len(ordered) == 178 and ordered.iloc[35] > ordered.iloc[36]
    return set(ordered.index[:36])


def evaluate(project, pathway, forcing, screening, regional):
    cells = ["lat", "lon"]
    keys = [*cells, "month"]
    pairs = pd.read_csv(project / f"data/final_swh_processed/paired_swh_{pathway}_2015-2025.csv", parse_dates=["time"])
    train = pairs.loc[pairs.time.dt.year.between(2015, 2020)].copy()
    train["month"] = train.time.dt.month
    assert train.groupby(keys).size().eq(6).all()
    baseline = train.groupby(keys)[["model_swh", "obs_swh"]].mean()
    baseline["offset"] = baseline.obs_swh - baseline.model_swh
    baseline["climatology"] = baseline.obs_swh
    saved = pd.read_csv(project / f"results/bias_correction/{pathway}/final/test_corrections.csv", parse_dates=["time"])
    keep = saved.lat.between(5, 25) & saved.time.dt.month.between(6, 9) & saved.time.dt.year.between(2021, 2025)
    data = saved.loc[keep].assign(month=lambda x: x.time.dt.month, year=lambda x: x.time.dt.year)
    data = data.join(baseline[["offset", "climatology"]], on=keys, validate="many_to_one")
    data = data.assign(observed=data.obs_swh, raw=data.model_swh, mlp=data.model_swh + data.MLP,
                       local=data.model_swh + data.offset, eqm=data.model_swh + data["5. EQM (per-cell)"])
    methods = ["raw", "eqm", "mlp", "local", "climatology"]
    fields = ["observed", *methods]
    assert np.isfinite(data[fields]).all().all() and data.groupby(keys+["year"]).size().eq(1).all()
    assert len(data) == 178 * 4 * 5 and data.groupby(cells).size().eq(20).all()
    for period, subset in [("2021-2025", data), *data.groupby("year")]:
        means = subset.groupby(cells)[fields].mean()
        observed = top_cells(means.observed)
        for method in methods:
            screening.append(dict(forcing=forcing, pathway=pathway, period=str(period), method=method,
                                  error_m=(means[method]-means.observed).abs().mean(),
                                  overlap=len(observed & top_cells(means[method]))))
    for name, bounds in [("Arabian Sea", (51, 75)), ("Bay of Bengal", (80, 100))]:
        basin = data.loc[data.lon.between(*bounds)]
        anomalies = basin[fields] - basin.groupby(keys)[fields].transform("mean")
        for method in methods[:-1]:
            regional.append(dict(forcing=forcing, pathway=pathway, region=name, method=method,
                                 bias_m=(basin[method]-basin.observed).mean(),
                                 spread_m=np.sqrt(anomalies[method].pow(2).mean()),
                                 correlation=anomalies[method].corr(anomalies.observed)))


if __name__ == "__main__":
    root = Path.cwd().parent
    screening, regional = [], []
    for forcing, folder in [("ACCESS-CM2", "access_cm2"), ("EC-Earth3", "ec_earth3")]:
        for pathway in ("ssp126", "ssp585"):
            evaluate(root / folder, pathway, forcing, screening, regional)
    scores, timing = pd.DataFrame(screening), pd.DataFrame(regional)
    print(scores.query("period == '2021-2025'").groupby("method")[["error_m", "overlap"]].agg(["min","max"]))
    print(scores.query("period != '2021-2025'").groupby("method").overlap.agg(["min","max"]))
    print(timing.groupby("method")[["bias_m","spread_m","correlation"]].agg(["min","max"]))
    out = Path(__file__).resolve().parents[1] / "reports"
    scores.to_csv(out / "monsoon_shortlists.csv", index=False)
    timing.to_csv(out / "monsoon_anomalies.csv", index=False)
