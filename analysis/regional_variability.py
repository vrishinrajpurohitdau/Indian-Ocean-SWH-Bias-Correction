from pathlib import Path
import numpy as np
import pandas as pd

# Reproduce the regional spread and six-month climatology contrasts in the journal paper.
project = Path.cwd()
regions = {"Arabian Sea": (5, 25, 51, 75), "Bay of Bengal": (5, 25, 80, 100),
           "Equatorial IO": (-5, 5, 51, 100), "South tropical IO": (-31, -5, 51, 100)}
seasons = {"JF": (1, 2), "MAM": (3, 4, 5), "JJAS": (6, 7, 8, 9), "OND": (10, 11, 12)}
keys = ["time", "lat", "lon"]
groups = ["lat", "lon", "month"]
fields = ["obs", "raw", "local", "climatology", "mlp", "ridge"]
rows = []
months = pd.period_range("2021-01", "2025-12", freq="M")
training = (2015, 2020)
reference = None

for forcing, folder in [("ACCESS-CM2", project), ("EC-Earth3", project.parent / "ec_earth3")]:
    for pathway in ("ssp126", "ssp585"):
        final = Path("results/bias_correction") / pathway / "final/test_corrections.csv"
        main = pd.read_csv(folder / final, parse_dates=["time"])
        anomaly = pd.read_csv(folder / "experiments/seasonal_anomaly" / final, parse_dates=["time"])
        d = main.merge(anomaly[keys + ["obs_swh", "model_swh", "Ridge"]], on=keys,
                       suffixes=("", "_anomaly"), validate="one_to_one")
        assert len(d) == len(main) == len(anomaly) == 37560
        for name in ["obs_swh", "model_swh"]:
            np.testing.assert_allclose(d[name], d[name + "_anomaly"], atol=1e-12, rtol=0)
        d["period"] = d.time.dt.to_period("M")
        d = d.loc[d.period.ne("2023-03")].copy()
        d["month"] = d.time.dt.month
        assert len(d) == 36934 and d.period.nunique() == 59 and d.groupby("period").size().eq(626).all()
        observed = d.set_index(keys).obs_swh.sort_index()
        if reference is None:
            reference = observed
        else:
            pd.testing.assert_series_equal(observed, reference)
        pairs = pd.read_csv(folder / "data/final_swh_processed" / f"paired_swh_{pathway}_2015-2025.csv", parse_dates=["time"])
        train = pairs[pairs.time.dt.year.between(*training)].copy()
        train["month"] = train.time.dt.month
        assert train.groupby(groups).size().eq(6).all()
        means = train.groupby(groups)[["obs_swh", "model_swh"]].mean()
        d = d.join(means, on=groups, rsuffix="_mean", validate="many_to_one")
        d = d.assign(obs=d.obs_swh, raw=d.model_swh, local=d.model_swh+d.obs_swh_mean-d.model_swh_mean,
                     climatology=d.obs_swh_mean, mlp=d.model_swh+d.MLP, ridge=d.model_swh+d.Ridge_anomaly)
        assert np.isfinite(d[fields]).all().all()
        # Same full-field circular bootstrap, keeping the excluded month's calendar slot.
        n = d.groupby("period").size().reindex(months, fill_value=0).to_numpy()
        start = np.random.default_rng(20261121).integers(0, 60, (4000, 10))
        blocks = ((start[:, :, None] + np.arange(6)) % 60).reshape(4000, 60)
        def block_rmse(name):
            sums = (d[name]-d.obs).pow(2).groupby(d.period).sum().reindex(months, fill_value=0).to_numpy()
            return np.sqrt(sums[blocks].sum(axis=1)/n[blocks].sum(axis=1))
        interval = np.quantile(block_rmse("mlp")-block_rmse("climatology"), [.025, .975])
        print(forcing, pathway, "MLP minus climatology, CI", interval)
        for omit in [0, *range(2021, 2026)]:
            sample = d.loc[d.time.dt.year.ne(omit)].copy()
            a = sample[fields] - sample.groupby(groups)[fields].transform("mean")
            np.testing.assert_allclose(a.raw, a.local, atol=1e-12)
            np.testing.assert_allclose(a.climatology, 0., atol=1e-12)
            for region, (south, north, west, east) in regions.items():
                inside = sample.lat.between(south,north) & sample.lon.between(west,east)
                for season, period in seasons.items():
                    values = a.loc[inside & sample.month.isin(period)]
                    spread = np.sqrt(values.pow(2).mean())
                    rows.append(dict(forcing=forcing, pathway=pathway, omitted_year=omit, region=region,
                                     season=season, n=len(values), **spread.to_dict()))

results = pd.DataFrame(rows)
results.to_csv(Path(__file__).resolve().parents[1] / "reports/regional_spread.csv", index=False)
full = results[results.omitted_year.eq(0)]
for region in regions:
    for season in seasons:
        data = full[full.region.eq(region) & full.season.eq(season)]
        print(region, season, f"{data.obs.iloc[0]:.3f}", *(f"{data[f].min():.3f}-{data[f].max():.3f}" for f in ["raw", "mlp", "ridge"]))
for name, sample in [("all years", full), ("omit one year", results[results.omitted_year.gt(0)])]:
    print(name, "counts", len(sample), "MLP below obs", (sample.mlp < sample.obs).sum(),
          "Ridge below MLP", (sample.ridge < sample.mlp).sum(), "raw below obs", (sample.raw < sample.obs).sum())
