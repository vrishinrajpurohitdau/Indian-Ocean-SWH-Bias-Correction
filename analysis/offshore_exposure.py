"""Reproduce the two offshore screening cases from the archived wave fields.

Run with Python 3.12 and the same scientific Python environment as the
original analysis. Outputs are written to reports/.
"""

import json
from pathlib import Path
from runpy import run_path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


REPO = Path(__file__).resolve().parents[1]
PROJECT = Path.cwd()
FORCINGS = {
    "ACCESS-CM2": (PROJECT, "ACCESS-CM2"),
    "EC-Earth3": (PROJECT.with_name("ec_earth3"), "EC-EARTH3"),
}
PATHWAYS = {"ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}
ANCHORS = {
    "Gujarat": (20 + 46 / 60 + 36.97 / 3600, 71 + 40 / 60 + 9.89 / 3600),
    "Tamil Nadu": (7.902680, 77.664045),
}
MONTHS = (6, 7, 8, 9)
NEAR = range(2015, 2035)
MID = range(2041, 2061)
CELLS = ["lat", "lon"]
FEATURES = ["model_swh", "lat", "lon", "month"]
METHODS = ["raw", "mlp", "local"]


def nearest_cells(cells):
    centres = cells.to_frame(index=False)
    lat, lon = np.deg2rad(centres.to_numpy()).T
    sites = {}
    for name, coordinates in ANCHORS.items():
        site_lat, site_lon = np.deg2rad(coordinates)
        a = np.sin((lat - site_lat) / 2) ** 2
        a += np.cos(lat) * np.cos(site_lat) * np.sin((lon - site_lon) / 2) ** 2
        distance = 12742 * np.arcsin(np.sqrt(a))
        index = distance.argmin()
        sites[name] = dict(zip(CELLS, centres.iloc[index]), distance_km=float(distance[index]))
    return sites


def read_projection(folder, archive_name, pathway, grid, average_to):
    archive = folder / "data/cowclip_phase1" / pathway / archive_name
    months = pd.DatetimeIndex(
        [pd.Timestamp(year, month, 1) for year in (*NEAR, *MID) for month in MONTHS]
    )
    fields = []
    for time in months:
        with Dataset(archive / f"ww3.{time:%Y%m}_hs_mean.nc") as data:
            assert data.start_date.startswith(f"{time:%Y-%m}-01")
            lat = data["latitude"][:]
            lon = data["longitude"][:]
            # Match the ROI cropping that preceded the original aggregation.
            iy = np.flatnonzero((lat >= -31) & (lat <= 25))
            ix = np.flatnonzero((lon >= 51) & (lon <= 100))
            heights = data["hs"][0, iy, ix].astype("float64").filled(np.nan)
            heights[data["MAPSTA"][iy, ix] != 1] = np.nan
            fields.append(heights)
    native = xr.DataArray(
        np.stack(fields), dims=("time", "lat", "lon"),
        coords={"time": months, "lat": lat[iy], "lon": lon[ix]},
    )
    coarse = average_to(native, grid)
    return coarse.rename("model_swh").to_dataframe().reset_index()


def shortlist_overlap(north, train):
    ranked = north.set_index(CELLS)
    seasonal = train.loc[train.month.isin(MONTHS)]
    ranked["climatology"] = seasonal.groupby(CELLS).obs_swh.mean()
    count = (len(ranked) + 4) // 5
    chosen = {}
    for field in ("observed", *METHODS, "climatology"):
        values = ranked[field].sort_values(ascending=False)
        assert values.notna().all() and values.iloc[count - 1] > values.iloc[count]
        chosen[field] = set(values.index[:count])
    observed = chosen.pop("observed")
    return {"cells": len(ranked), "shortlisted": count,
            **{field: len(indices & observed) for field, indices in chosen.items()}}


def main():
    average_to = run_path(str(REPO / "workflow/03_pair_wave_heights.py"))["area_average_to"]
    present, projections, shortlists = [], [], []
    for forcing, (folder, archive_name) in FORCINGS.items():
        for pathway, scenario in PATHWAYS.items():
            final = folder / f"results/bias_correction/{pathway}/final"
            test = pd.read_csv(final / "test_corrections.csv", parse_dates=["time"])
            test["month"] = test.time.dt.month
            test = test.loc[test.month.isin(MONTHS)].copy()
            test["time"] = test.time.dt.to_period("M").dt.start_time
            pairs = pd.read_csv(
                folder / f"data/final_swh_processed/paired_swh_{pathway}_2015-2025.csv",
                parse_dates=["time"],
            )
            train = pairs.loc[pairs.time.dt.year.le(2020)].assign(month=lambda d: d.time.dt.month)
            groups = CELLS + ["month"]
            assert train.groupby(groups).size().eq(6).all()
            offset = (train.obs_swh - train.model_swh).groupby([train[k] for k in groups]).mean()
            offset.name = "offset"
            test = test.join(offset, on=groups)
            test = test.assign(observed=test.obs_swh, raw=test.model_swh, mlp=test.model_swh + test.MLP,
                               local=test.model_swh + test.offset)
            cells = test.groupby(CELLS).size()
            assert len(cells) == 626 and cells.eq(20).all()
            sites = nearest_cells(cells.index)
            means = test.groupby(CELLS)[["observed", *METHODS]].mean().reset_index()
            north = means.loc[means.lat.between(5, 25)].copy()
            shortlists.append(dict(forcing=forcing, scenario=scenario, **shortlist_overlap(north, train)))
            north["absolute_error_reduction"] = (north.raw - north.observed).abs() - (north.mlp - north.observed).abs()
            present.append(north.assign(forcing=forcing, scenario=scenario))

            grid = xr.Dataset(coords={k: np.sort(test[k].unique()) for k in CELLS})
            # Include completely masked observation-grid columns if a mask changes.
            grid = grid.reindex(lat=np.arange(-31, 26, 2), lon=np.arange(51, 100, 2))
            projection = read_projection(folder, archive_name, pathway, grid, average_to)
            projection = projection.merge(cells.rename("evaluated"), on=CELLS, validate="many_to_one")
            projection["month"] = projection.time.dt.month
            projection = projection.join(offset, on=groups)
            model_path = final / "models/mlp.joblib"
            if not model_path.is_file():
                # The training-test diagnostic retains the fitted main-run model.
                model_path = folder / "experiments/03_train_bias" / model_path.relative_to(folder)
            model = joblib.load(model_path)
            correction = model.predict(projection[FEATURES].to_numpy())
            projection = projection.assign(raw=projection.model_swh, mlp=projection.model_swh + correction,
                                           local=projection.model_swh + projection.offset)
            assert len(projection) == 160 * 626 and np.isfinite(projection[METHODS]).all().all()
            repeat = test.merge(projection, on=["time", *CELLS], suffixes=("_saved", "_new"), validate="one_to_one")
            assert len(repeat) == 20 * 626
            for method in METHODS:
                np.testing.assert_allclose(repeat[f"{method}_new"], repeat[f"{method}_saved"], atol=1e-7, rtol=0)
            # The same months contribute to each period, so fixed offsets cancel in the change.
            period = projection.time.dt.year.ge(MID.start).rename("mid_century")
            mean = projection.groupby([period, *CELLS])[METHODS].mean()
            change = mean.loc[True] - mean.loc[False]
            np.testing.assert_allclose(change.local, change.raw, atol=1e-12)
            records = []
            for name, site in sites.items():
                i = (site["lat"], site["lon"])
                records.append(dict(forcing=forcing, scenario=scenario, area=name, **site,
                                    **{f"present_{key}": float(means.set_index(CELLS).loc[i, key])
                                       for key in ("observed", *METHODS)},
                                    **{f"change_{key}": float(change.loc[i, key]) for key in METHODS}))
            projections.extend(records)
            print(f"{forcing} {scenario} reproduced 20 saved JJAS fields", flush=True)

    present = pd.concat(present, ignore_index=True)
    projections = pd.DataFrame(projections)
    # Run wave_maps.py after exporting the seasonal cell values.
    present.to_csv(REPO / "reports/present_wave_exposure.csv", index=False)
    projections.to_csv(REPO / "reports/offshore_case_values.csv", index=False)
    print(pd.DataFrame(shortlists).to_string(index=False))
    errors = present[METHODS].sub(present.observed, axis=0).abs()
    print(errors.groupby([present.forcing, present.scenario]).mean().to_string())
    print(projections.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
