"""Pair model and observation fields on the satellite grid."""

import os

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

ROOT = Path.cwd()

MODEL_CSV_DIR = ROOT / "data" / "cowclip_phase1" / "processed" / "cowclip"
OBS_CSV       = ROOT / "data" / "altimeter_swh" / "processed" / "altimeter_swh_roi_2015-2025.csv"
OUT_DIR       = ROOT / "data" / "final_swh_processed"

MODEL = os.environ["WAVE_MODEL"]
CALIB = "CDFAC108"
SCENARIOS = ["ssp126", "ssp585"]
START, END = 2015, 2025

MIN_CELLS = 4  # min model cells inside an obs cell to keep it


# ═════════════════════════════════════════════════════════════════════════════
# REGRID (area-average 0.5 deg -> 2 deg, same logic as Exp 1)
# ═════════════════════════════════════════════════════════════════════════════

def _cell_edges(centres):
    c = np.asarray(centres, dtype=float)
    step = np.diff(c).mean()
    return np.append(c - step / 2, c[-1] + step / 2)


def _bin_reduce(da, target, how="mean"):
    out = getattr(da.groupby_bins("lat", _cell_edges(target.lat.values),
                                  labels=target.lat.values), how)("lat") \
            .rename({"lat_bins": "lat"})
    out = getattr(out.groupby_bins("lon", _cell_edges(target.lon.values),
                                   labels=target.lon.values), how)("lon") \
            .rename({"lon_bins": "lon"})
    return out.transpose("time", "lat", "lon") \
              .reindex(lat=target.lat.values, lon=target.lon.values)


def area_average_to(src, target, min_cells=MIN_CELLS):
    """Average fine model grid onto coarser obs grid (wet cells only)."""
    values = _bin_reduce(src, target, "mean")
    counts = _bin_reduce((~np.isnan(src)).astype(float), target, "sum")
    return values.where(counts >= min_cells)


# ═════════════════════════════════════════════════════════════════════════════
# LOADERS
# ═════════════════════════════════════════════════════════════════════════════

def load_csv_long(path):
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"])
    return df


def csv_to_da(df, value_col):
    """Rebuild a (time, lat, lon) DataArray from a long CSV via MultiIndex."""
    df = df.set_index(["time", "lat", "lon"])
    da = df[value_col].to_xarray().transpose("time", "lat", "lon")
    return da


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("  Pairing COWCLIP model SWH vs altimeter obs SWH (2015-2025)")
    print("=" * 70)

    # obs first: it defines the target grid + month set
    obs_df = load_csv_long(OBS_CSV)
    obs_da = csv_to_da(obs_df, "swh")
    obs_da = obs_da.sortby("lat").sortby("lon")
    obs_months = pd.to_datetime(obs_da.time.values).strftime("%Y-%m")
    print(f"  Obs  : {obs_da.time.size} months x {obs_da.lat.size}x{obs_da.lon.size} "
          f"(2 deg)")

    for scen in SCENARIOS:
        mdf = load_csv_long(MODEL_CSV_DIR /
                            f"cowclip_swh_{MODEL}_{CALIB}_{scen}_{START}-{END}.csv")
        mod_da = csv_to_da(mdf, "swh").sortby("lat").sortby("lon")

        # align months by YYYY-MM key
        mod_months = pd.to_datetime(mod_da.time.values).strftime("%Y-%m")
        common = np.intersect1d(mod_months, obs_months)
        mod_da = mod_da.sel(time=mod_da.time[np.isin(mod_months, common)])
        obs_al = obs_da.sel(time=obs_da.time[np.isin(obs_months, common)])
        print(f"\n  [{scen}] months aligned: {len(common)}/132")

        # regrid model onto obs grid (area-average)
        mod_reg = area_average_to(mod_da, obs_al)
        print(f"  [{scen}] model regridded: {mod_reg.shape}")

        # flatten + join
        T, Lat, Lon = np.meshgrid(mod_reg.time.values, mod_reg.lat.values,
                                  mod_reg.lon.values, indexing="ij")
        paired = pd.DataFrame({
            "time":      pd.to_datetime(T.ravel()),
            "lat":       Lat.ravel(),
            "lon":       Lon.ravel(),
            "model_swh": mod_reg.values.ravel(),
            "obs_swh":   obs_al.values.ravel(),
        }).dropna(subset=["model_swh", "obs_swh"])

        out = OUT_DIR / f"paired_swh_{scen}_{START}-{END}.csv"
        paired.to_csv(out, index=False)
        print(f"  [{scen}] paired rows: {len(paired):,} -> {out}")
        print(f"          model mean {paired.model_swh.mean():.3f} m | "
              f"obs mean {paired.obs_swh.mean():.3f} m | "
              f"bias {paired.model_swh.mean() - paired.obs_swh.mean():+.3f} m")

    print("\n" + "=" * 70)
    print("  DONE")


if __name__ == "__main__":
    main()
