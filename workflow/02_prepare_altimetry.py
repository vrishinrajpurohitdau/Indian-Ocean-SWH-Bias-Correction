"""Aggregate daily altimetry to monthly means for 2015-2025."""


import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import griddata
from pathlib import Path

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

ROOT = Path.cwd()

RAW_DIR  = ROOT / "data" / "altimeter_swh" / "raw"
OUT_DIR  = ROOT / "data" / "altimeter_swh" / "processed"

MY_FILE  = RAW_DIR / "swh_obs_global_2004_2020.nc"   # 2004-2020
NRT_FILE = RAW_DIR / "swh_obs_global_2021_2025.nc"   # 2021-2025

START, END = "2015-01-01", "2025-12-31"

# ROI (same as cowclip preprocessing)
LAT_MIN, LAT_MAX = -31, 25
LON_MIN, LON_MAX = 51, 100


# ═════════════════════════════════════════════════════════════════════════════
# PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def load_slice(path):
    """Open one raw file, standardise names, slice period + ROI."""
    ds = xr.open_dataset(path)
    da = ds["VAVH_DAILY_MEAN"].rename({"latitude": "lat", "longitude": "lon"})
    da = da.sel(time=slice(START, END),
                lat=slice(LAT_MIN, LAT_MAX), lon=slice(LON_MIN, LON_MAX))
    return da.load()


def fill_monthly_nan(monthly):
    """
    Replace residual NaNs in each monthly field by nearest-neighbour
    interpolation using that month's valid cells only. Returns the
    original (ocean-masked) field back; land stays NaN via re-mask.
    """
    filled = monthly.copy()
    lat, lon = monthly.lat.values, monthly.lon.values
    glat, glon = np.meshgrid(lat, lon, indexing="ij")
    for t in range(monthly.shape[0]):
        field = filled.values[t]
        valid = np.isfinite(field)
        if valid.all() or not valid.any():
            continue
        filled.values[t] = griddata(
            (glat[valid], glon[valid]), field[valid],
            (glat, glon), method="nearest")
    return filled


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  Altimeter SWH -> one continuous 2015-2025 ROI monthly file")
    print(f"  ROI: lat {LAT_MIN}..{LAT_MAX}, lon {LON_MIN}..{LON_MAX}")
    print("=" * 70)

    # 1. Slice + concatenate MY & NRT
    my  = load_slice(MY_FILE)
    nrt = load_slice(NRT_FILE)
    print(f"  MY  slice : {pd.to_datetime(my.time.values[0]):%Y-%m-%d} .. "
          f"{pd.to_datetime(my.time.values[-1]):%Y-%m-%d}  n={my.time.size}")
    print(f"  NRT slice : {pd.to_datetime(nrt.time.values[0]):%Y-%m-%d} .. "
          f"{pd.to_datetime(nrt.time.values[-1]):%Y-%m-%d}  n={nrt.time.size}")

    daily = xr.concat([my, nrt], dim="time")
    print(f"  Concatenated daily: {daily.time.size} days, "
          f"grid {daily.lat.size}x{daily.lon.size}")

    # 2. Ocean cells = ever valid across the period (land excluded)
    ever_valid = daily.notnull().any("time")
    print(f"  Cells ever valid (ocean): {(ever_valid.values).sum():,} / "
          f"{daily.lat.size * daily.lon.size:,}")

    # 3. Monthly mean of available days (no coverage threshold)
    monthly = daily.resample(time="1MS").mean()
    nan_frac = float(monthly.isnull().mean().values)
    print(f"  Monthly mean done. NaN fraction before fill: {nan_frac:.3%}")

    # 4. Mask to ocean cells (land stays NaN; never filled)
    monthly = monthly.where(ever_valid)

    # 5. Fill residual NaN in ocean cells:
    #    a) spatial nearest-neighbour within each month (partial-gap cells)
    monthly = fill_monthly_nan(monthly)
    #    b) temporal interpolation for months with ZERO coverage anywhere
    #       (e.g. 2023-03 is a global gap in the NRT product)
    months_all_nan = int(monthly.isnull().all(dim=("lat", "lon")).sum().values)
    if months_all_nan > 0:
        arr = monthly.values
        t = np.arange(arr.shape[0])
        for i in range(arr.shape[1]):
            for j in range(arr.shape[2]):
                col = arr[:, i, j]
                nans = np.isnan(col)
                if nans.any():
                    good_t = t[~nans]
                    if len(good_t) >= 2:
                        arr[nans, i, j] = np.interp(t[nans], good_t, col[~nans])
        monthly = monthly.where(ever_valid)  # re-mask land
        print(f"  Temporal fill applied for {months_all_nan} month(s) "
              f"with no coverage (e.g. 2023-03 global gap)")

    print(f"  After fill, NaN cells: {int(monthly.isnull().sum().values):,}")

    # 6. Save NetCDF master + long CSV
    ds_out = monthly.to_dataset(name="swh")
    ds_out.attrs["source"] = ("CMEMS L4 multi-mission altimeter SWH, "
                              "MY + NRT concatenated")
    ds_out.attrs["variable"] = "VAVH_DAILY_MEAN monthly mean (m)"
    ds_out.attrs["period"] = f"{START} .. {END}"
    ds_out.attrs["ROI"] = f"lat {LAT_MIN}..{LAT_MAX}, lon {LON_MIN}..{LON_MAX}"

    nc_path = OUT_DIR / "altimeter_swh_roi_2015-2025.nc"
    ds_out.to_netcdf(nc_path)
    print(f"  Saved netCDF: {nc_path}")

    T, Lat, Lon = np.meshgrid(monthly.time.values, monthly.lat.values,
                              monthly.lon.values, indexing="ij")
    df = pd.DataFrame({
        "time": pd.to_datetime(T.ravel()),
        "lat":  Lat.ravel(),
        "lon":  Lon.ravel(),
        "swh":  monthly.values.ravel(),
    }).dropna(subset=["swh"])

    csv_path = OUT_DIR / "altimeter_swh_roi_2015-2025.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved CSV  : {csv_path}")
    print(f"  CSV rows   : {len(df):,}  ({df.time.nunique()} months x "
          f"{df.groupby('time').size().iloc[0]} cells)")
    print(f"  swh range  : {df.swh.min():.3f} .. {df.swh.max():.3f} m, "
          f"mean {df.swh.mean():.3f} m")
    print("=" * 70)
    print("  DONE")


if __name__ == "__main__":
    main()
