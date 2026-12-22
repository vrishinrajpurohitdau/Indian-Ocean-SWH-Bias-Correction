"""Prepare monthly wave fields for the Indian Ocean domain."""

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

RAW_DIR   = ROOT / "data" / "cowclip_phase1"
OUT_DIR   = ROOT / "data" / "cowclip_phase1" / "processed" / "cowclip"
MODEL = os.environ["WAVE_MODEL"]
CALIB     = "CDFAC108"
SCENARIOS = ["ssp126", "ssp585"]

# Period to process (inclusive). Change for later runs (e.g. 2026-2100).
START_YEAR, END_YEAR = 2015, 2025

# ROI (same as Exp 1 / Exp 2)
LAT_MIN, LAT_MAX = -31, 25
LON_MIN, LON_MAX = 51, 100


# ═════════════════════════════════════════════════════════════════════════════
# PROCESSING
# ═════════════════════════════════════════════════════════════════════════════

def month_codes(y0, y1):
    return [f"{y:04d}{m:02d}" for y in range(y0, y1 + 1) for m in range(1, 13)]


def load_period(scenario):
    """Load hs over the period for one scenario, cropped + land-masked."""
    data, times = [], []
    for code in month_codes(START_YEAR, END_YEAR):
        f = RAW_DIR / scenario / MODEL / f"ww3.{code}_hs_mean.nc"
        if not f.exists():
            print(f"  ! missing: {f.name}")
            continue
        ds = xr.open_dataset(f)
        hs = ds["hs"].values.squeeze().astype(float)          # (lat, lon)
        m  = ds["MAPSTA"].values.squeeze()                    # status map
        lat = ds["latitude"].values
        lon = ds["longitude"].values
        ds.close()

        # crop ROI
        lat_ok = (lat >= LAT_MIN) & (lat <= LAT_MAX)
        lon_ok = (lon >= LON_MIN) & (lon <= LON_MAX)
        hs_crop = hs[np.ix_(lat_ok, lon_ok)]
        m_crop  = m[np.ix_(lat_ok, lon_ok)]

        # ocean mask (WW3: 1 = active ocean; land = NaN)
        hs_crop[~(m_crop == 1)] = np.nan

        data.append(hs_crop)
        times.append(pd.to_datetime(ds["time"].values[0]))

    arr = np.stack(data)                                        # (time, lat, lon)
    lat_roi = lat[lat_ok]
    lon_roi = lon[lon_ok]
    da = xr.DataArray(arr, coords={"time": times, "lat": lat_roi, "lon": lon_roi},
                      dims=["time", "lat", "lon"])
    return da


def to_long_csv(da, scenario, out_path):
    """Flatten one scenario to long format and write its CSV."""
    T, Lat, Lon = np.meshgrid(da.time.values, da.lat.values, da.lon.values,
                              indexing="ij")
    df = pd.DataFrame({
        "time": pd.to_datetime(T.ravel()),
        "lat":  Lat.ravel(),
        "lon":  Lon.ravel(),
        "swh":  da.values.ravel(),
    }).dropna(subset=["swh"])

    df.to_csv(out_path, index=False)
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"  COWCLIP SWH preprocessing  |  {MODEL} {CALIB} monmean")
    print(f"  Period    : {START_YEAR}-01 .. {END_YEAR}-12  ({SCENARIOS})")
    print(f"  ROI       : lat {LAT_MIN}..{LAT_MAX}, lon {LON_MIN}..{LON_MAX}")
    print("=" * 70)

    total = 0
    for scen in SCENARIOS:
        out_path = OUT_DIR / (f"cowclip_swh_{MODEL}_{CALIB}_{scen}_"
                              f"{START_YEAR}-{END_YEAR}.csv")
        if out_path.exists():
            out_path.unlink()

        print(f"\n  [{scen}] loading {12 * (END_YEAR - START_YEAR + 1)} months ...")
        da = load_period(scen)
        df = to_long_csv(da, scen, out_path)
        total += len(df)
        print(f"    months={da.time.size}  grid={da.lat.size}x{da.lon.size}  "
              f"samples={len(df):,}  hs: {float(np.nanmin(df['swh'])):.3f}.."
              f"{float(np.nanmax(df['swh'])):.3f} m")
        print(f"    saved : {out_path}  ({out_path.stat().st_size/1e6:.1f} MB)")

    print("\n" + "=" * 70)
    print(f"  DONE - {total:,} rows total across {len(SCENARIOS)} files")
    print("=" * 70)


if __name__ == "__main__":
    main()
