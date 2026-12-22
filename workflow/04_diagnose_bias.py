"""Summarise raw model errors by region and calendar month."""

import os

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
from pathlib import Path

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

ROOT = Path.cwd()
SCENARIO = os.environ.get("SCENARIO", "ssp126")   # env knob, same convention as scripts 05-09

PAIRED_CSV = (ROOT / "data" / "final_swh_processed" /
              f"paired_swh_{SCENARIO}_2015-2025.csv")
FIG_DIR = ROOT / "results" / "initial_figures" / SCENARIO

REGIONS = {
    "Arabian Sea":     (5, 25, 51, 75),
    "Bay of Bengal":   (5, 25, 80, 100),
    "Equatorial IO":   (-5, 5, 51, 100),
    "South tropical IO": (-31, -5, 51, 100),
    "Whole ROI":       (-31, 25, 51, 100),
}

plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "white",
    "axes.facecolor": "#F4F6F9", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#CCCCCC",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
})


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def load_paired():
    df = pd.read_csv(PAIRED_CSV)
    df["time"] = pd.to_datetime(df["time"])
    df["year"] = df["time"].dt.year
    df["month"] = df["time"].dt.month
    return df


def stats(df):
    m, o = df["model_swh"].values, df["obs_swh"].values
    err = m - o
    aerr = np.abs(err)
    return {
        "n": int(len(df)),
        "mean_model": float(m.mean()),
        "mean_obs": float(o.mean()),
        "std_model": float(m.std()),
        "std_obs": float(o.std()),
        "bias": float(err.mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(aerr)),
        "corr": float(np.corrcoef(m, o)[0, 1]),
        "abs_err_p50": float(np.percentile(aerr, 50)),
        "abs_err_p90": float(np.percentile(aerr, 90)),
        "abs_err_p95": float(np.percentile(aerr, 95)),
        "abs_err_p99": float(np.percentile(aerr, 99)),
        "abs_err_p99_9": float(np.percentile(aerr, 99.9)),
    }


def region_rows(df, lat_min, lat_max, lon_min, lon_max):
    return df[(df.lat >= lat_min) & (df.lat <= lat_max) &
              (df.lon >= lon_min) & (df.lon <= lon_max)]


# ═════════════════════════════════════════════════════════════════════════════
# A. CLIMATOLOGY + BIAS MAPS
# ═════════════════════════════════════════════════════════════════════════════

def plot_maps(df):
    obs = df.pivot_table(index="lat", columns="lon", values="obs_swh")
    mod = df.pivot_table(index="lat", columns="lon", values="model_swh")
    bias = mod - obs

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharex=True, sharey=True)
    vmax = max(np.nanmax(obs.values), np.nanmax(mod.values))
    for ax, data, title, cmap, vmin in [
        (axes[0], obs,  f"Obs altimeter SWH", "viridis", 0),
        (axes[1], mod,  f"Model SWH ({SCENARIO})", "viridis", 0),
        (axes[2], bias, f"Bias (model - obs)", "RdBu_r", None),
    ]:
        if title.startswith("Bias"):
            v = np.nanmax(np.abs(bias.values))
            im = ax.pcolormesh(obs.columns, obs.index, data.values,
                               cmap=cmap, vmin=-v, vmax=v)
        else:
            im = ax.pcolormesh(obs.columns, obs.index, data.values,
                               cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        if ax is axes[0]:
            ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, label="m", shrink=0.85)

    fig.suptitle(f"SWH climatology 2015-2025 ({SCENARIO})", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "A_climatology_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [A] {out}")


# ═════════════════════════════════════════════════════════════════════════════
# B. BIAS BY REGION
# ═════════════════════════════════════════════════════════════════════════════

def plot_regions(df):
    rows = []
    for name, (la_min, la_max, lo_min, lo_max) in REGIONS.items():
        sub = region_rows(df, la_min, la_max, lo_min, lo_max)
        signed = sub["model_swh"].values - sub["obs_swh"].values
        aerr = np.abs(signed)
        rows.append((name, float(signed.mean()),
                     float(np.sqrt(np.mean(signed ** 2))), int(len(sub)),
                     float(np.percentile(aerr, 99))))
    reg = pd.DataFrame(rows, columns=["region", "bias", "rmse", "n", "p99_abs"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].barh(reg["region"], reg["bias"],
                 color=["#D64045" if b > 0 else "#1A6FA8" for b in reg["bias"]])
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_xlabel("Mean bias (m)")
    axes[0].set_title("Mean bias by region")
    for i, v in enumerate(reg["bias"]):
        axes[0].text(v, i, f" {v:+.3f}", va="center", fontsize=9)

    axes[1].barh(reg["region"], reg["rmse"], color="#E67E22")
    axes[1].set_xlabel("RMSE (m)")
    axes[1].set_title("RMSE by region")
    for i, v in enumerate(reg["rmse"]):
        axes[1].text(v, i, f" {v:.3f}", va="center", fontsize=9)

    axes[2].barh(reg["region"], reg["p99_abs"], color="#8E44AD")
    axes[2].set_xlabel("P99 |error| (m)")
    axes[2].set_title("P99 of |error| by region")
    for i, v in enumerate(reg["p99_abs"]):
        axes[2].text(v, i, f" {v:.3f}", va="center", fontsize=9)

    fig.suptitle(f"Bias by region 2015-2025 ({SCENARIO})", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "B_bias_by_region.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [B] {out}")
    return reg


# ═════════════════════════════════════════════════════════════════════════════
# C. SEASONAL CYCLE
# ═════════════════════════════════════════════════════════════════════════════

def plot_seasonal(df):
    m_clim = df.groupby("month")["model_swh"].mean()
    o_clim = df.groupby("month")["obs_swh"].mean()
    bias_clim = (df.groupby("month")["model_swh"].mean() -
                 df.groupby("month")["obs_swh"].mean())

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(m_clim.index, m_clim, "o-", color="#D64045", label=f"Model ({SCENARIO})")
    axes[0].plot(o_clim.index, o_clim, "s-", color="#2ECC71", label="Obs")
    axes[0].set_ylabel("SWH (m)")
    axes[0].set_title("Monthly climatology")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    colors = ["#D64045" if b > 0 else "#1A6FA8" for b in bias_clim]
    axes[1].bar(bias_clim.index, bias_clim, color=colors)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Bias (m)")
    axes[1].set_title("Bias by month (model - obs)")
    axes[1].set_xticks(range(1, 13))
    axes[1].grid(alpha=0.4)

    fig.suptitle(f"Seasonal cycle 2015-2025 ({SCENARIO})", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "C_seasonal_cycle.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [C] {out}")


# ═════════════════════════════════════════════════════════════════════════════
# D2. BIAS BY WAVE-HEIGHT BIN + D3. MONTHLY BIAS TABLE (paper Table 2 sources)
# ═════════════════════════════════════════════════════════════════════════════

def height_bins(df):
    edges = [0, 1, 2, 3, 4, 5, np.inf]
    labels = ["0-1", "1-2", "2-3", "3-4", "4-5", ">5"]
    err = df["model_swh"].values - df["obs_swh"].values
    obs = df["obs_swh"].values
    rows = []
    for i, lab in enumerate(labels):
        m = (obs > edges[i]) & (obs <= edges[i + 1])
        e = err[m]
        rows.append({
            "bin_m": lab,
            "n": int(m.sum()),
            "bias": float(e.mean()) if m.sum() else np.nan,
            "rmse": float(np.sqrt(np.mean(e ** 2))) if m.sum() else np.nan,
        })
    return pd.DataFrame(rows)


def monthly_bias(df):
    rows = []
    for month in range(1, 13):
        sub = df[df["month"] == month]
        rows.append({
            "month": month,
            "obs_mean": float(sub["obs_swh"].mean()),
            "model_mean": float(sub["model_swh"].mean()),
            "bias": float(sub["model_swh"].mean() - sub["obs_swh"].mean()),
        })
    return pd.DataFrame(rows)


def plot_tail(df):
    """F. Absolute-error quantile bars + tail-mass shares (full period)."""
    aerr = np.abs(df["model_swh"].values - df["obs_swh"].values)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = ["P50", "P90", "P95", "P99", "P99.9"]
    vals = [np.percentile(aerr, q) for q in [50, 90, 95, 99, 99.9]]
    axes[0].bar(labels, vals, color="#E67E22")
    for i, v in enumerate(vals):
        axes[0].text(i, v, f" {v:.3f}", va="bottom", fontsize=9)
    axes[0].set_ylabel("|error| (m)")
    axes[0].set_title("Absolute-error quantiles")
    axes[0].grid(alpha=0.4, axis="y")
    shares = []
    total = aerr.sum()
    texts = []
    for pct in [10, 5, 1]:
        k = max(1, int(np.ceil(len(aerr) * pct / 100.0)))
        top = np.sort(aerr)[-k:]
        shares.append(top.sum() / total)
        texts.append(f"worst {pct}%")
    axes[1].bar(texts, [s * 100 for s in shares], color="#8E44AD")
    for i, s in enumerate(shares):
        axes[1].text(i, s * 100, f" {s*100:.1f}%", va="bottom", fontsize=9)
    axes[1].set_ylabel("share of total |error| (%)")
    axes[1].set_title("Tail mass")
    axes[1].grid(alpha=0.4, axis="y")
    fig.suptitle(f"Tail errors 2015-2025 ({SCENARIO})", fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "F_tail_errors.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [F] {out}")


def plot_spatial_p99(df):
    """G. Per-cell P99 of |error| map (full period)."""
    tmp = df.assign(aerr=np.abs(df["model_swh"].values - df["obs_swh"].values))
    z = tmp.pivot_table(index="lat", columns="lon", values="aerr",
                        aggfunc=lambda x: np.quantile(x, 0.99))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.pcolormesh(z.columns, z.index, z.values, cmap="YlOrRd")
    ax.set_title(f"Per-cell P99 of |error|, 2015-2025 ({SCENARIO})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    fig.colorbar(im, ax=ax, label="m")
    fig.tight_layout()
    out = FIG_DIR / "G_spatial_p99.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [G] {out}")


def tail_csvs(df):
    """tail_quantiles.csv + tail_mass.csv: overall + per region, full period."""
    q_rows, m_rows = [], []
    scopes = [("Whole ROI", df)] + [
        (name, region_rows(df, *box)) for name, box in REGIONS.items()
    ]
    for scope, sub in scopes:
        aerr = np.abs(sub["model_swh"].values - sub["obs_swh"].values)
        q_rows.append({"scope": scope,
                       **{f"P{str(q).replace('.', '_')}": float(np.percentile(aerr, q))
                          for q in [50, 90, 95, 99, 99.9]}})
        total = aerr.sum()
        row = {"scope": scope}
        for pct in [10, 5, 1]:
            k = max(1, int(np.ceil(len(aerr) * pct / 100)))
            top = np.sort(aerr)[-k:]
            row[f"worst_{pct}pct"] = float(top.sum() / total) if total else np.nan
        m_rows.append(row)
    q1 = pd.DataFrame(q_rows)
    q1.to_csv(FIG_DIR / "tail_quantiles.csv", index=False)
    m1 = pd.DataFrame(m_rows)
    m1.to_csv(FIG_DIR / "tail_mass.csv", index=False)
    print(f"  [D4] {FIG_DIR / 'tail_quantiles.csv'} | {FIG_DIR / 'tail_mass.csv'}")
    return q1, m1


# ═════════════════════════════════════════════════════════════════════════════
# E. ROI-MEAN TIME SERIES
# ═════════════════════════════════════════════════════════════════════════════

def plot_timeseries(df):
    t = df.groupby("time")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t["obs_swh"].mean().index, t["obs_swh"].mean(), color="black",
            lw=1.8, label="Obs")
    ax.plot(t["model_swh"].mean().index, t["model_swh"].mean(),
            color="#D64045", lw=1.3, alpha=0.8, label=f"Model ({SCENARIO})")
    ax.set_ylabel("ROI-mean SWH (m)")
    ax.set_title(f"ROI-mean SWH time series 2015-2025 ({SCENARIO})")
    ax.legend()
    ax.grid(alpha=0.4)
    fig.tight_layout()
    out = FIG_DIR / "E_timeseries.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [E] {out}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"  SWH bias exploration | scenario = {SCENARIO}")
    print("=" * 70)

    df = load_paired()
    print(f"  paired rows: {len(df):,}  |  {df.time.nunique()} months")

    plot_maps(df)
    reg = plot_regions(df)
    plot_seasonal(df)

    bins_df = height_bins(df)
    bins_df.to_csv(FIG_DIR / "height_bins.csv", index=False)
    print(f"  [D2] {FIG_DIR / 'height_bins.csv'}")

    monthly_df = monthly_bias(df)
    monthly_df.to_csv(FIG_DIR / "monthly_bias.csv", index=False)
    print(f"  [D3] {FIG_DIR / 'monthly_bias.csv'}")

    qtab, mtab = tail_csvs(df)
    plot_tail(df)
    plot_spatial_p99(df)

    # D. stats
    overall = stats(df)
    per_region = {name: stats(region_rows(df, *box))
                  for name, box in REGIONS.items()}
    results = {"scenario": SCENARIO, "overall": overall, "by_region": per_region,
               "by_height": bins_df.to_dict(orient="records"),
               "by_month": monthly_df.to_dict(orient="records"),
               "tail_mass": mtab.to_dict(orient="records")}
    with open(FIG_DIR / "stats.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n  [D] Overall statistics:")
    print(f"      mean model {overall['mean_model']:.3f} m | obs "
          f"{overall['mean_obs']:.3f} m | bias {overall['bias']:+.3f} m")
    print(f"      RMSE {overall['rmse']:.3f} m | MAE {overall['mae']:.3f} m | "
          f"corr {overall['corr']:.3f}")
    print(f"      |err| p90 {overall['abs_err_p90']:.3f} m | p99 "
          f"{overall['abs_err_p99']:.3f} m | p99.9 {overall['abs_err_p99_9']:.3f} m")

    plot_timeseries(df)

    print("\n" + "=" * 70)
    print(f"  DONE -> {FIG_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
