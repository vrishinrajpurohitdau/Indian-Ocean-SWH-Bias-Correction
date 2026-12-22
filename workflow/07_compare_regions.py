"""Compare regional errors before and after correction."""

import os

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

ROOT = Path.cwd()
SCENARIO = os.environ.get("SCENARIO", "ssp126")

FINAL_DIR = ROOT / "results" / "bias_correction" / SCENARIO / "final"
(FINAL_DIR / "figures").mkdir(parents=True,exist_ok=True)
PRED_CSV = FINAL_DIR / "test_corrections.csv"

BEST_MODEL = "MLP"  # best in residual-target run on ALL metrics: RMSE 0.2248,
                    # bias +0.0085, and every tail quantile P90-P99.9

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

def region_mask(df, box):
    la_min, la_max, lo_min, lo_max = box
    return ((df.lat >= la_min) & (df.lat <= la_max) &
            (df.lon >= lo_min) & (df.lon <= lo_max))


def bias_rmse(df, pred_col):
    err = df[pred_col].values - df["obs_swh"].values
    return float(err.mean()), float(np.sqrt(np.mean(err ** 2)))


def tail_metrics(df, pred_col):
    err = np.abs(df[pred_col].values - df["obs_swh"].values)
    return (float(np.quantile(err, 0.90)), float(np.quantile(err, 0.95)),
            float(np.quantile(err, 0.99)))


def pivot_mean(df, col):
    return df.pivot_table(index="lat", columns="lon", values=col)


# ═════════════════════════════════════════════════════════════════════════════
# FIGURES
# ═════════════════════════════════════════════════════════════════════════════

def plot_bias_maps(df):
    """Side-by-side bias maps: raw vs corrected (test climatology)."""
    obs = pivot_mean(df, "obs_swh")
    raw = pivot_mean(df, "0. Raw")
    corr = pivot_mean(df, BEST_MODEL)
    bias_raw = raw - obs
    bias_corr = corr - obs

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    v = max(np.nanmax(np.abs(bias_raw.values)),
            np.nanmax(np.abs(bias_corr.values)))
    for ax, data, title in [
        (axes[0], bias_raw, "Bias BEFORE (raw - obs)"),
        (axes[1], bias_corr, f"Bias AFTER ({BEST_MODEL} - obs)"),
    ]:
        im = ax.pcolormesh(obs.columns, obs.index, data.values,
                           cmap="RdBu_r", vmin=-v, vmax=v)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        if ax is axes[0]:
            ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, label="m", shrink=0.85)
    fig.suptitle(f"Bias maps, test 2021-2025 ({SCENARIO})", fontweight="bold")
    fig.tight_layout()
    out = FINAL_DIR / "figures" / "07_bias_maps_before_after.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [maps] {out}")


def plot_region_bars(df, summary):
    """Grouped bars: raw vs corrected bias (and RMSE) per region."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = summary["region"].tolist()
    x = np.arange(len(names))
    w = 0.35

    for ax, metric, ylab in [
        (axes[0], "bias", "Bias (m)"),
        (axes[1], "rmse", "RMSE (m)"),
    ]:
        ax.bar(x - w / 2, summary[f"raw_{metric}"], w,
               color="#D64045", label="Before (raw)")
        ax.bar(x + w / 2, summary[f"{BEST_MODEL.lower()}_{metric}"], w,
               color="#1A6FA8", label=f"After ({BEST_MODEL})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel(ylab)
        ax.set_title(f"{metric.upper()} by region - before vs after")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.legend()
        ax.grid(alpha=0.4, axis="y")

    fig.suptitle(f"Region bias correction, test 2021-2025 ({SCENARIO})",
                 fontweight="bold")
    fig.tight_layout()
    out = FINAL_DIR / "figures" / "06_region_bias_before_after.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [regions] {out}")


def plot_predictions_maps(df):
    """Full predictions map: obs | raw | best corrected (test climatology)."""
    obs = pivot_mean(df, "obs_swh")
    raw = pivot_mean(df, "0. Raw")
    corr = pivot_mean(df, BEST_MODEL)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharex=True, sharey=True)
    vmax = max(np.nanmax(obs.values), np.nanmax(raw.values),
               np.nanmax(corr.values))
    for ax, data, title in [
        (axes[0], obs, "Obs SWH"),
        (axes[1], raw, "Raw model SWH"),
        (axes[2], corr, f"Corrected SWH ({BEST_MODEL})"),
    ]:
        im = ax.pcolormesh(obs.columns, obs.index, data.values,
                           cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Longitude")
        if ax is axes[0]:
            ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, label="m", shrink=0.85)
    fig.suptitle(f"Test-period mean SWH 2021-2025 ({SCENARIO})",
                 fontweight="bold")
    fig.tight_layout()
    out = FINAL_DIR / "figures" / "08_predictions_maps.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [pred maps] {out}")


def plot_seasonal_comparison(df):
    """Seasonal cycle (monthly climatology) on the TEST set only:
    mean over all Januaries of 2021-2025, etc., for obs / raw / corrected,
    plus bias and RMSE before vs after per month."""
    clim = df.groupby("month")[["obs_swh", "0. Raw", BEST_MODEL]].mean()
    bias_before = clim["0. Raw"] - clim["obs_swh"]
    bias_after = clim[BEST_MODEL] - clim["obs_swh"]

    def rmse(col):
        return df.groupby("month").apply(
            lambda g: np.sqrt(np.mean((g[col] - g["obs_swh"]) ** 2)),
            include_groups=False)
    rmse_before = rmse("0. Raw")
    rmse_after = rmse(BEST_MODEL)

    fig, axes = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    axes[0].plot(clim.index, clim["0. Raw"], "o-", color="#D64045",
                 label=f"Raw model ({SCENARIO})")
    axes[0].plot(clim.index, clim[BEST_MODEL], "o-", color="#1A6FA8",
                 label=f"Corrected ({BEST_MODEL})")
    axes[0].plot(clim.index, clim["obs_swh"], "s-", color="#2ECC71",
                 label="Obs")
    axes[0].set_ylabel("SWH (m)")
    axes[0].set_title("Monthly climatology, test 2021-2025")
    axes[0].legend()
    axes[0].grid(alpha=0.4)

    x = np.arange(1, 13)
    axes[1].bar(x - 0.2, bias_before, 0.4, color="#D64045",
                label="Before (raw - obs)")
    axes[1].bar(x + 0.2, bias_after, 0.4, color="#1A6FA8",
                label=f"After ({BEST_MODEL} - obs)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("Bias (m)")
    axes[1].set_title("Bias by month - before vs after")
    axes[1].set_xticks(x)
    axes[1].legend()
    axes[1].grid(alpha=0.4)

    axes[2].bar(x - 0.2, rmse_before, 0.4, color="#D64045",
                label="Before (raw)")
    axes[2].bar(x + 0.2, rmse_after, 0.4, color="#1A6FA8",
                label=f"After ({BEST_MODEL})")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("RMSE (m)")
    axes[2].set_title("RMSE by month - before vs after")
    axes[2].set_xticks(x)
    axes[2].legend()
    axes[2].grid(alpha=0.4)

    fig.suptitle(f"Seasonal cycle bias improvement, test 2021-2025 ({SCENARIO})",
                 fontweight="bold")
    fig.tight_layout()
    out = FINAL_DIR / "figures" / "09_seasonal_before_after.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  [seasonal] {out}")

    # numeric summary per month
    mon = pd.DataFrame({
        "month": clim.index,
        "obs_mean": clim["obs_swh"].round(4).values,
        "raw_mean": clim["0. Raw"].round(4).values,
        f"{BEST_MODEL.lower()}_mean": clim[BEST_MODEL].round(4).values,
        "bias_before": bias_before.round(4).values,
        "bias_after": bias_after.round(4).values,
        "rmse_before": rmse_before.round(4).values,
        "rmse_after": rmse_after.round(4).values,
    })
    mon["bias_reduction_m"] = (bias_after - bias_before).round(4).values
    mon["rmse_reduction_m"] = (rmse_after - rmse_before).round(4).values
    mon.to_csv(FINAL_DIR / "seasonal_before_after.csv", index=False)
    print(mon.round(4).to_string(index=False))


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print(f"  Region bias before/after correction | {SCENARIO} | test 2021-2025")
    print("=" * 70)

    df = pd.read_csv(PRED_CSV)
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month
    # stored columns are CORRECTIONS (values to add to model_swh);
    # reconstruct corrected SWH for the method columns
    for c in df.columns:
        if c not in {"time", "lat", "lon", "model_swh", "obs_swh", "month"}:
            df[c] = df["model_swh"] + df[c]
    print(f"  loaded test predictions: {len(df):,} rows | {BEST_MODEL} as best")

    # region summary table
    rows = []
    for name, box in REGIONS.items():
        sub = df[region_mask(df, box)]
        b_raw, r_raw = bias_rmse(sub, "0. Raw")
        b_corr, r_corr = bias_rmse(sub, BEST_MODEL)
        p90_raw, p95_raw, p99_raw = tail_metrics(sub, "0. Raw")
        p90_corr, p95_corr, p99_corr = tail_metrics(sub, BEST_MODEL)
        rows.append({
            "region": name,
            "raw_bias": round(b_raw, 4), f"raw_rmse": round(r_raw, 4),
            f"{BEST_MODEL.lower()}_bias": round(b_corr, 4),
            f"{BEST_MODEL.lower()}_rmse": round(r_corr, 4),
            "bias_reduction_m": round(b_corr - b_raw, 4),
            "rmse_reduction_m": round(r_corr - r_raw, 4),
            "raw_p90": round(p90_raw, 4), "raw_p95": round(p95_raw, 4),
            "raw_p99": round(p99_raw, 4),
            f"{BEST_MODEL.lower()}_p90": round(p90_corr, 4),
            f"{BEST_MODEL.lower()}_p95": round(p95_corr, 4),
            f"{BEST_MODEL.lower()}_p99": round(p99_corr, 4),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(FINAL_DIR / "region_before_after.csv", index=False)
    print(summary.round(4).to_string(index=False))

    plot_bias_maps(df)
    plot_region_bars(df, summary)
    plot_predictions_maps(df)
    plot_seasonal_comparison(df)

    print("\n" + "=" * 70)
    print("  DONE")


if __name__ == "__main__":
    main()
