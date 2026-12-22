"""Estimate upper percentiles of absolute monthly errors."""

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

ROOT = Path.cwd()
SCENARIO = os.environ.get("SCENARIO", "ssp126")
FINAL_DIR = ROOT / "results" / "bias_correction" / SCENARIO / "final"
(FINAL_DIR / "figures").mkdir(parents=True,exist_ok=True)

RAW = "0. Raw"
BEST_ML = "MLP"  # best model in residual-target run (RMSE + all tail metrics)
QS = [0.50, 0.90, 0.95, 0.99, 0.999]
FRACS = [0.10, 0.05, 0.01]

plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "white",
    "axes.facecolor": "#F4F6F9", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.4,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
})


def abs_err(df, col):
    return np.abs(df[col].values - df["obs_swh"].values)


def main():
    df = pd.read_csv(FINAL_DIR / "test_corrections.csv")
    # stored columns are CORRECTIONS (values to add to model_swh);
    # reconstruct corrected SWH for the method columns
    for c in df.columns:
        if c not in {"time", "lat", "lon", "model_swh", "obs_swh"}:
            df[c] = df["model_swh"] + df[c]
    with open(FINAL_DIR / "final_results.json") as f:
        results = json.load(f)

    stat = [n for n in results if n[0].isdigit()]
    best_stat = min(stat, key=lambda n: results[n]["RMSE"])
    methods = [RAW, best_stat, BEST_ML]
    q_labels = [f"P{int(q*100)}" if q * 100 == int(q * 100) else f"P{q*100:g}"
                for q in QS]

    # ── tables ─────────────────────────────────────────────────────────────
    q_rows, m_rows = [], []
    for m in results:
        e = abs_err(df, m)
        qd = {"method": m, **{lbl: float(np.quantile(e, q))
                              for lbl, q in zip(q_labels, QS)}}
        if m not in (RAW,):
            for lbl, q in zip(q_labels, QS):
                if q >= 0.9:
                    qd[f"cut_{lbl}"] = round(1 - qd[lbl] / float(
                        np.quantile(abs_err(df, RAW), q)), 3)
        q_rows.append(qd)
        e_sorted = np.sort(e)
        m_rows.append({"method": m, **{
            f"worst_{int(f*100)}pct": float(
                e_sorted[int(len(e) * (1 - f)):].sum() / e.sum())
            for f in FRACS}})

    quantiles = pd.DataFrame(q_rows)
    tail_mass = pd.DataFrame(m_rows)
    quantiles.to_csv(FINAL_DIR / "tail_error_quantiles.csv", index=False)
    tail_mass.to_csv(FINAL_DIR / "tail_error_mass.csv", index=False)
    print(quantiles.round(4).to_string(index=False))
    print()
    print(tail_mass.round(4).to_string(index=False))

    # ── figures ────────────────────────────────────────────────────────────
    fig_dir = FINAL_DIR / "figures"
    colors = {RAW: "#D64045", best_stat: "#16A085", BEST_ML: "#1A6FA8"}

    # 10. error quantile bars
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(4)
    w = 0.26
    for i, m in enumerate(methods):
        vals = [float(np.quantile(abs_err(df, m), q)) for q in QS[1:]]
        ax.bar(x + (i - 1) * w, vals, w, label=m, color=colors[m])
        for xi, v in zip(x + (i - 1) * w, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["P90", "P95", "P99", "P99.9"])
    ax.set_ylabel("|error| (m)")
    ax.set_title("Tail error quantiles, test 2021-2025\n"
                 "(P90 = only the worst 10% exceed this)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "10_error_quantiles.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\n  saved {fig_dir / '10_error_quantiles.png'}")

    # 11. spatial P99 map: Raw vs best ML
    def p99_pivot(col):
        tmp = pd.DataFrame({"lat": df.lat, "lon": df.lon,
                            "e": abs_err(df, col)})
        return tmp.pivot_table(index="lat", columns="lon", values="e",
                               aggfunc=lambda x: np.quantile(x, 0.99))

    zmaps = [p99_pivot(RAW), p99_pivot(BEST_ML)]
    vmax = max(np.nanmax(z.values) for z in zmaps)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True,
                             sharey=True)
    for ax, m, z in zip(axes, [RAW, BEST_ML], zmaps):
        im = ax.pcolormesh(z.columns.values, z.index.values, z.values,
                           cmap="YlOrRd", vmin=0, vmax=vmax)
        ax.set_title(f"P99 |err| - {m}")
        ax.set_xlabel("Longitude")
        if ax is axes[0]:
            ax.set_ylabel("Latitude")
        fig.colorbar(im, ax=ax, label="m", shrink=0.85)
    fig.suptitle("Per-cell P99 of monthly |error|, test 2021-2025",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "11_spatial_p99.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {fig_dir / '11_spatial_p99.png'}")


if __name__ == "__main__":
    main()
