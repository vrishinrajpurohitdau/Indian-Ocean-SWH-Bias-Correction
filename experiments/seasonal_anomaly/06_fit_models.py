"""Fit the selected corrections and evaluate held-out monthly fields. Experiment: seasonal anomaly."""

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

from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

import torch
import torch.nn as nn

# ═════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═════════════════════════════════════════════════════════════════════════════

ROOT = Path.cwd()
SCENARIO = os.environ.get("SCENARIO", "ssp126")
PAIRED_CSV = (ROOT / "data" / "final_swh_processed" /
              f"paired_swh_{SCENARIO}_2015-2025.csv")
TUNING_DIR = (ROOT / "experiments" / "seasonal_anomaly" /
              "results" / "bias_correction" / SCENARIO / "tuning")
OUT_DIR = (ROOT / "experiments" / "seasonal_anomaly" /
           "results" / "bias_correction" / SCENARIO / "final")

TRAIN_END = "2020-12-31"
FEATURES = ["model_anom", "lat", "lon"]  # month dropped (kept as lookup)
SEED = 42

plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "white",
    "axes.facecolor": "#F4F6F9", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#CCCCCC",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
})
COLORS = ["#D64045", "#E67E22", "#8E44AD", "#1A6FA8", "#16A085",
          "#2ECC71", "#C0392B", "#2980B9", "#27AE60", "#F39C12",
          "#8E44AD", "#7F8C8D", "#D35400"]


# ═════════════════════════════════════════════════════════════════════════════
# DATA
# ═════════════════════════════════════════════════════════════════════════════

def load_split():
    df = pd.read_csv(PAIRED_CSV)
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month
    df = df.sort_values(["time", "lat", "lon"]).reset_index(drop=True)
    train = df[df["time"] <= TRAIN_END].copy()
    test = df[df["time"] > TRAIN_END].copy()
    return train, test


# ═════════════════════════════════════════════════════════════════════════════
# STATISTICAL METHODS
# ═════════════════════════════════════════════════════════════════════════════


# ── Seasonal-mean-remove helpers (per-cell monthly climatology, train-only) ──

def compute_climatology(df):
    g = df.groupby(['lat','lon','month'])
    return g['obs_swh'].mean(), g['model_swh'].mean()

def apply_anomaly(df, obs_clim, model_clim):
    idx = __import__('pandas').MultiIndex.from_arrays([df['lat'], df['lon'], df['month']])
    df = df.copy()
    df['obs_clim'] = obs_clim.reindex(idx).values
    df['model_clim'] = model_clim.reindex(idx).values
    df['obs_anom'] = df['obs_swh'] - df['obs_clim']
    df['model_anom'] = df['model_swh'] - df['model_clim']
    df['y_anom'] = df['obs_anom'] - df['model_anom']
    return df

def save_climatology(obs_clim, model_clim, out_dir):
    import json, pandas as pd
    rec=[]
    for (lat,lon,m), v in obs_clim.items():
        rec.append({'lat':float(lat),'lon':float(lon),'month':int(m),
                    'obs_clim':float(v),'model_clim':float(model_clim[(lat,lon,m)])})
    import pathlib as _p
    _p.Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(_p.Path(out_dir)/'obs_climatology.json','w') as f: json.dump(rec,f,indent=2)
    pd.DataFrame(rec).to_csv(_p.Path(out_dir)/'climatology.csv',index=False)


def method_raw(train, test, mcol="model_swh", ocol="obs_swh"):
    return test[mcol].values.copy()


def method_delta(train, test, mcol="model_swh", ocol="obs_swh"):
    return test[mcol].values - (train[mcol].mean() - train[ocol].mean())


def method_scaled_delta(train, test, mcol="model_swh", ocol="obs_swh"):
    ratio = train[ocol].mean() / train[mcol].mean()
    return test[mcol].values * ratio


def method_variance_scaling(train, test, mcol="model_swh", ocol="obs_swh"):
    m_mean, m_std = train[mcol].mean(), train[mcol].std()
    o_mean, o_std = train[ocol].mean(), train[ocol].std()
    return (test[mcol].values - m_mean) * (o_std / m_std) + o_mean


def method_eqm(train, test, mcol="model_swh", ocol="obs_swh", n=100):
    q = np.linspace(0, 1, n + 1)
    mq = np.quantile(train[mcol].values, q)
    oq = np.quantile(train[ocol].values, q)
    return np.interp(test[mcol].values, mq, oq)


def method_eqm_cell(train, test, mcol="model_swh", ocol="obs_swh", n=100):
    """
    Per-gridpoint EQM (literature-standard spatial baseline):
    one model->obs empirical CDF pair per (lat, lon) cell, fitted on that
    cell's TRAINING months only; each test value is mapped through its own
    cell's CDF pair. Unlike the global EQM, this preserves each cell's own
    bias/quantile structure (626 cells x 72 train months each).
    """
    q = np.linspace(0, 1, n + 1)
    tr = train.reset_index(drop=True).copy()
    te = test.reset_index(drop=True).copy()
    tr["_cell"] = tr[["lat", "lon"]].astype(str).agg("-".join, axis=1)
    te["_cell"] = te[["lat", "lon"]].astype(str).agg("-".join, axis=1)
    mqm = tr.groupby("_cell")[mcol].quantile(q).unstack()
    oqm = tr.groupby("_cell")[ocol].quantile(q).unstack()
    out = np.full(len(te), np.nan)
    for cell, sub in te.groupby("_cell"):
        out[sub.index] = np.interp(sub[mcol].values,
                                   mqm.loc[cell].values, oqm.loc[cell].values)
    return out


def method_pqm(train, test, mcol="model_swh", ocol="obs_swh"):
    m_pos = train[mcol][train[mcol] > 0].values
    o_pos = train[ocol][train[ocol] > 0].values
    mp = stats.weibull_min.fit(m_pos, floc=0)
    op = stats.weibull_min.fit(o_pos, floc=0)
    cdf = stats.weibull_min.cdf(np.maximum(test[mcol].values, 1e-6), *mp)
    return stats.weibull_min.ppf(np.clip(cdf, 1e-8, 1 - 1e-8), *op)


# ═════════════════════════════════════════════════════════════════════════════
# TUNED ML MODELS
# ═════════════════════════════════════════════════════════════════════════════

def build_tuned(name, params):
    """Build a scaled pipeline for model `name` and apply tuned params
    (prefixed keys, e.g. 'randomforestregressor__max_depth'). The
    StandardScaler is part of the pipeline -> fitted on training data only
    -> NO test leakage."""
    if name == "RF":
        pipe = make_pipeline(StandardScaler(),
                             RandomForestRegressor(n_jobs=1, random_state=SEED))
    elif name == "XGBoost":
        pipe = make_pipeline(StandardScaler(),
                             XGBRegressor(n_jobs=1, random_state=SEED))
    elif name == "LightGBM":
        pipe = make_pipeline(StandardScaler(),
                             LGBMRegressor(n_jobs=1, random_state=SEED,
                                           verbose=-1))
    elif name == "MLP":
        pipe = make_pipeline(StandardScaler(),
                             MLPRegressor(max_iter=500, early_stopping=True,
                                          random_state=SEED))
    elif name == "Polynomial":
        pipe = make_pipeline(StandardScaler(),
                             PolynomialFeatures(include_bias=False), Ridge())
    elif name == "Ridge":
        pipe = make_pipeline(StandardScaler(), Ridge())
    elif name == "Lasso":
        pipe = make_pipeline(StandardScaler(), Lasso(max_iter=5000))
    else:
        raise ValueError(name)
    return pipe.set_params(**params)


# ═════════════════════════════════════════════════════════════════════════════
# UNET (deep spatial baseline)
# ═════════════════════════════════════════════════════════════════════════════

UNET_EPOCHS = 60
UNET_BATCH = 16
UNET_LR = 1e-3
UNET_BASE = 32
UNET_PAD = 32          # pad 29x25 -> 32x32 (divisible by 4 for 2 maxpools)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=2, base=32):
        super().__init__()
        self.e1 = ConvBlock(in_ch, base)
        self.p1 = nn.MaxPool2d(2)
        self.e2 = ConvBlock(base, base * 2)
        self.p2 = nn.MaxPool2d(2)
        self.b = ConvBlock(base * 2, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = ConvBlock(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.p1(e1))
        b = self.b(self.p2(e2))
        d2 = self.d2(torch.cat([self.u2(b), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)


def _unet_grids(df):
    """Build (model field, residual target, ocean mask, month field) grids."""
    lats = np.sort(df.lat.unique())
    lons = np.sort(df.lon.unique())
    li = {v: i for i, v in enumerate(lats)}
    lj = {v: j for j, v in enumerate(lons)}
    H, W = len(lats), len(lons)
    times = np.sort(df.time.unique())
    model_g = np.full((len(times), H, W), np.nan, dtype=np.float32)
    targ_g = np.full((len(times), H, W), np.nan, dtype=np.float32)
    month_g = np.zeros((len(times), H, W), dtype=np.float32)
    for ti, t in enumerate(times):
        sub = df[df.time == t]
        month_g[ti] = pd.Timestamp(t).month / 12.0
        for _, r in sub.iterrows():
            model_g[ti, li[r.lat], lj[r.lon]] = r.model_swh
            targ_g[ti, li[r.lat], lj[r.lon]] = r.obs_swh - r.model_swh
    mask = np.isfinite(model_g).astype(np.float32)
    model_g = np.nan_to_num(model_g, nan=0.0)
    targ_g = np.nan_to_num(targ_g, nan=0.0)
    return model_g, targ_g, mask, month_g, H, W


def _pad(a, H, W):
    return np.pad(a, ((0, 0), (0, UNET_PAD - H), (0, UNET_PAD - W)),
                  mode="constant", constant_values=0.0)


def _unet_grids_anom(df):
    lats = __import__("numpy").sort(df.lat.unique())
    lons = __import__("numpy").sort(df.lon.unique())
    li = {v: i for i, v in enumerate(lats)}
    lj = {v: j for j, v in enumerate(lons)}
    H, W = len(lats), len(lons)
    times = __import__("numpy").sort(df.time.unique())
    model_g = __import__("numpy").full((len(times), H, W), __import__("numpy").nan, dtype=__import__("numpy").float32)
    targ_g = __import__("numpy").full((len(times), H, W), __import__("numpy").nan, dtype=__import__("numpy").float32)
    for ti, t in enumerate(times):
        sub = df[df.time == t]
        for _, r in sub.iterrows():
            model_g[ti, li[r.lat], lj[r.lon]] = r.model_anom
            targ_g[ti, li[r.lat], lj[r.lon]] = r.y_anom
    mask = __import__("numpy").isfinite(model_g).astype(__import__("numpy").float32)
    model_g = __import__("numpy").nan_to_num(model_g, nan=0.0)
    targ_g = __import__("numpy").nan_to_num(targ_g, nan=0.0)
    return model_g, targ_g, mask, H, W


def fit_predict_unet(train, test, base=UNET_BASE, lr=UNET_LR, epochs=UNET_EPOCHS):
    """Train UNet on the residual (obs-model) field, return corrected test + train."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    m_tr, t_tr, mk_tr, H, W = _unet_grids_anom(train)
    m_te, _, mk_te, H2, W2 = _unet_grids_anom(test)
    ocean_mask = mk_te[0].astype(bool)          # [H, W] ocean cells (constant)

    m_tr, t_tr, mk_tr = [_pad(x, H, W) for x in (m_tr, t_tr, mk_tr)]
    m_te = _pad(m_te, H, W)

    X_tr = torch.tensor(m_tr[:, None])   # [T,1,32,32]
    Y_tr = torch.tensor(t_tr[:, None])                     # [T,1,32,32]
    M_tr = torch.tensor(mk_tr[:, None])
    X_te = torch.tensor(m_te[:, None])

    model = UNet(in_ch=1, base=base).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), UNET_BATCH):
            idx = perm[i:i + UNET_BATCH]
            xb, yb, mb = (t[idx].to(device) for t in (X_tr, Y_tr, M_tr))
            pred = model(xb)
            loss = ((pred - yb) ** 2 * mb).sum() / mb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        corr_te = model(X_te.to(device)).cpu().numpy()[:, 0, :H, :W]
        corr_tr = model(X_tr.to(device)).cpu().numpy()[:, 0, :H, :W]

    def flatten(c):
        return np.concatenate([c[t][ocean_mask] for t in range(c.shape[0])])

    corr_te_flat = flatten(corr_te)
    corr_tr_flat = flatten(corr_tr)
    return (test["model_anom"].values + corr_te_flat + test["obs_clim"].values,
            train["model_swh"].values + corr_tr_flat)


# ═════════════════════════════════════════════════════════════════════════════
# EVALUATION + PLOTS
# ═════════════════════════════════════════════════════════════════════════════

def evaluate(obs, pred):
    err = pred - obs
    aerr = np.abs(err)
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "Bias": float(np.mean(err)),
        "R2": float(r2_score(obs, pred)),
        "Corr": float(np.corrcoef(obs, pred)[0, 1]),
        "P90": float(np.quantile(aerr, 0.90)),
        "P95": float(np.quantile(aerr, 0.95)),
        "P99": float(np.quantile(aerr, 0.99)),
    }


def plot_metrics(results, out_path):
    names = list(results.keys())
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    for ax, key, ylab, title in [
        (axes[0, 0], "RMSE", "RMSE (m)", "RMSE"),
        (axes[0, 1], "MAE", "MAE (m)", "MAE"),
        (axes[0, 2], "Bias", "Bias (m)", "Bias"),
        (axes[1, 0], "R2", "R2", "R2"),
        (axes[1, 1], "P90", "P90 |err| (m)", "P90 (90th pct of |error|)"),
        (axes[1, 2], "P99", "P99 |err| (m)", "P99 (99th pct of |error|)"),
    ]:
        vals = [results[n][key] for n in names]
        ax.bar(range(len(names)), [abs(v) if key == "Bias" else v for v in vals],
               color=[COLORS[i % len(COLORS)] for i in range(len(names))])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(alpha=0.4, axis="y")
        for i, v in enumerate(vals):
            ax.text(i, abs(v) if key == "Bias" else v, f"{v:.3f}",
                    ha="center", fontsize=7.5)
    fig.suptitle(f"FINAL tuned models - test 2021-2025 ({SCENARIO})",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_generalisation(results, out_path):
    names = list(results.keys())
    tr = [results[n]["RMSE_train"] for n in names]
    te = [results[n]["RMSE"] for n in names]
    gaps = [results[n]["Gap"] for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    axes[0].bar(x - w / 2, tr, w, color="#16A085", label="Train RMSE (2015-2020)")
    axes[0].bar(x + w / 2, te, w, color="#1A6FA8", label="Test RMSE (2021-2025)")
    axes[0].set_ylabel("RMSE (m)")
    axes[0].set_title(f"FINAL models - generalisation gap ({SCENARIO})")
    axes[0].legend()
    axes[0].grid(alpha=0.4, axis="y")
    colors = ["#D64045" if g > 0.05 else "#2ECC71" for g in gaps]
    axes[1].bar(x, gaps, color=colors)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_ylabel("Gap (m)")
    axes[1].set_title("Gap = test - train (green: ok, red: overfit)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=40, ha="right", fontsize=8.5)
    axes[1].grid(alpha=0.4, axis="y")
    for i, g in enumerate(gaps):
        axes[0].text(x[i], max(tr[i], te[i]) + 0.01, f"{g:+.3f}",
                     ha="center", fontsize=7.5, color="#8E44AD")
        axes[1].text(x[i], g, f"{g:+.3f}", ha="center",
                     va="bottom" if g >= 0 else "top", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_timeseries(test, predictions, out_path):
    t = np.sort(test["time"].unique())
    o = test.groupby("time")["obs_swh"].mean().values
    STYLE = {"0. Raw": ("#7F8C8D", "--"),   # grey, dashed reference
             "MLP":     ("#1976D2", "-"),   # strong blue
             "LightGBM": ("#F57C00", "-")}  # strong orange
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(t, o, color="black", lw=2, label="Obs")
    for name, (col, ls) in STYLE.items():
        if name not in predictions:
            continue
        tmp = test.copy()
        tmp["c"] = predictions[name]
        ax.plot(t, tmp.groupby("time")["c"].mean().values, lw=1.3,
                alpha=0.95, color=col, ls=ls, label=name)
    ax.set_ylabel("ROI-mean SWH (m)")
    ax.set_title(f"FINAL tuned models - test time series ({SCENARIO})")
    ax.legend(fontsize=7.5, ncol=4)
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print(f"  FINAL bias correction (tuned) | scenario = {SCENARIO}")
    print(f"  refit on 2015-2020 | test 2021-2025 (one-shot)")
    print("=" * 70)

    train, test = load_split()
    print(f"  train: {len(train):,} rows | test: {len(test):,} rows")
    obs_clim, model_clim = compute_climatology(train)
    train_a = apply_anomaly(train, obs_clim, model_clim)
    test_a = apply_anomaly(test, obs_clim, model_clim)
    save_climatology(obs_clim, model_clim, OUT_DIR)
    print(f"  anomaly climatology: {len(obs_clim)} cell-month combos")
    obs_test = test["obs_swh"].values
    obs_train = train["obs_swh"].values
    model_test = test["model_swh"].values
    model_train = train["model_swh"].values

    # statistical (these output CORRECTED SWH directly)
    results, predictions = {}, {}
    for name, fn in {
        "0. Raw": method_raw,
        "1. Delta": method_delta,
        "2. Scaled Delta": method_scaled_delta,
        "3. Variance Scaling": method_variance_scaling,
        "4. EQM": method_eqm,
        "5. EQM (per-cell)": method_eqm_cell,
        "6. PQM": method_pqm,
    }.items():
        pred = fn(train, test)
        predictions[name] = pred
        res = evaluate(obs_test, pred)
        res_tr = evaluate(obs_train, fn(train, train))
        res["RMSE_train"] = res_tr["RMSE"]
        res["Gap"] = res["RMSE"] - res_tr["RMSE"]
        res["Gap_pct"] = 100 * res["Gap"] / res_tr["RMSE"]
        results[name] = res
        print(f"  [{name}] RMSE={res['RMSE']:.4f} Bias={res['Bias']:+.4f} "
              f"Gap={res['Gap']:+.4f}")

    # tuned ML -- RESIDUAL LEARNING: target = obs - model (the BIAS),
    # model predicts the correction, corrected = model + correction
    with open(TUNING_DIR / "best_params.json") as f:
        best_params = json.load(f)
    X_tr = train_a[FEATURES].values
    X_te = test_a[FEATURES].values
    y_tr = train_a["y_anom"].values
    for name in ["RF", "XGBoost", "LightGBM", "MLP",
                 "Polynomial", "Ridge", "Lasso"]:
        model = build_tuned(name, best_params[name])
        model.fit(X_tr, y_tr)
        corr_te = model.predict(X_te)               # = predicted anomaly bias
        corr_tr = model.predict(X_tr)
        pred_te = test_a["model_anom"].values + corr_te + test_a["obs_clim"].values
        pred_tr = train_a["model_anom"].values + corr_tr + train_a["obs_clim"].values
        predictions[name] = pred_te
        res = evaluate(obs_test, pred_te)
        res_tr = evaluate(obs_train, pred_tr)
        res["RMSE_train"] = res_tr["RMSE"]
        res["Gap"] = res["RMSE"] - res_tr["RMSE"]
        res["Gap_pct"] = 100 * res["Gap"] / res_tr["RMSE"]
        results[name] = res
        print(f"  [{name}] RMSE={res['RMSE']:.4f} Bias={res['Bias']:+.4f} "
              f"Gap={res['Gap']:+.4f}")

    # UNet (deep spatial baseline) - anomaly residual, tuned params
    unet_cfg = best_params.get("UNet", {})
    pred_te_unet, pred_tr_unet = fit_predict_unet(
        train_a, test_a,
        base=unet_cfg.get("base", UNET_BASE),
        lr=unet_cfg.get("lr", UNET_LR),
        epochs=unet_cfg.get("epochs", UNET_EPOCHS))
    predictions["UNet"] = pred_te_unet
    res = evaluate(obs_test, pred_te_unet)
    res_tr = evaluate(obs_train, pred_tr_unet)
    res["RMSE_train"] = res_tr["RMSE"]
    res["Gap"] = res["RMSE"] - res_tr["RMSE"]
    res["Gap_pct"] = 100 * res["Gap"] / res_tr["RMSE"]
    results["UNet"] = res
    print(f"  [UNet] RMSE={res['RMSE']:.4f} Bias={res['Bias']:+.4f} "
          f"Gap={res['Gap']:+.4f}")

    # save
    with open(OUT_DIR / "final_results.json", "w") as f:
        json.dump(results, f, indent=2)
    pd.DataFrame(results).T.round(4).to_csv(OUT_DIR / "final_table.csv")

    # save test CORRECTIONS (long format, one column per method).
    # value = the correction to ADD to model_swh: corrected = model_swh + col.
    # Raw column is all zeros (no correction); statistical columns are
    # (corrected - model); ML columns are the predicted bias directly.
    corr_df = test[["time", "lat", "lon", "model_swh", "obs_swh"]].copy()
    for name, p in predictions.items():
        corr_df[name] = p - model_test
    corr_df.to_csv(OUT_DIR / "test_corrections.csv", index=False)
    print(f"  saved test corrections: {OUT_DIR / 'test_corrections.csv'} "
          f"({len(corr_df):,} rows x {corr_df.shape[1]} cols)")

    plot_metrics(results, fig_dir / "01_metrics_bars.png")
    plot_timeseries(test, predictions, fig_dir / "02_timeseries.png")
    plot_generalisation(results, fig_dir / "03_generalisation.png")

    print("\n" + "=" * 70)
    print(f"  DONE -> {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
