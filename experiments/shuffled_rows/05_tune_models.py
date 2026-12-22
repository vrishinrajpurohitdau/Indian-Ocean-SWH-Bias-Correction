"""Select model settings using chronological validation. Experiment: shuffled rows."""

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

from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RandomizedSearchCV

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
OUT_DIR = ROOT / "experiments" / "shuffled_rows" / "results" / "bias_correction" / SCENARIO / "tuning"

VAL_START, VAL_END = "2018-01-01", "2019-12-31"   # tune-val window (2 years)
N_ITER = 30
SEED = 42

FEATURES = ["model_swh", "lat", "lon", "month"]

plt.rcParams.update({
    "figure.dpi": 130, "figure.facecolor": "white",
    "axes.facecolor": "#F4F6F9", "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#CCCCCC",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
})


# ═════════════════════════════════════════════════════════════════════════════
# PARAM SEARCH SPACES
# ═════════════════════════════════════════════════════════════════════════════

def param_spaces():
    return {
        "RF": {
            "randomforestregressor__n_estimators": randint(100, 600),
            "randomforestregressor__max_depth": [6, 10, 14, None],
            "randomforestregressor__min_samples_leaf": [1, 2, 5],
            "randomforestregressor__max_features": [0.5, 0.7, 1.0],
        },
        "XGBoost": {
            "xgbregressor__n_estimators": randint(200, 700),
            "xgbregressor__max_depth": [3, 5, 7],
            "xgbregressor__learning_rate": [0.02, 0.05, 0.1],
            "xgbregressor__subsample": [0.7, 0.9, 1.0],
            "xgbregressor__colsample_bytree": [0.7, 0.9, 1.0],
            "xgbregressor__reg_lambda": loguniform(0.1, 10),
        },
        "LightGBM": {
            "lgbmregressor__n_estimators": randint(200, 700),
            "lgbmregressor__num_leaves": [16, 31, 64],
            "lgbmregressor__max_depth": [-1, 5, 8],
            "lgbmregressor__learning_rate": [0.02, 0.05, 0.1],
            "lgbmregressor__subsample": [0.7, 0.9, 1.0],
            "lgbmregressor__colsample_bytree": [0.7, 0.9, 1.0],
        },
        "MLP": {
            "mlpregressor__hidden_layer_sizes": [(64, 32), (128, 64), (64, 64, 32)],
            "mlpregressor__alpha": loguniform(1e-4, 1e-2),
            "mlpregressor__learning_rate_init": [1e-3, 5e-3, 1e-2],
            "mlpregressor__batch_size": [32, 64],
        },
        "Polynomial": {
            "polynomialfeatures__degree": [2, 3, 4],
            "ridge__alpha": loguniform(0.1, 10),
        },
        "Ridge": {
            "ridge__alpha": loguniform(1e-2, 1e2),
        },
        "Lasso": {
            "lasso__alpha": loguniform(1e-4, 1e-1),
        },
    }


def build_estimator(name):
    # ALL models are wrapped in a StandardScaler pipeline for uniform,
    # leakage-free preprocessing (scaler fitted on train data only).
    if name == "RF":
        return make_pipeline(StandardScaler(),
                             RandomForestRegressor(n_jobs=1, random_state=SEED))
    if name == "XGBoost":
        return make_pipeline(StandardScaler(),
                             XGBRegressor(n_jobs=1, random_state=SEED))
    if name == "LightGBM":
        return make_pipeline(StandardScaler(),
                             LGBMRegressor(n_jobs=1, random_state=SEED, verbose=-1))
    if name == "MLP":
        return make_pipeline(StandardScaler(),
                             MLPRegressor(max_iter=500, early_stopping=True,
                                          random_state=SEED))
    if name == "Polynomial":
        return make_pipeline(StandardScaler(),
                             PolynomialFeatures(include_bias=False),
                             Ridge())
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge())
    if name == "Lasso":
        return make_pipeline(StandardScaler(), Lasso(max_iter=5000))
    raise ValueError(name)


# ═════════════════════════════════════════════════════════════════════════════
# UNET (deep spatial baseline) - tuning machinery
# ═════════════════════════════════════════════════════════════════════════════

UNET_PAD = 32
LATS2_FULL = __import__("numpy").arange(-31, 25.01, 2)  # 29 values
LONS2_FULL = __import__("numpy").arange(51, 99.01, 2)   # 25 values
UNET_BATCH = 16
UNET_EPOCHS = 60
UNET_GRID = [(b, lr) for b in (16, 32, 64) for lr in (5e-4, 1e-3, 2e-3)]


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
    # Fixed full 2-deg grid (random split is sparse per month, so df.unique() would miss lats)
    lats = LATS2_FULL
    lons = LONS2_FULL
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


def _train_eval_unet(tr_df, va_df, base, lr, epochs, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    m_tr, t_tr, mk_tr, mo_tr, H, W = _unet_grids(tr_df)
    m_va, _, mk_va, mo_va, _, _ = _unet_grids(va_df)
    ocean_mask = mk_va[0].astype(bool)

    m_tr, t_tr, mk_tr, mo_tr = [_pad(x, H, W) for x in (m_tr, t_tr, mk_tr, mo_tr)]
    m_va, mo_va = _pad(m_va, H, W), _pad(mo_va, H, W)

    X_tr = torch.tensor(np.stack([m_tr, mo_tr], axis=1))
    Y_tr = torch.tensor(t_tr[:, None])
    M_tr = torch.tensor(mk_tr[:, None])
    X_va = torch.tensor(np.stack([m_va, mo_va], axis=1))

    model = UNet(in_ch=2, base=base).to(device)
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
        corr_va = model(X_va.to(device)).cpu().numpy()[:, 0, :H, :W]
    # per-time ocean mask (random split has sparse coverage per month)
    corr_flat = np.concatenate([corr_va[t][mk_va[t].astype(bool)]
                                for t in range(corr_va.shape[0])])
    corrected = va_df["model_swh"].values + corr_flat
    err = corrected - va_df["obs_swh"].values
    return float(np.sqrt(np.mean(err ** 2))), float(err.mean())


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT_DIR / "figures"
    fig_dir.mkdir(exist_ok=True)

    print("=" * 70)
    print(f"  Hyperparameter tuning | scenario = {SCENARIO}")
    print(f"  tune-train 2015-2017 | tune-val 2018-2019 | test untouched")
    print("=" * 70)

    df = pd.read_csv(PAIRED_CSV)
    df["time"] = pd.to_datetime(df["time"])
    df["month"] = df["time"].dt.month
    # SHUFFLED TRAIN ORDER: same era rows as Main, tune-train row order shuffled
    tr = df[df["time"] < VAL_START].copy().sample(frac=1, random_state=SEED).reset_index(drop=True)
    va = df[(df["time"] >= VAL_START) & (df["time"] <= VAL_END)].copy().reset_index(drop=True)
    print(f"  tune-train rows: {len(tr):,} (2015-2017, row ORDER shuffled) | tune-val rows: {len(va):,} (2018-2019)")
    print(f"  NOTE: identical eras to Main; only the ORDER of training rows is randomized")

    # print time coverage for sanity
    print(f"  tune-train time span: {tr.time.min().date()} .. {tr.time.max().date()}")
    print(f"  tune-val   time span: {va.time.min().date()} .. {va.time.max().date()}")

    X_tr = tr[FEATURES].values
    X_va = va[FEATURES].values
    # residual target: model is fit on the BIAS (obs - model), not obs itself
    y_tr = tr["obs_swh"].values - tr["model_swh"].values
    y_va = va["obs_swh"].values - va["model_swh"].values

    # fixed single split: [(tune-train idx, tune-val idx)]
    split = [(
        np.arange(len(X_tr)),
        np.arange(len(X_tr), len(X_tr) + len(X_va)),
    )]
    # note: RandomizedSearchCV indexes X = concatenation of both
    X_all = np.vstack([X_tr, X_va])
    y_all = np.concatenate([y_tr, y_va])

    best_params, summary_rows = {}, []
    for name, space in param_spaces().items():
        est = build_estimator(name)
        search = RandomizedSearchCV(
            est, space, n_iter=N_ITER, cv=split,
            scoring="neg_root_mean_squared_error",
            random_state=SEED, n_jobs=1, refit=False)
        search.fit(X_all, y_all)
        bp = search.best_params_
        best_params[name] = bp

        # refit best on tune-train only to get honest val RMSE + bias
        best_est = search.estimator.set_params(**bp)
        best_est.fit(X_tr, y_tr)
        p = best_est.predict(X_va)
        val_rmse = float(np.sqrt(np.mean((p - y_va) ** 2)))
        val_bias = float(np.mean(p - y_va))

        summary_rows.append({
            "model": name,
            "val_rmse": val_rmse,
            "val_bias": val_bias,
            "best_params": json.dumps(
                {k: (int(v) if isinstance(v, np.integer) else v)
                 for k, v in bp.items()}),
        })
        print(f"  [{name}] val RMSE={val_rmse:.4f} | val bias={val_bias:+.4f}")
        print(f"      params: {json.dumps(best_params[name])}")

    # UNet tuning: small grid over base channels x learning rate (epochs fixed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    unet_best, unet_rmse, unet_bias = None, np.inf, np.nan
    for base, lr in UNET_GRID:
        rmse, bias = _train_eval_unet(tr, va, base, lr, UNET_EPOCHS, device)
        print(f"  [UNet base={base} lr={lr:.0e}] val RMSE={rmse:.4f} | "
              f"val bias={bias:+.4f}")
        if rmse < unet_rmse:
            unet_rmse, unet_bias = rmse, bias
            unet_best = {"base": base, "lr": lr, "epochs": UNET_EPOCHS}
    best_params["UNet"] = unet_best
    summary_rows.append({
        "model": "UNet", "val_rmse": unet_rmse, "val_bias": unet_bias,
        "best_params": json.dumps(unet_best),
    })
    print(f"  [UNet] BEST val RMSE={unet_rmse:.4f} | params={unet_best}")

    with open(OUT_DIR / "best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)
    summary = pd.DataFrame(summary_rows).sort_values("val_rmse")
    summary.round(4).to_csv(OUT_DIR / "tuning_summary.csv", index=False)

    # figure: val RMSE by model
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(summary["model"], summary["val_rmse"], color="#1A6FA8")
    ax.set_ylabel("Val RMSE (m)")
    ax.set_title(f"Tuning results - validation RMSE 2018-2019 ({SCENARIO})")
    ax.grid(alpha=0.4, axis="y")
    for i, (rm, b) in enumerate(zip(summary["val_rmse"], summary["val_bias"])):
        ax.text(i, rm, f"{rm:.3f}\n(bias {b:+.3f})", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "tuning_scores.png", bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 70)
    print(f"  DONE -> {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
