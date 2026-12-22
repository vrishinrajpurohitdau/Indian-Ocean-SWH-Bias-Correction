"""Collect manuscript additions from saved outputs; never fit or change a model."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parents[1] / "reports/monthly_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)
monthly, experiments, consistency = [], [], []
for sc in ('ssp126', 'ssp585'):
    d = pd.read_csv(ROOT / f'results/bias_correction/{sc}/final/test_corrections.csv', parse_dates=['time'])
    d['month'] = d.time.dt.month
    d['raw_error'] = d.model_swh - d.obs_swh
    d['mlp_error'] = d.raw_error + d.MLP
    for month, g in d.groupby('month'):
        monthly.append(dict(scenario=sc, month=int(month), raw_bias=g.raw_error.mean(),
                            mlp_bias=g.mlp_error.mean(), n=len(g)))
    for variant, folder in [('Main', 'results/bias_correction'),
                            ('Exp01', 'experiments/seasonal_anomaly/results/bias_correction'),
                            ('Exp02', 'experiments/shuffled_rows/results/bias_correction')]:
        j = json.loads((ROOT / folder / sc / 'final/final_results.json').read_text())
        for method in ('MLP', 'Ridge'):
            experiments.append(dict(scenario=sc, variant=variant, method=method,
                                    **{k:j[method][k] for k in ('RMSE', 'Bias', 'Gap')}))
    grid = pd.read_csv(OUT.parent / 'grid_check.csv')
    for pooled, group in grid[grid.scenario==sc].groupby('pooled'):
        consistency.append(dict(scenario=sc,pooled=bool(pooled),max_residual=float(group.max_residual.max()),rmse=float(np.sqrt(group.mse.mean()))))
pd.DataFrame(monthly).to_csv(OUT / 'monthly_bias_evidence.csv', index=False)
pd.DataFrame(experiments).to_csv(OUT / 'experiment_evidence.csv', index=False)
(OUT / 'native_weighting_evidence.json').write_text(json.dumps(consistency, indent=2))
m = pd.DataFrame(monthly)
counts = {sc:int((abs(g.mlp_bias)>abs(g.raw_bias)).sum()) for sc,g in m.groupby('scenario')}
assert counts == {'ssp126':4, 'ssp585':3}, counts
(OUT / 'monthly_bias_counts.json').write_text(json.dumps(counts, indent=2))
print(json.dumps({'monthly_bias_growth_counts':counts, 'native_weighting':consistency}, indent=2))
