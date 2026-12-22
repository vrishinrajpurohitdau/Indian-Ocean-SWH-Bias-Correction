"""Download, fit and evaluate Indian Ocean wave-height corrections."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
ACCESS = RUNS / "access_cm2"
EARTH = RUNS / "ec_earth3"
MODELS = {ACCESS: "ACCESS-CM2", EARTH: "EC-EARTH3"}
SCENARIOS = ("ssp126", "ssp585")
VARIANTS = ("benchmark", "seasonal_anomaly", "shuffled_rows")
ANALYSES = (
    "monsoon_comparisons", "offshore_exposure", "wave_maps",
    "regional_variability", "monthly_diagnostics", "sensitivity_checks",
)
BASE = ("https://data-cbr.csiro.au/thredds/fileServer/catch_all/"
        "oa-cmip6-wave/UniMelb-CSIRO_CMIP6_projections_phase1")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    """Yield the required monthly files, including the projection windows."""
    for root, model in MODELS.items():
        for scenario in SCENARIOS:
            url = f"{BASE}/{scenario}/{model}/CDFAC108/monmean"
            for year in [*range(2015, 2035), *range(2041, 2061)]:
                months = range(1, 13) if year <= 2025 else range(6, 10)
                for month in months:
                    name = f"ww3.{year}{month:02d}_hs_mean.nc"
                    path = root / "data/cowclip_phase1" / scenario / model / name
                    yield path, f"{url}/{name}"


def observations():
    for stream, years in [("my", (2004, 2020)), ("nrt", (2021, 2025))]:
        name = f"swh_obs_global_{years[0]}_{years[1]}.nc"
        yield Path("data/altimeter_swh/raw") / name, stream, years


def get_waves(probe=False):
    from netCDF4 import Dataset

    for path, url in inputs():
        if path.exists() or (probe and "201501" not in path.name):
            continue
        print(url, flush=True)
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".part")
        with urlopen(url, timeout=90) as response, tmp.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with Dataset(tmp) as ds:
            required = {"MAPSTA", "hs", "time", "latitude", "longitude"}
            if not required.issubset(ds.variables):
                raise ValueError(f"Missing wave variables in {url}")
        tmp.replace(path)


def get_obs():
    import copernicusmarine as cm
    from netCDF4 import Dataset

    for relative, stream, (start, end) in observations():
        path = ACCESS / relative
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            cm.subset(
                dataset_id=f"cmems_obs-wave_glo_phy-swh_{stream}_multi-l4-2deg_P1D-m",
                variables=["VAVH_DAILY_MEAN"],
                start_datetime=f"{start}-01-01",
                end_datetime=f"{end}-12-31T23:59:59",
                output_directory=path.parent,
                output_filename=path.name,
            )
        with Dataset(path) as ds:
            if "VAVH_DAILY_MEAN" not in ds.variables:
                raise ValueError(path)
        copy = EARTH / relative
        copy.parent.mkdir(exist_ok=True, parents=True)
        if not copy.exists():
            shutil.copyfile(path, copy)


def verify():
    expected = json.loads((ROOT / "inputs.json").read_text())
    paths = [path for path, _ in inputs()]
    paths.extend(root / p for p, _, _ in observations() for root in MODELS)
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} missing, first: {missing[0]}")
    changed = [p for p in paths if digest(p) != expected[p.relative_to(ROOT).as_posix()]]
    print(len(paths), "files,", len(changed), "different from original bytes", changed[:4])
    if changed:
        print("Updated products or re-encoding may change results. Compare regenerated scores.")


def run(script, root, scenario="ssp126"):
    """Isolate working directories and random state between model runs."""
    root.mkdir(exist_ok=True, parents=True)
    print(script.name, root.name, scenario, flush=True)
    env = dict(os.environ, SCENARIO=scenario, WAVE_MODEL=MODELS[root],
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
               MPLBACKEND="Agg", PYTHONUTF8="1")
    subprocess.run([sys.executable, "-X", "utf8", str(script)], cwd=root, check=True, env=env)


def stage(step, variant="benchmark"):
    folder = ROOT / "workflow"
    if variant != "benchmark":
        folder = ROOT / "experiments" / variant
    script, = folder.glob(f"{step:02d}_*.py")
    return script


def parameters(root, variant, scenario):
    return ROOT / "settings" / root.name / variant / f"{scenario}.json"


def process():
    verify()
    for root in MODELS:
        for step in (1, 2, 3):
            run(stage(step), root)


def fit(retune=False):
    for root in MODELS:
        for scenario in SCENARIOS:
            for variant in VARIANTS:
                if retune:
                    run(stage(5, variant), root, scenario)
                else:
                    base = root if variant == "benchmark" else root / "experiments" / variant
                    dest = base / "results/bias_correction" / scenario / "tuning/best_params.json"
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    shutil.copyfile(parameters(root, variant, scenario), dest)
                run(stage(6, variant), root, scenario)


def plots():
    for root in MODELS:
        for scenario in SCENARIOS:
            for step in (4, 7, 8):
                run(stage(step), root, scenario)


def analyse():
    REPORTS.mkdir(exist_ok=True)
    for name in ANALYSES:
        run(ROOT / "analysis" / f"{name}.py", ACCESS)


def main():
    actions = {
        "probe": lambda: get_waves(probe=True), "waves": get_waves, "obs": get_obs,
        "verify": verify, "process": process, "fit": fit, "retune": lambda: fit(retune=True),
        "plots": plots, "analyse": analyse,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[*actions, "all"])
    action = parser.parse_args().action
    if action == "all":
        for step in (process, fit, plots, analyse):
            step()
    else:
        actions[action]()


if __name__ == "__main__":
    main()
