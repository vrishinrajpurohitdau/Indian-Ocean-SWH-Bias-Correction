"""Check a fresh checkout without downloading data or importing ML libraries."""
import json
import re
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    pipeline = runpy.run_path(str(ROOT / "run.py"))
    roots = (pipeline["ACCESS"], pipeline["EARTH"])
    paths = [p for p, _ in pipeline["inputs"]()]
    paths.extend(root / p for p, _, _ in pipeline["observations"]() for root in roots)
    manifest = read_json(ROOT / "inputs.json")
    names = {p.relative_to(ROOT).as_posix() for p in paths}
    require(len(names) == 996 and names == set(manifest), "Input manifest mismatch")
    require(all(re.fullmatch("[a-f0-9]{64}", h) for h in manifest.values()), "Invalid SHA-256")
    scripts = [ROOT / "run.py", ROOT / "check_release.py"]
    for root in roots:
        for variant in pipeline["VARIANTS"]:
            for scenario in pipeline["SCENARIOS"]:
                params = pipeline["parameters"](root, variant, scenario)
                require(read_json(params), f"Empty parameter file: {params}")
    for variant in pipeline["VARIANTS"]:
        for step in (range(1, 9) if variant == "benchmark" else (5, 6)):
            scripts.append(pipeline["stage"](step, variant))
    analysis = ROOT / "analysis"
    require(read_json(analysis / "coastline.json")["lines"], "Missing coastline coordinates")
    scripts.extend(analysis / f"{name}.py" for name in pipeline["ANALYSES"])
    for script in scripts:
        compile(script.read_bytes(), str(script), "exec")
    print(f"OK: {len(scripts)} scripts, 12 parameter sets, 996 manifest entries and coastline data.")


if __name__ == "__main__":
    main()
