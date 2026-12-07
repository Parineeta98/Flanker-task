"""
run_all.py -- run the whole analysis in order.

    python analysis/run_all.py                                  # simulated data
    python analysis/run_all.py --data path/to/Combined_data.xlsx --label real --jobs 4
    python analysis/run_all.py --with-simulation-checks         # also 05 (slow; simulated data only)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--jobs", default="1")
    ap.add_argument("--boot", default="1000")
    ap.add_argument("--with-simulation-checks", action="store_true")
    a = ap.parse_args()
    common = []
    if a.data:
        common += ["--data", a.data]
    if a.label:
        common += ["--label", a.label]
    steps = [
        ["01_preprocess.py"] + common,
        ["02_models.py"] + common + ["--boot", a.boot, "--jobs", a.jobs],
        ["03_effect_size.py"] + common,
        ["04_figures.py"] + common,
        ["06_reliability.py"] + common,
    ]
    if a.with_simulation_checks:
        steps.append(["05_simulation_checks.py", "--jobs", a.jobs])
    for step in steps:
        print(f"\n===== {step[0]} =====", flush=True)
        subprocess.run([sys.executable, str(HERE / step[0])] + step[1:], check=True)


if __name__ == "__main__":
    main()
