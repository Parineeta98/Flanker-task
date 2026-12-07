"""common.py -- argument parsing and output folders shared by the numbered scripts."""
import argparse
from pathlib import Path

import config as cfg
import pipeline as pl


def parse_args(description: str, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data", type=Path, default=cfg.DEFAULT_DATA,
                    help="combined data file (.csv or .xlsx); default: the simulated data")
    ap.add_argument("--label", default=None,
                    help="output sub-folder under results/ (default: 'simulated' or 'real', detected from the file)")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for bootstrap steps")
    if extra:
        extra(ap)
    return ap.parse_args()


def setup(args):
    """Load data and return (df, label, results_dir)."""
    df, detected = pl.load_data(args.data)
    label = args.label or detected
    out = cfg.RESULTS / label
    out.mkdir(parents=True, exist_ok=True)
    if label == "simulated":
        print("*** SIMULATED DATA: results below are pipeline checks, not findings about people. ***")
    return df, label, out


def banner(label: str) -> str:
    return "SIMULATED DATA - not real participants" if label == "simulated" else ""
