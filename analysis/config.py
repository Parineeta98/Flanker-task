"""
config.py -- every analysis constant in one place (see ANALYSIS_PLAN.md).

All paths are relative to the project folder (the folder that contains `analysis/`),
so the code runs on any computer. Point the scripts at real data with `--data`.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "simulated_data" / "Combined_data_simulated.csv"
RESULTS = ROOT / "results"

# --- conditions: the `type` column of the experiment output ---
CONDITIONS = ("con", "neu", "incon")      # reference level first
REFERENCE = "con"

# --- preprocessing (plan section 3) ---
MIN_RT_MS = 150.0                  # anticipations: drop RT < 150 ms
SD_MULT = 3.0                      # slow outliers: per participant, mean + 3 SD ...
FIXED_UPPER_MS = 1500.0            # ... sensitivity analysis: fixed cutoff
MIN_PARTICIPANT_ACCURACY = 0.75    # participant exclusion: overall accuracy < 75 %
MAX_INVALID_SHARE = 0.25           # ... or > 25 % of presented trials not valid
MIN_TRIALS_PER_CONDITION = 10      # ... or < 10 usable trials in any condition

# --- inference ---
BOOTSTRAP_DRAWS = 1000             # participant-level (cluster) bootstrap for the RT model
DZ_BOOTSTRAP_DRAWS = 5000          # bootstrap CI for d_z
SEED = 20261108

# --- colours (fixed per condition, so a condition never changes colour between figures) ---
COLOURS = {"con": "#2a78d6", "incon": "#eb6834", "neu": "#1baf7a"}
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
