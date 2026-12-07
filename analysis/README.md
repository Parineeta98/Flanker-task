# Analysis (Python)

Implements `../ANALYSIS_PLAN.md`: preprocessing with exclusion counts, a mixed-effects model for reaction time,
logistic models for accuracy, the flanker effect with effect sizes and confidence intervals, figures, and checks on
simulated data.

## Setup

    pip install -r analysis/requirements.txt        # Python 3.10+

## Run

    python analysis/run_all.py                                       # simulated data (default)
    python analysis/run_all.py --data path/to/Combined_data.xlsx --label real --jobs 4
    python analysis/run_all.py --with-simulation-checks              # also 05 (a few minutes)

or one step at a time: `01_preprocess.py`, `02_models.py`, `03_effect_size.py`, `04_figures.py`,
`05_simulation_checks.py`, `06_reliability.py` (split-half reliability of the flanker effect). Every script takes `--data` and `--label`; results go to `results/<label>/`
(`results/simulated/` for the simulated file). Paths are relative to the project folder, nothing is hard-coded.

## Input format

One row per presented trial with the columns `participant_number, trial_number, type (con/neu/incon), key,
reaction_time (seconds), accuracy (1 / 0 / -1)`. `accuracy = -1` marks a trial that did not count.
CSV or XLSX; spaces in the header are stripped.

## Settings

All cutoffs (150 ms, mean + 3 SD, 1500 ms, exclusion thresholds, bootstrap draws, seed) are in `config.py`.

## Simulated data

`../simulated_data/` and everything under `results/simulated/` come from `simulate_flanker_data.py`.
They test the pipeline and are never findings about real participants.
