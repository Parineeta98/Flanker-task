#!/usr/bin/env python3
"""
simulate_flanker_data.py -- SIMULATED data for the Flanker task (not real participants).

Why this exists
---------------
Generates a realistic, *messy* dataset with a KNOWN ground truth, so you can
  1. test the analysis pipeline (preprocessing -> mixed model -> logistic mixed model),
  2. check parameter recovery (does the model give back the effect that was built in?),
  3. run power / sample-size simulations (import `simulate_dataset`).
It must never be reported as evidence about real people. Every file is labelled
`simulated = True` and the folder name says so.

What it mirrors from run_flanker_final.py
-----------------------------------------
* 2 targets (tri/sq) x 3 types (con/incon/neu); each cell needs 20 VALID responses
  (a wrong answer counts as valid; a timeout or a key other than a/l does not),
  so the number of presented trials varies per participant.
* trials are drawn at random from the cells that are not yet full.
* fixation 0.5 s, response window 2.5 s, break after every 60 presented trials.
* RT is measured with time.time() BEFORE the stimulus is rendered, so every RT contains
  the matplotlib render latency (constant per machine + jitter + occasional hiccups).
* timeouts / invalid keys are stored as reaction_time = -1, accuracy = -1.
* key 'a' = triangle, key 'l' = square.

Realistic features of the generative model
------------------------------------------
* ex-Gaussian RTs (right-skewed), flanker effect on both mu and tau
* correlated random intercepts / slopes per participant (slow people: bigger effects, fewer errors)
* neutral between congruent and incongruent (facilitation + interference)
* errors: more frequent on incongruent trials, mostly fast; post-error slowing
* congruency-sequence (Gratton) effect, target-repetition benefit
* practice speed-up and within-block fatigue (reset by the break)
* fast guesses / anticipations, attention lapses (very slow), stray keypresses
* machine timing error (latency, jitter, hiccups) -- affects absolute RT, not the effect
* a few "problem" participants (button masher, disengages half-way, very slow,
  noisy machine, caps-lock stretch) so exclusion rules have something to catch

Usage
-----
    python simulate_flanker_data.py                      # 30 participants -> ./simulated_data/
    python simulate_flanker_data.py --n 60 --seed 7
    python simulate_flanker_data.py --no-issues          # idealised data without problem participants

In your own code:
    from simulate_flanker_data import Params, simulate_dataset
    trials, participants = simulate_dataset(Params(), n=40, seed=1)

Requires only numpy and pandas (openpyxl optional, for the .xlsx copy).
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ("tri", "sq")
TYPES = ("con", "incon", "neu")
CORRECT_KEY = {"tri": "a", "sq": "l"}
WRONG_KEY = {"tri": "l", "sq": "a"}
STRAY_KEYS = ("s", "k", "d", "j", "space", "enter", "shift")


# --------------------------------------------------------------------------- #
# Parameters (all times in seconds). Everything here ends up in ground_truth.json
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # --- design (mirrors run_flanker_final.py) ---
    n_per_cell: int = 20
    block_size: int = 60
    response_window: float = 2.5

    # --- core RT process: ex-Gaussian for congruent trials (before measurement latency) ---
    mu_con: float = 0.440
    sigma: float = 0.045
    tau: float = 0.095
    effect_incon_mu: float = 0.036      # shift in mu, incongruent - congruent
    effect_neu_mu: float = 0.011        # shift in mu, neutral - congruent
    tau_mult_incon: float = 1.18        # interference also stretches the slow tail
    tau_mult_neu: float = 1.05
    target_effect_asym: float = 0.004   # incongruent effect: triangle +4 ms, square -4 ms
    sq_shift: float = -0.006            # square = right hand ('l'), slightly faster on average

    # --- sequence / time effects ---
    grat_con: float = 0.008             # after an incongruent trial: congruent trial slower
    grat_neu: float = 0.004
    grat_incon: float = -0.014          # ... incongruent trial faster (conflict adaptation)
    target_repeat: float = -0.007       # same target as the previous trial
    pes_mean: float = 0.045             # post-error slowing
    prac_amp: float = 0.06              # 6 % slower at the very start ...
    prac_tau: float = 25.0              # ... decaying over ~25 trials
    fat_mean: float = 0.02              # +2 % slower by the end of a 60-trial block

    # --- accuracy (logit scale) ---
    acc_con: float = 3.7                # ~97.6 % correct on congruent
    acc_neu_delta: float = -0.1
    acc_incon_pen: float = 1.3          # incongruent: much more error-prone
    k_con: float = 0.25                 # within-trial speed-accuracy coupling (slower -> more correct)
    k_incon: float = 0.70               # stronger on incongruent -> fast errors

    # --- contaminants ---
    p_fast: float = 0.010               # fast guesses / anticipations per trial (median across people)
    fast_mean: float = 0.100            # true RT before latency; can be < 0 (pressed before onset)
    fast_sd: float = 0.060
    p_lapse: float = 0.015              # attention lapses (very slow)
    lapse_median: float = 1.30
    lapse_sigma: float = 0.35
    lapse_acc: float = 0.85
    p_invalid: float = 0.004            # stray key (not a/l)
    p_click: float = 0.002              # mouse click ends the trial -> stored like a timeout
    caps_len: int = 25                  # length of a caps-lock stretch (A/L instead of a/l)

    # --- measurement (matplotlib render + event loop) ---
    latency_median: float = 0.065
    jitter_sd: float = 0.012
    hiccup_p: float = 0.008
    hiccup_lo: float = 0.050
    hiccup_hi: float = 0.250

    # --- between-participant SDs (random effects) ---
    re_sd: dict = field(default_factory=lambda: {
        "u0": 0.050,    # intercept (mu, congruent)           [s]
        "u1": 0.012,    # flanker-effect slope (mu shift)      [s]
        "u2": 0.006,    # neutral shift                        [s]
        "v_tau": 0.25,  # log tau
        "v_sigma": 0.20,  # log sigma
        "a0": 0.60,     # accuracy intercept                   [logit]
        "a1": 0.35,     # extra incongruent error penalty      [logit]
        "pf": 0.60,     # log fast-guess rate
        "pl": 0.60,     # log lapse rate
        "pes": 0.025,   # post-error slowing                   [s]
        "hand": 0.010,  # square (right hand) advantage        [s]
        "fat": 0.030,   # fatigue slope (some people speed up)
        "lat": 0.35,    # log machine latency
    })


RE_NAMES = ["u0", "u1", "u2", "v_tau", "v_sigma", "a0", "a1", "pf", "pl", "pes", "hand", "fat", "lat"]
RE_CORR = {
    ("u0", "u1"): 0.35,      # slower people show larger absolute interference
    ("u0", "v_tau"): 0.40,
    ("u0", "a0"): 0.30,      # speed-accuracy trade-off between people
    ("u0", "pf"): -0.30,     # fast guessers are faster overall
    ("u1", "a1"): 0.30,      # big RT interference goes with big error interference
    ("u1", "v_tau"): 0.25,
    ("pf", "a0"): -0.30,
    ("pl", "v_tau"): 0.30,
    ("pl", "a0"): -0.20,
}
ISSUE_KINDS = ["button_masher", "disengaged_midway", "slow_careful", "noisy_machine", "capslock_stretch"]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# --------------------------------------------------------------------------- #
# Participants
# --------------------------------------------------------------------------- #
def draw_participants(p: Params, n: int, rng: np.random.Generator, issues: bool) -> list[dict]:
    sd = np.array([p.re_sd[k] for k in RE_NAMES])
    corr = np.eye(len(RE_NAMES))
    for (a, b), r in RE_CORR.items():
        i, j = RE_NAMES.index(a), RE_NAMES.index(b)
        corr[i, j] = corr[j, i] = r
    w, v = np.linalg.eigh(corr)
    if w.min() < 1e-6:                                  # make sure it is a valid correlation matrix
        corr = (v * np.clip(w, 1e-6, None)) @ v.T
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
    cov = corr * np.outer(sd, sd)
    z_all = rng.multivariate_normal(np.zeros(len(RE_NAMES)), cov, size=n)

    parts = []
    for i in range(n):
        z = dict(zip(RE_NAMES, z_all[i]))
        parts.append({
            "participant_number": i + 1,
            "mu": max(0.30, p.mu_con + z["u0"]),
            "eff_incon": max(0.0, p.effect_incon_mu + z["u1"]),
            "eff_neu": p.effect_neu_mu + z["u2"],
            "tau": p.tau * math.exp(z["v_tau"]),
            "sigma": p.sigma * math.exp(z["v_sigma"]),
            "acc_con": p.acc_con + z["a0"],
            "acc_incon_pen": max(0.2, p.acc_incon_pen + z["a1"]),
            "p_fast": min(0.15, p.p_fast * math.exp(z["pf"])),
            "p_lapse": min(0.15, p.p_lapse * math.exp(z["pl"])),
            "pes": p.pes_mean + z["pes"],
            "sq_shift": p.sq_shift + z["hand"],
            "fatigue": p.fat_mean + z["fat"],
            "latency": p.latency_median * math.exp(z["lat"]),
            "jitter": p.jitter_sd,
            "hiccup_p": p.hiccup_p,
            "p_guess": 0.0,
            "guess_from": 1,
            "caps_start": -1,
            "issue": "none",
        })

    if issues:
        k = min(len(ISSUE_KINDS), n // 6)               # ~1 in 6 participants has some problem
        chosen = rng.choice(n, size=k, replace=False)
        for idx, kind in zip(chosen, ISSUE_KINDS[:k]):
            par = parts[int(idx)]
            par["issue"] = kind
            if kind == "button_masher":
                par["p_guess"] = 0.55
                par["eff_incon"] *= 0.2
            elif kind == "disengaged_midway":
                par["p_guess"] = 0.45
                par["guess_from"] = int(rng.integers(50, 90))
            elif kind == "slow_careful":
                par["mu"] += 0.25
                par["tau"] *= 1.4
                par["acc_con"] += 1.0
                par["pes"] = 0.10
            elif kind == "noisy_machine":
                par["latency"] = float(rng.uniform(0.15, 0.22))
                par["jitter"] = 0.030
                par["hiccup_p"] = 0.05
            elif kind == "capslock_stretch":
                par["caps_start"] = int(rng.integers(20, 80))
    return parts


# --------------------------------------------------------------------------- #
# One participant = one run of the experiment
# --------------------------------------------------------------------------- #
def simulate_participant(par: dict, p: Params, rng: np.random.Generator) -> list[dict]:
    counters = np.zeros((2, 3), dtype=int)
    tau_mult = {"con": 1.0, "neu": p.tau_mult_neu, "incon": p.tau_mult_incon}
    rows: list[dict] = []
    prev_type = prev_target = None
    prev_error = False
    idx = 0
    bs = p.block_size

    while counters.min() < p.n_per_cell and idx < 3000:
        open_cells = [(a, b) for a in range(2) for b in range(3) if counters[a, b] < p.n_per_cell]
        ti, ci = open_cells[int(rng.integers(len(open_cells)))]
        target, typ = TARGETS[ti], TYPES[ci]
        idx += 1
        pos = (idx - 1) % bs                              # position within the 60-trial block
        block = (idx - 1) // bs + 1
        f = 1.0 + p.prac_amp * math.exp(-(idx - 1) / p.prac_tau) + par["fatigue"] * pos / bs

        # ---- latent state of this trial ----
        p_guess = par["p_guess"] if idx >= par["guess_from"] else 0.0
        p_lapse = par["p_lapse"] * (1.0 + 0.5 * pos / bs)   # lapses creep up within a block
        r = rng.random()
        if r < p_guess:
            state = "disengaged_guess"
        elif r < p_guess + par["p_fast"]:
            state = "fast_guess"
        elif r < p_guess + par["p_fast"] + p_lapse:
            state = "lapse"
        else:
            state = "task"

        # ---- true RT and probability correct ----
        if state == "task":
            if typ == "con":
                mu_c, base, k = par["mu"], par["acc_con"], p.k_con
            elif typ == "neu":
                mu_c, base, k = par["mu"] + par["eff_neu"], par["acc_con"] + p.acc_neu_delta, p.k_con
            else:
                asym = p.target_effect_asym if target == "tri" else -p.target_effect_asym
                mu_c = par["mu"] + par["eff_incon"] + asym
                base, k = par["acc_con"] - par["acc_incon_pen"], p.k_incon
            if target == "sq":
                mu_c += par["sq_shift"]
            tau_c = par["tau"] * tau_mult[typ]
            exg = mu_c + par["sigma"] * rng.standard_normal() + rng.exponential(tau_c)
            rt_true = f * exg
            if prev_type == "incon":
                rt_true += {"con": p.grat_con, "neu": p.grat_neu, "incon": p.grat_incon}[typ]
            if prev_target == target:
                rt_true += p.target_repeat
            if prev_error:
                rt_true += par["pes"]
            rt_true = max(0.10, rt_true)
            z = (exg - (mu_c + tau_c)) / math.sqrt(par["sigma"] ** 2 + tau_c ** 2)
            p_correct = _sigmoid(base + k * z)
        elif state == "fast_guess":
            rt_true = rng.normal(p.fast_mean, p.fast_sd)    # may be negative = before onset
            p_correct = 0.5
        elif state == "disengaged_guess":
            rt_true = max(0.10, rng.normal(0.30, 0.08))
            p_correct = 0.5
        else:  # lapse
            rt_true = float(rng.lognormal(math.log(p.lapse_median), p.lapse_sigma))
            p_correct = p.lapse_acc

        correct = rng.random() < p_correct

        # ---- what the experiment script would record ----
        lat = par["latency"] + par["jitter"] * rng.standard_normal()
        hiccup = bool(rng.random() < par["hiccup_p"])
        if hiccup:
            lat += rng.uniform(p.hiccup_lo, p.hiccup_hi)
        rt_meas = max(0.003, rt_true + lat)

        in_caps = par["caps_start"] > 0 and par["caps_start"] <= idx < par["caps_start"] + p.caps_len
        valid = False
        if rt_true > p.response_window or rng.random() < p.p_click:
            key, rt_out, acc = "None", -1.0, -1                     # timeout (or mouse click)
        elif in_caps:
            key, rt_out, acc = CORRECT_KEY[target].upper(), -1.0, -1     # 'A' / 'L' are not valid keys
        elif rng.random() < p.p_invalid:
            key, rt_out, acc = STRAY_KEYS[int(rng.integers(len(STRAY_KEYS)))], -1.0, -1
        else:
            valid = True
            key = CORRECT_KEY[target] if correct else WRONG_KEY[target]
            rt_out, acc = round(rt_meas, 6), int(correct)
            counters[ti, ci] += 1

        rows.append({
            "participant_number": par["participant_number"],
            "trial_number": idx,
            "target": target,
            "type": typ,
            "key": key,
            "reaction_time": rt_out,
            "accuracy": acc,
            "block": block,
            "simulated": True,
            # latent truth (written to a separate file, never into the data file)
            "process_state": state,
            "hiccup": hiccup,
            "caps_window": bool(in_caps),
            "rt_true_s": round(float(rt_true), 6),
        })
        prev_type, prev_target = typ, target
        prev_error = valid and not correct
    return rows


def simulate_dataset(p: Params, n: int, seed: int, issues: bool = True):
    """Return (trials_df incl. latent columns, participants_df with each person's true parameters)."""
    rng = np.random.default_rng(seed)
    parts = draw_participants(p, n, rng, issues)
    rows: list[dict] = []
    for par in parts:
        rows += simulate_participant(par, p, rng)
    return pd.DataFrame(rows), pd.DataFrame(parts)


# --------------------------------------------------------------------------- #
# Ground truth / benchmarks
# --------------------------------------------------------------------------- #
def clean_trials(df: pd.DataFrame) -> pd.DataFrame:
    """Genuine stimulus-driven, correctly answered, artefact-free trials = the 'true' signal."""
    return df[(df.process_state == "task") & (~df.hiccup) & (df.accuracy == 1)]


def effect_summary(df: pd.DataFrame) -> dict:
    d = clean_trials(df)
    m = d.groupby(["participant_number", "type"]).reaction_time.mean().unstack()
    eff = (m["incon"] - m["con"]) * 1000
    fac = (m["neu"] - m["con"]) * 1000
    inter = (m["incon"] - m["neu"]) * 1000
    # accuracy among genuine task trials with a valid response
    v = df[(df.process_state == "task") & (df.accuracy >= 0)]
    err = (1 - v.groupby("type").accuracy.mean()).to_dict()
    return {
        "flanker_effect_ms_incon_minus_con": round(float(eff.mean()), 2),
        "sd_between_participants_of_observed_effect_ms": round(float(eff.std(ddof=1)), 2),
        "cohens_dz_of_participant_effects": round(float(eff.mean() / eff.std(ddof=1)), 2),
        "facilitation_ms_neu_minus_con": round(float(fac.mean()), 2),
        "interference_ms_incon_minus_neu": round(float(inter.mean()), 2),
        "mean_rt_ms_clean_trials": {k: round(float(v_ * 1000), 1) for k, v_ in d.groupby("type").reaction_time.mean().items()},
        "error_rate_task_trials": {k: round(float(v_), 4) for k, v_ in err.items()},
    }


def outcome_counts(df: pd.DataFrame) -> dict:
    out = {
        "rows_total": int(len(df)),
        "timeouts_or_clicks": int(((df.accuracy == -1) & (df.key == "None")).sum()),
        "invalid_keys": int(((df.accuracy == -1) & (df.key != "None")).sum()),
        "errors": int((df.accuracy == 0).sum()),
        "correct": int((df.accuracy == 1).sum()),
        "correct_but_under_150ms": int(((df.accuracy == 1) & (df.reaction_time < 0.150)).sum()),
        "by_latent_state": df.process_state.value_counts().to_dict(),
        "hiccup_trials": int(df.hiccup.sum()),
    }
    return out


def build_truth(p: Params, df: pd.DataFrame, parts: pd.DataFrame, seed: int, calibrate_n: int) -> dict:
    truth = {
        "WARNING": "SIMULATED DATA. Not real participants. For testing the analysis pipeline only.",
        "seed": seed,
        "n_participants": int(parts.shape[0]),
        "how_to_read": {
            "population_benchmark": "Large noise-free-of-problem-participants sample from the same generative model. "
                                    "Your cleaned-data estimate should land near these values.",
            "realised_sample": "The same quantities computed on THIS dataset from the latent labels "
                               "(clean trials only). Difference to population = sampling noise; "
                               "difference to your estimate = what preprocessing/contamination cost you.",
            "units": "seconds in parameters, milliseconds where the name says ms",
        },
        "parameters": asdict(p),
        "participant_issues": {
            str(int(r.participant_number)): r.issue for r in parts.itertuples() if r.issue != "none"
        },
        "realised_sample": {**effect_summary(df), "counts": outcome_counts(df)},
    }
    if calibrate_n > 0:
        big, _ = simulate_dataset(p, calibrate_n, seed + 1, issues=False)
        truth["population_benchmark"] = {**effect_summary(big), "n_calibration_participants": calibrate_n}
    return truth


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
PUBLIC_COLS = ["participant_number", "trial_number", "target", "type", "key",
               "reaction_time", "accuracy", "block", "simulated"]

README = """# SIMULATED flanker data -- not real participants

Generated by `simulate_flanker_data.py` (seed {seed}, {n} participants). Use it to test the analysis
pipeline, check parameter recovery and run power simulations. **Do not report it as real data.**

Files
- `flanker_participant_<N>.csv`  one file per participant, same columns as the experiment output
  (+ `block`, `simulated`). `key = None` and `reaction_time = -1` mean timeout; `accuracy = -1` means
  the trial did not count (timeout or invalid key). Reaction times are in seconds.
- `Combined_data_simulated.csv` / `.xlsx`  all participants stacked (what data_analysis.py loads).
- `ground_truth.json`  the generating parameters, which participants have problems, and the
  expected flanker effect (`population_benchmark`, `realised_sample`).
- `participant_truth.csv`  each participant's true parameters (to check random intercepts/slopes).
- `latent_truth_trials.csv`  per-trial hidden labels (genuine task response, fast guess, lapse,
  timing hiccup, ...). Do not use these in the analysis; use them to see which contaminated
  trials your exclusion rules caught.

Differences from the current experiment output (recommended fixes for the real script)
- `trial_number` runs 1..N continuously (the current script resets it to 0 every 60 trials) and
  `block` records the 60-trial blocks.
- The `target` column is correct (the current script appends `target` twice per trial, which
  shifts that column).
- Header has no spaces after the commas.

Regenerate: `python simulate_flanker_data.py --n {n} --seed {seed}`
"""


def write_outputs(outdir: Path, df: pd.DataFrame, parts: pd.DataFrame, truth: dict, seed: int) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    public = df[PUBLIC_COLS]
    for pid, g in public.groupby("participant_number"):
        g.to_csv(outdir / f"flanker_participant_{pid}.csv", index=False)
    public.to_csv(outdir / "Combined_data_simulated.csv", index=False)
    try:
        public.to_excel(outdir / "Combined_data_simulated.xlsx", index=False)
    except ImportError:
        print("openpyxl not installed -> skipped the .xlsx copy")
    latent = df[["participant_number", "trial_number", "process_state", "hiccup", "caps_window", "rt_true_s"]]
    latent.to_csv(outdir / "latent_truth_trials.csv", index=False)
    parts.to_csv(outdir / "participant_truth.csv", index=False, float_format="%.5f")
    (outdir / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    (outdir / "README_SIMULATED.md").write_text(README.format(seed=seed, n=parts.shape[0]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=30, help="number of simulated participants")
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent / "simulated_data")
    ap.add_argument("--no-issues", action="store_true", help="no problem participants (idealised data)")
    ap.add_argument("--calibrate", type=int, default=800, help="participants for the population benchmark (0 = skip)")
    args = ap.parse_args()

    p = Params()
    df, parts = simulate_dataset(p, args.n, args.seed, issues=not args.no_issues)
    truth = build_truth(p, df, parts, args.seed, args.calibrate)
    write_outputs(args.outdir, df, parts, truth, args.seed)
    print(f"Wrote {args.n} simulated participants ({len(df)} trials) to {args.outdir}")
    print(json.dumps({k: truth[k] for k in ("participant_issues", "realised_sample", "population_benchmark") if k in truth}, indent=2))


if __name__ == "__main__":
    main()
