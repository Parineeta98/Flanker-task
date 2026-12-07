# Flanker task: analysis plan (v3, Python only, implemented 2026-11-08)

Status: the choices in section 10 are confirmed and the plan is implemented in `analysis/` (see section 11 for
what differs from the first draft and what is not built yet).
The plan is fixed *before* the real data are analysed. Simulated data may be used to debug the
pipeline and check its properties, never to pick whichever analysis gives the nicest result.

## 1. Questions and hypotheses

| | Question | Test |
|---|---|---|
| H1 (primary) | Are people slower on incongruent than congruent trials? | RT, incon - con |
| H2 | Are they less accurate on incongruent than congruent trials? | accuracy, incon vs con |
| H3 (secondary) | Is neutral in between (facilitation con < neu, interference neu < incon)? | RT contrasts neu - con, incon - neu |
| Exploratory | Conflict adaptation (previous trial incongruent), practice/fatigue, post-error slowing | extra terms, clearly labelled exploratory |

Neutral condition must be defined in the README (flankers are short dashes, not shapes).

## 2. Data and structure

- One row per presented trial, 2 targets (tri/sq) x 3 types (con/incon/neu), 20 valid responses per cell
  (120 per participant), 0.5 s fixation, response window 2.5 s, 1 s blank, break every 60 trials.
- Columns: participant_number, trial_number, target, type, key, reaction_time (s), accuracy
  (1 / 0 / -1), block.
- accuracy = -1 and reaction_time = -1 mean the trial did not count (timeout, mouse click, or key other than a/l).
- Analysis units: RT in milliseconds. Condition is a 3-level factor, `con` = reference.

## 3. Preprocessing (in this order, counts reported at every step)

1. **Not a valid response**: drop accuracy = -1 (timeouts, stray keys). Report how many.
2. **Practice trials** are not in the file, nothing to drop.
3. **Anticipations**: drop RT < 150 ms (fixed).
4. **Errors**: dropped for the RT model only (accuracy 0). Kept for the accuracy model.
5. **Slow outliers** (RT model only). Per participant, drop RT > mean + 3 SD
   computed on the trials left after steps 1 to 4. Sensitivity: fixed cutoff 1500 ms.
   Note 3 SD on right-skewed RT trims asymmetrically and a participant with a few huge lapses
   inflates their own SD; that is why the fixed cutoff is the sensitivity check.
6. **Participant exclusion** (pre-set): overall accuracy < 75 % (the same criterion as the practice
   gate), or more than 25 % of presented trials not valid, or fewer than 10 usable trials in any
   condition after steps 1 to 5. Report who and why. Do not exclude anyone for "weird" results.

Reporting table (one row per step): rows in, rows out, % of presented trials, participants affected.

## 4. Models

### 4.1 Primary: RT (H1, H3)

Python, `statsmodels` MixedLM (equivalent to the lme4 formula `rt_ms ~ condition + (1 + condition | participant)`):

    smf.mixedlm("rt_ms ~ C(condition, Treatment('con'))", data, groups="participant",
                re_formula="~ C(condition, Treatment('con'))")

An R / lme4 version can be added later as an optional cross-check; it is not part of this plan.

- Fixed effect of interest: incon - con (the flanker effect). Other contrasts (neu - con,
  incon - neu) via linear combinations of the coefficients on the fitted model.
- Random effects: intercept and condition slopes per participant. `target` is not in the primary model
  (the `target` column of files from the current experiment script is shifted by the double append, so it
  cannot be trusted); it can go into the exploratory models once the script is fixed.
- **Convergence / singular fit fallback order (decided in advance):**
  (1 + condition | participant) -> (1 + condition || participant) (uncorrelated) -> (1 | participant) only.
  Report which one was used and why. Never drop the random intercept.
  In statsmodels: fit with `lbfgs`, then `powell` if needed; treat a non-converged fit or a variance estimated at
  the boundary (about 0) as a singular fit.
- **Scale**: primary on raw ms (the effect is directly interpretable). RT is right-skewed,
  so sensitivity analyses: (a) log(RT), effect reported as a percentage; (b) Gamma GEE with identity
  link, clustered on participant (statsmodels has no Gamma mixed model). Check residual / QQ plots and say what they show.
- Inference: statsmodels gives Wald z tests and Wald CIs, which are slightly optimistic with about 30 participants.
  Check the key contrast with a participant-level (cluster) bootstrap: resample participants with replacement,
  refit, 1000 draws, percentile CI.

### 4.2 Accuracy (H2)

statsmodels has no standard maximum-likelihood logistic mixed model, so two models are fitted and labelled as such:

- **Primary: `BinomialBayesMixedGLM`**, random intercept + condition slope per participant (variance components).
  Variational-Bayes approximation: report posterior mean +/- SD and a 95 % credible interval.
- **Cross-check: `GEE`** (binomial, exchangeable, clustered on participant): population-averaged odds ratio with
  robust SEs and 95 % CI. It answers a slightly different question (population-average, not participant-specific),
  so say so when comparing the two.

- Data: valid responses with RT >= 150 ms, no upper trimming, errors kept.
- Congruent error rates are low (about 2 to 3 %), so the random slope may be singular or separate;
  same fallback order as 4.1.
- Report the odds ratio (incon vs con) with its 95 % interval from both models and the estimated error rate per condition.

### 4.3 Exploratory (clearly labelled)

Add centred trial number, block, previous-trial congruency x current congruency (conflict adaptation),
previous-trial error (post-error slowing), target. Report as exploratory, no hypothesis claims.

## 5. Effect size and confidence interval (not only the plot)

Report for the flanker effect (incon - con):
- Raw effect in ms with 95 % CI (4.1).
- **Standardised** effect, with the definition stated in the report: d_z from
  participant-level difference scores (mean difference / SD of the differences, with CI), plus a
  model-based d (fixed effect / the SD of a single RT implied by the model's variance components, averaged
  over the two conditions; in the spirit of Westfall et al. 2014 and Brysbaert & Stevens 2018). This is NOT a
  check on d_z: d_z divides by the SD of participants' effects, the model-based d by trial-level SD, so it is
  much smaller. Report both and say which is which.
- Percentage effect from the log-RT model.
- Caveat to write down: within-participant d_z is much larger than between-group d and cannot be compared with it.

## 6. Validation on simulated data

Tools: `simulate_flanker_data.py`, `ground_truth.json`, `participant_truth.csv`, `latent_truth_trials.csv`.
Simulated results are labelled as such everywhere and are never reported as findings.

1. **Pipeline test**: runs end to end on `Combined_data_simulated.csv` with no hard-coded paths.
2. **Parameter recovery**: ~200 simulated datasets (different seeds). Check bias of the flanker effect against
   `population_benchmark`, 95 % CI coverage (should be about 95 %), and how often the model is singular.
3. **Exclusion check**: compare the dropped trials with the latent labels. What share of fast guesses, lapses and
   timing hiccups survive? How many genuine trials are lost? Which of the five problem participants does the
   participant-level rule catch (expect: the button-masher, not necessarily the others)?
4. **Sensitivity**: effect and CI with 3 SD vs fixed cutoff, with vs without problem participants, raw vs log RT.
5. **Precision / sample size**: simulate N = 10, 20, 30, 50 participants; plot CI width and how often the
   interval excludes 0. Use for the README sample-size statement.
6. Limits: simulated results depend on the assumed parameters (effect size, noise, problem rate).
   Check them against the real pilot data as soon as it exists.

## 7. Measurement limits to state in the README

- The task uses matplotlib + PyQt5, not a timing-precise toolbox (PsychoPy, jsPsych).
- RT is measured with `time.time()` before the stimulus is drawn, so it includes render delay, event-loop
  latency and jitter (tens of ms, differs by machine). That offset is roughly constant within a machine, so it
  largely cancels in the congruency *difference* but inflates absolute RT and makes the 150 ms cutoff approximate.
- Report: PC, OS, display refresh rate, matplotlib / Python versions. Optional: a photodiode or keyboard-latency check.
- Say this plainly and give the reason matplotlib was used (simplicity, no extra dependencies).

## 8. Outputs

- Exclusion flow table, descriptives table (mean, SD, accuracy per condition), model tables.
- Figures: individual participant means per condition (lines/points) with model estimates and 95 % CI;
  RT density by condition; optional delta plot.
- Effect table: b (ms), SE, 95 % CI, d_z, model-based d, p.
- Short methods paragraph with every number in sections 3 to 5 filled in.

## 9. Files and order of work

Planned layout (relative paths only, constants in one config block):

    Flanker_Task/
      analysis/
        config.py                     cutoffs, paths, condition coding
        pipeline.py, common.py        shared functions (preprocess, models, effect sizes)
        01_preprocess.py              -> cleaned data + exclusion table
        02_models.py                  -> RT model, accuracy models, contrasts, bootstrap
        03_effect_size.py             -> d_z, model-based d, CIs
        04_figures.py
        05_simulation_checks.py       -> items 2 to 5 in section 6
        run_all.py, requirements.txt
      results/
      simulated_data/                 (SIMULATED, labelled)
      README.md

Order: 01 -> 02 -> 03 -> 04 on simulated data; 05; then the experiment fixes (save after each trial / continuous
trial_number / clean CSV header, README, license); collect real data; run the frozen pipeline once on real data.

## 10. Open decisions (defaults in brackets)

All confirmed on 2026-11-08:
1. Language: Python (statsmodels) for everything; R / lme4 optional later.
2. Upper RT bound: per-participant mean + 3 SD, fixed 1500 ms as sensitivity.
3. Primary RT scale: raw ms, log RT as sensitivity.
4. Standardised effect: d_z as primary, model-based d reported alongside (a different quantity).
5. Participant exclusion thresholds in section 3.6 as written.
6. Real sample size: 18 participants (files 1-16 from 2023, 17-18 from 2026-11-10; files 17 and 18 say participant
   1 and 2 inside, the loader uses the number in the file name). Nobody excluded.

## 11. Implementation notes (differences from the first draft)

- Gamma GLMM -> Gamma GEE (section 4.1), because statsmodels has no Gamma mixed model.
- Bootstrap: each draw refits the selected model; only the point estimate is kept, so a draw is accepted if
  the optimiser converged even when statsmodels warns that the Hessian is not positive definite (that
  warning concerns standard errors). The number of failed draws is reported.
- A fit with undefined standard errors counts as a failed fit and moves down the fallback order.
- Accuracy models code the outcome as `correct`; odds ratios below 1 mean more errors. The odds of an error are
  also reported (1 / OR).
- NOT built yet: the exploratory models in section 4.3 (conflict adaptation, post-error slowing, trial number,
  block). They need the fixed experiment output (continuous trial numbers, correct `target` column).
- Section 6, items 1 to 5 are implemented in `05_simulation_checks.py`.

## 12. Additions on 2026-12-07

- **Split-half reliability** of the flanker effect, `analysis/06_reliability.py` (in `run_all.py`). Uses the RT-model
  trials. 5000 random within-condition splits, Spearman-Brown corrected: report the mean and the 2.5-97.5 % range of
  the splits (split dependence, not a sampling CI). Also an odd/even split, a participant bootstrap 95 % CI, and the
  same numbers for mean congruent RT as a comparison (Parsons et al., 2019; Hedge et al., 2018).
  Simulated data (N = 29): flanker effect 0.27 vs mean congruent RT 0.95. This is the expected low reliability of a
  difference score.
- **Experiment script fixed**:
  - `target` is appended once per trial.
  - `trial_number` is continuous and a `block` column is added.
  - One row is appended and flushed to disk after every trial, in `data/`, without overwriting existing files.
  - RT uses `time.perf_counter()`, and the clock starts after the draw call.
  - `type` is renamed to `condition` in the code (the CSV column is still `type`), and typos are fixed.
  - The exploratory models in 4.3 can use new data.
- The analysis reads the `data/` folder directly (`--data data`).
- **Top-level README** written: how to run, dependencies, trial structure and timings, timing limits of matplotlib,
  sample size, license.
- **Real data (N = 18) run on 2026-12-07** from `D:\Flanker_task\Flanker-task\data`, results in `results/real/`.
  Flanker effect 19.4 ms [6.0, 32.8] (bootstrap [5.6, 31.8]), d_z 0.67 [0.22, 1.41], neutral - congruent -4.5 ms
  [-18.5, 9.6], accuracy OR 0.72 [0.52, 1.01]. Split-half reliability of the flanker effect -0.03 (split range
  [-1.05, 0.60]) vs 0.92 for mean congruent RT. The bootstrap ran as 4 chunks of 250 draws (seeds SEED+0..3).
- The original ANOVA script moved to `legacy/`.
