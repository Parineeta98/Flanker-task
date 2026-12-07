# Flanker task (Python): experiment and mixed-effects analysis

An Eriksen-style flanker task built in Python (matplotlib + PyQt5), plus an analysis pipeline that models
reaction time and accuracy with mixed-effects models. The analysis also reports the flanker effect with effect sizes and
confidence intervals, and the split-half reliability of the effect.

## Background

The flanker task is an inhibition control task developed by Eriksen & Eriksen (1974). It measures
the ability to selectively attend to and respond to relevant stimuli while inhibiting responding to
irrelevant/distracting stimuli (Eriksen & Eriksen, 1974). In the task, the target is
flanked/surrounded by distractor/non-target stimulus in either the same direction (congruent) or
opposite direction of the target (incongruent) or to neither (neutral) direction. The position of the
target is in the center of the stimulus. The rationale behind the task is that incongruent trials
require inhibitory control requiring the participants to adjust their response when the target
and/or flankers suddenly change direction. The task’s goal is to measure/observe this inhibition
control (Geest & Engelbregt, 2022). For the flanking effect to occur, the participants must fixate
their gaze on the center of a screen (indicated by a fixation point). Then they are asked to press
the indicated keys according to the target’s direction. The hypothesis is that when we need to
respond to a stimulus that is surrounded by distractors, the distractors will affect our response. In
other words, our responses for the target surrounded by irrelevant stimuli would be slower
compared to relevant or no distractors. The flanker effect allows the study of the interference
effect from irrelevant stimuli. Classic flanker tasks test the effect either using arrow shapes or
letters. However, the present experiment aims to test the same using different shapes (squares
and triangles).
There are three types of stimuli/flanker types (Eriksen & Eriksen, 1974). For the present
experiment, the presentation of the triangle is to be indicated by pressing the ‘A’ key, and the
presentation of squares is to be indicated by pressing the ‘L’ key:
1. Congruent: In this type, the stimulus is surrounded by the same shape or same direction
i.e. the non-target and target stimuli are the same. (for the presented example, pressing
‘A’ would be the correct response)
2. Incongruent: In this type, the stimulus is surrounded by different shapes or opposite
directions i.e. the non-target and target stimuli are different.(for the presented example,
pressing ‘L’ would be the correct response)
3. Neutral: In this type, the stimulus has neither the same shape or direction of the target
stimulus. (for the presented example, pressing ‘A’ would be the correct response)

## Sample size and results

> **Sample size: N = 18 participants** (16 tested in December 2023, 2 in November 2026; 2,165 trials; nobody
> excluded). Results are in `results/real/`. Everything under `simulated_data/` and `results/simulated/` is
> **simulated** and only tests the pipeline.

### Main results (N = 18)

| | Estimate | 95 % CI |
|---|---|---|
| Flanker effect (incongruent - congruent), mixed model | 19.4 ms | [6.0, 32.8] Wald; [5.6, 31.8] participant bootstrap |
| Cohen's d_z | 0.67 | [0.22, 1.41] |
| Percent slowing (log-RT model) | 3.6 % | [1.4, 5.9] |
| Neutral - congruent | -4.5 ms | [-18.5, 9.6] |
| Accuracy, odds of a correct answer incon vs con (Bayesian logistic mixed model) | OR 0.72 | [0.52, 1.01] |
| Split-half reliability of the flanker effect (Spearman-Brown) | -0.03 | split range [-1.05, 0.60] |
| Split-half reliability of mean congruent RT (comparison) | 0.92 | split range [0.85, 0.97] |

Participants were reliably slower on incongruent trials. Neutral trials did not differ from congruent ones, so
the effect is interference from incongruent flankers rather than facilitation. Errors went up slightly on
incongruent trials (3 % vs 4 %), but that interval includes no effect. The flanker effect is robust **at the group
level**, but its split-half reliability is about zero. With ~35 trials per condition, the task does not rank
*individuals* by their flanker effect, even though it ranks them well by overall speed. That is the "reliability
paradox" (Hedge et al., 2018). Individual differences would need many more trials per person.

## Folder layout

    run_flanker_final.py      the experiment (start here)
    flanker.py                draws the fixation cross and the flanker stimuli
    plot1.py                  example figure of one stimulus (triangle target, square flankers)
    interactive_figure.py     matplotlib window and keyboard handling (third-party course helper, see License)
    data/                     created by the experiment: one CSV per participant
    analysis/                 preprocessing, models, effect sizes, figures, reliability (see analysis/README.md)
    ANALYSIS_PLAN.md          the analysis plan, fixed before the real data were analysed
    simulate_flanker_data.py  generates simulated data to test the analysis
    simulated_data/           SIMULATED data (not real participants)
    results/<label>/          analysis output (results/simulated/ = pipeline checks only)
    legacy/                   the first (2023) analysis: a one-way ANOVA, replaced by analysis/

## Running the experiment

Python 3.10+ on Windows, macOS or Linux.

    pip install numpy matplotlib PyQt5
    python run_flanker_final.py

A dialog asks for the participant number. The task then opens full screen. Data are written to
`data/flanker_participant_<number>.csv` **after every trial**, so a crash loses at most the current trial.
If a file for that participant number already exists, a new file with a timestamp is created instead of
overwriting it. The analysis reads every `flanker_participant_*.csv` in `data/`, so after a restarted session
keep only the file you want to analyse in that folder. When reading a folder, the participant number is taken from the
file name (with a warning if it differs from the number inside the file), so a file renamed after a typo in the
start dialog is counted correctly.

## Task

The participant fixates the centre of the screen and identifies the shape in the middle of a row of seven shapes.
Press **A** for a triangle and **L** for a square.

| Condition | Flankers (3 on each side of the target) | Example (target = triangle) |
|---|---|---|
| Congruent (`con`) | same shape as the target | ▲▲▲▲▲▲▲ |
| Incongruent (`incon`) | the other response shape | ■■■▲■■■ |
| Neutral (`neu`) | short horizontal dashes, which are linked to neither response key | ‒‒‒▲‒‒‒ |

Shapes are filled black matplotlib markers (`^`, `s`, `_`; marker size 28) on a white background, centred, equally
spaced. The visual angle depends on the screen. Participants sit at arm's length, but distance is not fixed.

### Trial structure and timing (nominal)

| Event | Duration |
|---|---|
| Fixation cross (filled plus sign) | 0.5 s |
| Flanker display | until response, max 2.5 s |
| Blank screen | 1.0 s |

### Session structure

1. **Instructions**, then **practice**: 12 trials (each target x condition combination twice, random order).
   To pass, at least 9 of 12 must be correct (75 %). Otherwise the instructions are shown again and practice repeats.
2. **Main task**: 2 targets x 3 conditions = 6 cells. Trials are drawn at random until **every cell has 20 valid
   responses** (an A or L press within 2.5 s, correct or not), i.e. **120 valid trials** per participant.
   Timeouts, mouse clicks and other keys are recorded as invalid (`accuracy = -1`, `reaction_time = -1`) and do not
   count toward the 20, so a participant sees 120 or more trials.
3. A **self-paced break every 60 presented trials** (each break starts a new `block`).
4. The main task takes roughly 5 to 10 minutes, depending on response speed and break length.

### Output columns

| Column | Meaning |
|---|---|
| `participant_number` | from the start dialog |
| `trial_number` | 1, 2, 3, ... across the whole session (does not restart after breaks) |
| `block` | 1 before the first break, 2 after it, ... |
| `target` | `tri` or `sq` |
| `type` | condition: `con`, `incon`, `neu` |
| `key` | key pressed (empty = no response) |
| `reaction_time` | seconds; `-1` = invalid trial |
| `accuracy` | `1` correct, `0` wrong key (A/L), `-1` invalid trial |

**Data collected with the 2023 version of the script** differ in three ways. `trial_number` restarts after each
break. There is no `block` column. The `target` column is misaligned, because `target` was appended twice per trial.
Don't analyse `target` in those files. Condition, key, RT and accuracy are unaffected.

## Timing: what this setup can and cannot do

This task uses **matplotlib for display, not a timing-precise experiment toolbox** (PsychoPy, jsPsych,
Psychtoolbox). It was written for a Python programming course, where the goal was to build the task logic from
scratch with general-purpose libraries. Those libraries are not designed for millisecond stimulus timing.

How RT is measured: `flanker.py` draws the stimulus and `interactive_figure.draw()` asks the GUI to render it. The
clock (`time.perf_counter()`) then starts and `plt.waitforbuttonpress()` waits for a key. RT is the time until that
call returns. (The 2023 version started the clock *before* the draw call, with `time.time()`.)

Limits:

- **Stimulus onset is not synchronised with the screen refresh.** matplotlib has no "flip" locked to the monitor's
  vertical refresh. The stimulus appears at the next refresh after the GUI and OS compositor have processed the
  draw. So there is an unknown delay between starting the clock and the pixels changing: at least part of one frame
  (up to 16.7 ms at 60 Hz) plus rendering and compositor latency. It is not measured for this setup.
- **Keyboard and event-loop latency.** A key press reaches the program through the USB keyboard (polling, typically
  several ms, more on some keyboards), the OS and the Qt event loop. The timestamp is taken when Python regains
  control, not when the key went down.
- **Durations are approximate.** The 0.5 s fixation and 1 s blank use `plt.pause()`, so their real length depends
  on the event loop and the refresh. Expect deviations of a frame or more.
- **Hardware and OS dependence.** The delays differ between computers, monitors, keyboards and operating systems.
  They can also vary from trial to trial (jitter).

What this means for the results:

- **Absolute RTs are inflated by an unknown, roughly constant amount** (likely tens of ms). Don't compare them
  directly with RTs from other studies. The 150 ms anticipation cutoff is approximate for the same reason.
- **The flanker effect (incongruent minus congruent) is much less affected.** Conditions are randomly interleaved
  on the same machine, so a constant delay cancels in the difference. Jitter does not cancel. It adds noise,
  which widens confidence intervals and lowers reliability, but it does not bias the effect. Unlike the stimulus
  onset, the jitter is not expected to depend on condition.
- To report alongside results: OS, monitor refresh rate, keyboard, Python and matplotlib versions, and whether all
  participants used the same computer.

How to verify or improve it:

1. **Measure it.** A photodiode on the screen plus a key-press robot or button box (e.g. a Black Box ToolKit)
   gives the real display and response latency of this setup.
2. **Port to PsychoPy** (planned). `win.flip()` is locked to the refresh. The RT clock can be reset on the exact
   flip (`win.callOnFlip(kb.clock.reset)`), and `psychopy.hardware.keyboard` (Psychtoolbox backend) timestamps key
   presses when they happen, not when the code polls. Durations can be set in frames. The trial logic, conditions
   and output format would stay the same, so the analysis would not change.

## Analysis

    pip install -r analysis/requirements.txt
    python analysis/run_all.py --data data --label real        # real data: the data/ folder, or one combined .csv/.xlsx
    python analysis/run_all.py                                                 # simulated data (default)

`--data` takes the `data/` folder (all `flanker_participant_*.csv` files) or a single combined file. Data files are found by relative paths, so the pipeline runs on any computer. Steps (details in `analysis/README.md`
and `ANALYSIS_PLAN.md`):

1. **Preprocessing.** Remove invalid trials, anticipations (< 150 ms), errors (RT model only) and slow outliers (per
   participant mean + 3 SD; a fixed 1500 ms cutoff as sensitivity check). Apply pre-set participant exclusions. Every
   step is counted in `exclusion_flow.csv`.
2. **RT: linear mixed-effects model.** `rt_ms ~ condition + (1 + condition | participant)` (statsmodels MixedLM),
   with a pre-set fallback order if the model fails to converge or the fit is singular. The flanker effect gets a
   Wald CI and a participant-level (cluster) bootstrap CI. Sensitivity checks: log RT and a Gamma GEE.
3. **Accuracy: logistic mixed model.** Bayesian binomial mixed GLM with a random intercept and a condition slope per
   participant, plus a GEE cross-check. Reported as odds ratios.
4. **Effect size.** Flanker effect in ms with a 95 % CI, Cohen's d_z with a bootstrap CI, a model-based d, and the
   percentage slowing from the log-RT model.
5. **Split-half reliability** of the flanker effect (`06_reliability.py`). 5000 random within-condition splits with
   the Spearman-Brown correction, plus an odd/even split and a participant bootstrap CI. Mean congruent RT is
   included for comparison. Difference scores such as the flanker effect are typically much less reliable than mean
   RT (Hedge, Powell & Sumner, 2018). The group-level effect can be robust while individual effects are still noisy.
6. **Simulation checks** (`05_simulation_checks.py`). Parameter recovery, a check of the exclusion rules against
   known contaminated trials, and precision at N = 10, 20, 30, 50. On simulated data with a ~49 ms effect, the 95 %
   CI is about ±22 ms at N = 10 and ±12 ms at N = 30. The Wald CI covered the true value in only 82-88 % of datasets,
   which is why the cluster bootstrap CI is also reported.

Why a mixed model and not the original ANOVA (`legacy/`): each participant contributes about 120 trials. A one-way
ANOVA on trials treats those as independent observations, which overstates the evidence. It also ignores that
participants differ in overall speed and in the size of their flanker effect. The mixed model estimates both as
random effects.

## References

- Eriksen, B. A., & Eriksen, C. W. (1974). Effects of noise letters upon the identification of a target letter in a nonsearch task. *Perception & Psychophysics, 16*, 143-149.
- Hedge, C., Powell, G., & Sumner, P. (2018). The reliability paradox. *Behavior Research Methods, 50*, 1166-1186.
- Parsons, S., Kruijt, A.-W., & Fox, E. (2019). Psychological science needs a standard practice of reporting the reliability of cognitive-behavioral measurements. *Advances in Methods and Practices in Psychological Science, 2*, 378-395.

## License

MIT License, see `LICENSE`. This covers the code in this repository except `interactive_figure.py`, which was
written by Teun Mathijssen (https://github.com/teuncm) as course material and keeps its author's terms.
