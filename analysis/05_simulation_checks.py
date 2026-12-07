"""
05_simulation_checks.py -- plan section 6: what does the pipeline do on data with a KNOWN truth?

    python analysis/05_simulation_checks.py [--reps 200] [--precision-reps 50] [--jobs 2] [--sections ABCDE]

Needs ../simulate_flanker_data.py and simulated_data/ground_truth.json (made by that script).
All output is SIMULATED and goes to results/simulated/05_simulation_checks/.

  A  exclusion check      dropped/kept trials of the main simulated dataset vs the hidden labels
  B  sensitivity          effect + CI under alternative preprocessing choices
  C  parameter recovery   `reps` fresh datasets (N = 30): bias, RMSE, CI coverage, singular fits
                          - with and without problem participants
  D  precision            CI width and power at N = 10, 20, 30, 50
  E  attenuation          where does the gap to the benchmark come from? (oracle vs no trimming vs fixed vs 3 SD)
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import common
import config as cfg
import pipeline as pl

sys.path.insert(0, str(cfg.ROOT))
from simulate_flanker_data import Params, simulate_dataset   # noqa: E402

PUBLIC = ["participant_number", "trial_number", "target", "type", "key", "reaction_time", "accuracy"]


def _extra(ap):
    ap.add_argument("--reps", type=int, default=200, help="datasets for the recovery check (per scenario)")
    ap.add_argument("--precision-reps", type=int, default=50, help="datasets per sample size for check D")
    ap.add_argument("--skip-precision", action="store_true", help="skip check D (precision by sample size)")
    ap.add_argument("--decomp-reps", type=int, default=100, help="datasets for check E")
    ap.add_argument("--sections", default="ABCDE", help="'ABCDE' (all, default) or 'E' (only the attenuation check)")


def one_dataset(task):
    """Simulate one dataset, run the frozen pipeline, return the incon - con estimate."""
    n, seed, issues = task
    trials, _ = simulate_dataset(Params(), n=n, seed=seed, issues=issues)
    df = trials[PUBLIC].copy()
    df["condition"] = df["type"]
    df["rt_ms"] = df["reaction_time"] * 1000
    prep = pl.preprocess(df, upper="3sd")
    fit = pl.fit_rt_model(prep["rt_data"])
    r = pl.wald_contrasts(fit["res"]).set_index("contrast").loc["incon - con"]
    return {"n": n, "seed": seed, "issues": issues, "estimate": r.estimate, "se": r.se, "ci_low": r.ci_low,
            "ci_high": r.ci_high, "spec_index": fit["spec_index"],
            "n_excluded_participants": int(prep["participants"]["excluded"].sum())}


def decomp_one(seed):
    """Check E: the same dataset analysed with four preprocessing variants (no problem participants)."""
    trials, _ = simulate_dataset(Params(), n=30, seed=seed, issues=False)
    df = trials[PUBLIC].copy()
    df["condition"] = df["type"]
    df["rt_ms"] = df["reaction_time"] * 1000
    genuine = trials[(trials.process_state == "task") & (~trials.hiccup) & (trials.accuracy == 1)].copy()
    genuine["condition"] = genuine["type"]
    genuine["rt_ms"] = genuine["reaction_time"] * 1000
    main = pl.preprocess(df, upper="3sd", exclude_participants=False)
    t = main["trials"]
    variants = {
        "oracle: genuine correct trials (needs hidden labels)": genuine,
        "no upper trimming (only the 150 ms rule, correct trials)": t[t.status.isin(["kept", "slow_outlier"])],
        "fixed 1500 ms": pl.preprocess(df, upper="fixed", exclude_participants=False)["rt_data"],
        "mean + 3 SD (main)": main["rt_data"],
    }
    rows = []
    for name, data in variants.items():
        fit = pl.fit_rt_model(data)
        r = pl.wald_contrasts(fit["res"]).set_index("contrast").loc["incon - con"]
        rows.append({"variant": name, "seed": seed, "estimate": r.estimate, "se": r.se, "ci_low": r.ci_low, "ci_high": r.ci_high})
    return rows


def check_E(args, out, truth):
    t0 = time.time()
    rows = [r for rr in pl.parallel_map(decomp_one, [300000 + i for i in range(args.decomp_reps)], jobs=args.jobs) for r in rr]
    e = pd.DataFrame(rows)
    e["covers_truth"] = (e.ci_low <= truth) & (truth <= e.ci_high)
    e["ci_width"] = e.ci_high - e.ci_low
    summ = e.groupby("variant", sort=False).agg(datasets=("estimate", "size"), mean_estimate_ms=("estimate", "mean"),
                                                sd_of_estimates_ms=("estimate", "std"), ci_coverage=("covers_truth", "mean"),
                                                mean_ci_width_ms=("ci_width", "mean")).reset_index()
    summ.insert(1, "truth_ms", truth)
    summ.to_csv(out / "E_attenuation.csv", index=False)
    print(f"\nE. Where does the gap to the benchmark come from? N = 30, no problem participants, "
          f"{args.decomp_reps} datasets ({time.time() - t0:.0f} s):")
    print(summ.round(2).to_string(index=False))


def summarise_recovery(d: pd.DataFrame, truth: float) -> dict:
    d = d[np.isfinite(d.se)]                     # a few fits can have undefined SEs; they are counted separately
    return {"n_datasets": len(d), "mean_estimate_ms": d.estimate.mean(), "truth_ms": truth,
            "bias_ms": d.estimate.mean() - truth, "rmse_ms": float(np.sqrt(((d.estimate - truth) ** 2).mean())),
            "ci_coverage_of_truth": float(((d.ci_low <= truth) & (truth <= d.ci_high)).mean()),
            "mean_ci_width_ms": float((d.ci_high - d.ci_low).mean()),
            "share_not_full_random_slopes": float((d.spec_index > 0).mean()),
            "mean_participants_excluded": d.n_excluded_participants.mean()}


def main():
    args = common.parse_args(__doc__, _extra)
    df, label, _ = common.setup(args)
    if label != "simulated":
        sys.exit("05_simulation_checks only makes sense with the simulated data (--data simulated_data/...).")
    out = cfg.RESULTS / "simulated" / "05_simulation_checks"
    out.mkdir(parents=True, exist_ok=True)
    truth_json = json.loads((cfg.ROOT / "simulated_data" / "ground_truth.json").read_text())
    truth = truth_json["population_benchmark"]["flanker_effect_ms_incon_minus_con"]
    print(f"Population benchmark (clean trials): {truth:.1f} ms")

    if args.sections.upper() == "E":
        check_E(args, out, truth)
        return
    prep = pl.preprocess(df, upper="3sd")
    lat = pd.read_csv(cfg.ROOT / "simulated_data" / "latent_truth_trials.csv")
    t = prep["trials"].merge(lat, on=["participant_number", "trial_number"], how="left")
    issues = truth_json["participant_issues"]
    t["genuine"] = (t.process_state == "task") & (~t.hiccup)
    t["in_rt_model"] = t.status == "kept"
    rows = []
    for name, mask in (
        ("fast guesses", t.process_state == "fast_guess"),
        ("attention lapses", t.process_state == "lapse"),
        ("disengaged guessing", t.process_state == "disengaged_guess"),
        ("timing hiccups (+50 to 250 ms)", t.hiccup & (t.process_state == "task")),
        ("genuine task trials (all)", t.genuine),
        ("genuine task trials, correct", t.genuine & (t.accuracy == 1)),
    ):
        sub = t[mask]
        valid_correct = sub[(sub.accuracy == 1)]
        rows.append({"trial type": name, "n_trials": len(sub),
                     "share_in_RT_model": round(float(sub.in_rt_model.mean()), 3) if len(sub) else np.nan,
                     "n_correct": len(valid_correct),
                     "share_of_correct_kept": round(float(valid_correct.in_rt_model.mean()), 3) if len(valid_correct) else np.nan})
    excl = pd.DataFrame(rows)
    excl.to_csv(out / "A_exclusion_vs_hidden_labels.csv", index=False)
    kept = t[t.in_rt_model]
    contam = float((~kept.genuine).mean())
    print("\nA. Which trials survive? (share_of_correct_kept = among CORRECT responses, since errors are dropped for the RT model anyway)")
    print(excl.to_string(index=False))
    print(f"   Contaminated trials as a share of the RT-model data: {contam:.1%}")
    issues = truth_json["participant_issues"]
    pp = prep["participants"]
    pi = pd.DataFrame([{"participant": int(k), "problem": v, "excluded_by_rule": bool(pp.loc[int(k), "excluded"]),
                        "reason": pp.loc[int(k), "exclusion_reason"], "accuracy": pp.loc[int(k), "accuracy_valid"]}
                       for k, v in issues.items()])
    pi.to_csv(out / "A_problem_participants_caught.csv", index=False)
    print("\n   Problem participants and whether the exclusion rule caught them:")
    print(pi.to_string(index=False))

    # ---------------- B: sensitivity to preprocessing ----------------
    sens = []
    for name, up, ex in (("main: mean + 3 SD, rule-based exclusions", "3sd", True),
                         ("fixed 1500 ms upper bound", "fixed", True),
                         ("no participant exclusions", "3sd", False),
                         ("fixed 1500 ms and no participant exclusions", "fixed", False)):
        p2 = pl.preprocess(df, upper=up, exclude_participants=ex)
        f2 = pl.fit_rt_model(p2["rt_data"])
        r = pl.wald_contrasts(f2["res"]).set_index("contrast").loc["incon - con"]
        sens.append({"analysis": name, "n_trials": len(p2["rt_data"]), "estimate_ms": r.estimate,
                     "ci_low": r.ci_low, "ci_high": r.ci_high, "model": pl.SPECS[f2["spec_index"]]["name"]})
    # oracle: only genuine, correct trials (what perfect preprocessing would leave)
    clean = t[(t.genuine) & (t.accuracy == 1)].copy()
    clean["condition"] = clean["type"]
    clean["rt_ms"] = clean["reaction_time"] * 1000
    fo = pl.fit_rt_model(clean)
    r = pl.wald_contrasts(fo["res"]).set_index("contrast").loc["incon - con"]
    sens.append({"analysis": "ORACLE: genuine correct trials only (needs hidden labels)", "n_trials": len(clean),
                 "estimate_ms": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                 "model": pl.SPECS[fo["spec_index"]]["name"]})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(out / "B_sensitivity.csv", index=False)
    print(f"\nB. Sensitivity of the flanker effect (benchmark {truth:.1f} ms):")
    print(sens_df.round(1).to_string(index=False))

    # ---------------- C: parameter recovery ----------------
    t0 = time.time()
    tasks = [(30, 100000 + i, issues_on) for issues_on in (True, False) for i in range(args.reps)]
    res = pd.DataFrame(pl.parallel_map(one_dataset, tasks, jobs=args.jobs))
    res.to_csv(out / "C_recovery_datasets.csv", index=False)
    summ = pd.DataFrame([{"scenario": "with problem participants" if k else "no problem participants",
                          **summarise_recovery(g, truth)} for k, g in res.groupby("issues", sort=False)])
    summ.to_csv(out / "C_recovery_summary.csv", index=False)
    print(f"\nC. Parameter recovery, N = 30, {args.reps} datasets per scenario ({time.time() - t0:.0f} s):")
    print(summ.round(3).T.to_string(header=False))

    # ---------------- D: precision by sample size ----------------
    if not args.skip_precision:
        t0 = time.time()
        tasks = [(n, 200000 + 1000 * n + i, True) for n in (10, 20, 30, 50) for i in range(args.precision_reps)]
        pr = pd.DataFrame(pl.parallel_map(one_dataset, tasks, jobs=args.jobs))
        pr = pr[np.isfinite(pr.se)].copy()
        pr["excludes_zero"] = (pr.ci_low > 0) | (pr.ci_high < 0)
        pr["ci_width"] = pr.ci_high - pr.ci_low
        pt = pr.groupby("n").agg(datasets=("estimate", "size"), mean_estimate_ms=("estimate", "mean"),
                                 sd_of_estimates_ms=("estimate", "std"), mean_ci_width_ms=("ci_width", "mean"),
                                 share_ci_excludes_zero=("excludes_zero", "mean"),
                                 coverage=("ci_low", lambda s: np.nan)).drop(columns="coverage").reset_index()
        cov = pr.assign(c=(pr.ci_low <= truth) & (truth <= pr.ci_high)).groupby("n")["c"].mean().reset_index(name="ci_coverage")
        pt = pt.merge(cov, on="n")
        pt.to_csv(out / "D_precision_by_n.csv", index=False)
        print(f"\nD. Precision by sample size ({args.precision_reps} datasets each, {time.time() - t0:.0f} s):")
        print(pt.round(3).to_string(index=False))
        make_figure(summ, res, pt, truth, out)
    check_E(args, out, truth)
    print(f"\nSaved to {out}")


def make_figure(summ, res, pt, truth, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": cfg.SURFACE, "axes.facecolor": cfg.SURFACE, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "legend.frameon": False, "axes.titlelocation": "left",
                         "axes.titleweight": "regular", "axes.titlesize": 11, "font.size": 10})
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    cols = {True: cfg.COLOURS["incon"], False: cfg.COLOURS["con"]}
    names = {True: "with problem participants", False: "no problem participants"}
    bins = np.linspace(res.estimate.min() - 2, res.estimate.max() + 2, 30)
    for k in (False, True):
        a.hist(res.loc[res.issues == k, "estimate"], bins=bins, color=cols[k], alpha=0.55, label=names[k])
    a.axvline(truth, color=cfg.INK, lw=1.2)
    a.annotate(f"truth {truth:.0f} ms", (truth, a.get_ylim()[1] * 0.95), xytext=(5, 0), textcoords="offset points", fontsize=9, va="top")
    a.set_xlabel("Estimated flanker effect (ms), N = 30")
    a.set_ylabel("Simulated datasets")
    a.set_title("A  Parameter recovery")
    a.legend(loc="upper left")
    b.plot(pt.n, pt.mean_ci_width_ms, color=cfg.COLOURS["incon"], lw=2, marker="o", ms=7, mec=cfg.SURFACE, mew=1.5)
    for _, r in pt.iterrows():
        b.annotate(f"{r.mean_ci_width_ms:.0f} ms", (r.n, r.mean_ci_width_ms), xytext=(6, 6), textcoords="offset points", fontsize=9)
    b.set_xticks(pt.n)
    b.set_ylim(0, pt.mean_ci_width_ms.max() * 1.18)
    b.set_xlabel("Participants")
    b.set_ylabel("Mean width of 95% CI (ms)")
    b.set_title("B  Precision of the flanker effect")
    fig.text(0.01, 0.005, "SIMULATED DATA - not real participants", color="#b03a2e", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig5_simulation_checks.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
