"""
02_models.py -- plan section 4 (needs 01_preprocess.py to have been run, or runs it itself).

    python analysis/02_models.py [--data PATH] [--label NAME] [--boot 1000] [--jobs 2]

RT:        statsmodels MixedLM, rt_ms ~ condition + (1 + condition | participant), with the fallback order
           (1 + condition | p) -> (1 + condition || p) -> (1 | p). Wald CIs + participant-level bootstrap.
           Sensitivity: fixed 1500 ms upper bound, log(RT) (percent effect), Gamma GEE.
Accuracy:  BinomialBayesMixedGLM (primary) and GEE (cross-check).

Writes to results/<label>/: model_rt_*.csv, model_accuracy_*.csv, model_log.json
"""
import json

import pandas as pd

import config as cfg
import common
import pipeline as pl


def _extra(ap):
    ap.add_argument("--boot", type=int, default=cfg.BOOTSTRAP_DRAWS, help="bootstrap draws (0 = skip)")


def main():
    args = common.parse_args(__doc__, _extra)
    df, label, out = common.setup(args)
    prep = pl.preprocess(df, upper="3sd")
    rt, acc = prep["rt_data"], prep["acc_data"]
    log = {"label": label, "n_participants": int(rt.participant_number.nunique())}

    # ---- RT: primary model ----
    fit = pl.fit_rt_model(rt)
    res = fit["res"]
    log["rt_model_attempts"] = fit["attempts"]
    log["rt_model_used"] = pl.SPECS[fit["spec_index"]]["name"]
    print(f"RT model used: {log['rt_model_used']}")
    for a in fit["attempts"]:
        print("  attempt:", a)
    w = pl.wald_contrasts(res)
    w.to_csv(out / "model_rt_contrasts.csv", index=False)
    with open(out / "model_rt_summary.txt", "w") as fh:
        fh.write(f"SIMULATED DATA\n\n" if label == "simulated" else "")
        fh.write(f"Model: rt_ms ~ condition + {log['rt_model_used']}\n\n{res.summary()}\n")
    print("\nRT contrasts (ms), Wald:")
    print(w.round(3).to_string(index=False))

    # ---- RT: participant-level bootstrap ----
    boot = None
    if args.boot > 0:
        print(f"\nCluster bootstrap ({args.boot} draws, jobs={args.jobs}) ...")
        boot = pl.cluster_bootstrap(rt, fit, args.boot, cfg.SEED, jobs=args.jobs)
        boot.to_csv(out / "model_rt_bootstrap_draws.csv", index=False)
        q = boot.quantile([.025, .975])
        bt = (pl.wald_contrasts(res).set_index("contrast")[["estimate"]]
              .join(q.T.rename(columns={0.025: "boot_ci_low", 0.975: "boot_ci_high"})))
        bt.to_csv(out / "model_rt_contrasts_bootstrap.csv")
        log["bootstrap_failed_draws"] = int(boot.attrs.get("failed", 0))
        print(bt.round(2).to_string())
        print("  failed draws:", log["bootstrap_failed_draws"])

    # ---- RT: sensitivity analyses ----
    sens = []
    alt = pl.preprocess(df, upper="fixed")
    f_fixed = pl.fit_rt_model(alt["rt_data"])
    r = pl.wald_contrasts(f_fixed["res"]).set_index("contrast").loc["incon - con"]
    sens.append({"analysis": "fixed 1500 ms upper bound", "model": pl.SPECS[f_fixed["spec_index"]]["name"],
                 "scale": "ms", "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high})
    f_nox = pl.preprocess(df, upper="3sd", exclude_participants=False)
    f_all = pl.fit_rt_model(f_nox["rt_data"])
    r = pl.wald_contrasts(f_all["res"]).set_index("contrast").loc["incon - con"]
    sens.append({"analysis": "no participant exclusions", "model": pl.SPECS[f_all["spec_index"]]["name"],
                 "scale": "ms", "estimate": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high})
    f_log = pl.fit_rt_model(rt, y="log_rt")
    ls = pl.log_rt_summary(f_log).set_index("contrast").loc["incon - con"]
    sens.append({"analysis": "log(RT): percent effect", "model": pl.SPECS[f_log["spec_index"]]["name"],
                 "scale": "percent", "estimate": ls.pct_estimate, "ci_low": ls.pct_ci_low, "ci_high": ls.pct_ci_high})
    pl.log_rt_summary(f_log).to_csv(out / "model_rt_log_contrasts.csv", index=False)
    g = pl.gamma_gee(rt)
    if len(g):
        g.to_csv(out / "model_rt_gamma_gee.csv", index=False)
        gi = g.iloc[0]
        sens.append({"analysis": "Gamma GEE (clustered on participant)", "model": "GEE exchangeable",
                     "scale": gi["scale"], "estimate": gi.estimate, "ci_low": gi.ci_low, "ci_high": gi.ci_high})
    sens_df = pd.DataFrame(sens)
    sens_df.to_csv(out / "model_rt_sensitivity.csv", index=False)
    print("\nSensitivity analyses for incon - con:")
    print(sens_df.round(2).to_string(index=False))

    # ---- accuracy ----
    am = pl.fit_accuracy_models(acc, seed=cfg.SEED)
    for k, v in am.items():
        v.to_csv(out / f"model_accuracy_{k}.csv", index=False)
    print("\nAccuracy: odds of a CORRECT answer, incon vs con (OR < 1 = more errors)")
    b = am["bayes"].set_index("term").loc["d_incon"]
    g_ = am["gee"].set_index("term").loc["d_incon"]
    print(f"  Bayesian mixed GLM: OR {b.odds_ratio:.2f} [{b.or_ci_low:.2f}, {b.or_ci_high:.2f}]  "
          f"(odds of an error x{b.odds_ratio_of_error:.1f})")
    print(f"  GEE (population avg): OR {g_.odds_ratio:.2f} [{g_.or_ci_low:.2f}, {g_.or_ci_high:.2f}]  "
          f"(odds of an error x{g_.odds_ratio_of_error:.1f})")
    print(am["bayes_error_rates"].round(3).to_string(index=False))

    (out / "model_log.json").write_text(json.dumps(log, indent=2, default=str))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
