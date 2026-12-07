"""
03_effect_size.py -- plan section 5: the flanker effect (incongruent - congruent) with effect sizes and CIs.

    python analysis/03_effect_size.py [--data PATH] [--label NAME] [--jobs 2]

Uses the cluster-bootstrap draws from 02_models.py if they exist in results/<label>/.
Writes results/<label>/effect_size.json and effect_table.csv (the table to report).
"""
import json

import pandas as pd

import common
import config as cfg
import pipeline as pl


def main():
    args = common.parse_args(__doc__)
    df, label, out = common.setup(args)
    prep = pl.preprocess(df, upper="3sd")
    rt = prep["rt_data"]
    fit = pl.fit_rt_model(rt)

    boot_path = out / "model_rt_bootstrap_draws.csv"
    boot = pd.read_csv(boot_path) if boot_path.exists() else None
    if boot is not None:
        boot.attrs["failed"] = json.loads((out / "model_log.json").read_text()).get("bootstrap_failed_draws", 0)
    es = pl.effect_sizes(rt, fit, boot, seed=cfg.SEED)

    # percent effect from the log-RT model
    flog = pl.fit_rt_model(rt, y="log_rt")
    lg = pl.log_rt_summary(flog).set_index("contrast").loc["incon - con"]
    es["percent_effect_log_model"] = float(lg.pct_estimate)
    es["percent_effect_log_model_ci"] = [float(lg.pct_ci_low), float(lg.pct_ci_high)]
    (out / "effect_size.json").write_text(json.dumps(es, indent=2))

    def ci(v, d=1):
        return f"[{v[0]:.{d}f}, {v[1]:.{d}f}]"
    rows = [
        ("Flanker effect, mixed model (ms)", f"{es['flanker_effect_ms_model']:.1f}", ci(es["flanker_effect_ms_model_ci_wald"]), "Wald CI"),
    ]
    if "flanker_effect_ms_model_ci_cluster_bootstrap" in es:
        rows.append(("  same, participant-level bootstrap (ms)", f"{es['flanker_effect_ms_model']:.1f}",
                     ci(es["flanker_effect_ms_model_ci_cluster_bootstrap"]), f"{es['bootstrap_draws_ok']} draws"))
    rows += [
        ("Flanker effect, mean of participant differences (ms)", f"{es['flanker_effect_ms_participant_mean']:.1f}",
         ci(es["flanker_effect_ms_participant_mean_ci_t"]), f"t({es['paired_t_df']}) = {es['paired_t']:.2f}"),
        ("Cohen's d_z (primary standardised effect)", f"{es['d_z']:.2f}", ci(es["d_z_ci_bootstrap"], 2), "bootstrap over participants"),
        ("Model-based d (trial-level SD, NOT comparable to d_z)", f"{es['d_model_based']:.2f}", "",
         "effect / SD of single RTs implied by the model"),
        ("Percent slowing, log-RT model (%)", f"{es['percent_effect_log_model']:.1f}", ci(es["percent_effect_log_model_ci"]), "Wald CI"),
    ]
    table = pd.DataFrame(rows, columns=["quantity", "estimate", "95% CI", "note"])
    table.to_csv(out / "effect_table.csv", index=False)

    print(f"Model used: {es['model_spec_used']}   participants: {es['n_participants']}")
    print(table.to_string(index=False))
    print(f"\nSD of participant-level effects: {es['sd_of_participant_effects_ms']:.1f} ms")
    print("Note: d_z divides by the SD of the participants' effects; the model-based d divides by the SD of single-trial RTs.")
    print("They answer different questions and are not expected to agree. Within-person d_z is also not comparable with a between-group d.")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
