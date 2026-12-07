"""
01_preprocess.py -- plan section 3.

    python analysis/01_preprocess.py [--data PATH] [--label NAME]

Writes to results/<label>/:
  exclusion_flow.csv        trials removed at each step (report this table)
  participants.csv          per-participant checks and exclusion reasons
  descriptives.csv          mean / SD / median RT and error rate per condition
  trial_status.csv          every presented trial with its status (kept / error / ...)
  rt_data.csv, accuracy_data.csv   data used by the models
  sensitivity_flow_fixed1500.csv   same flow with the fixed 1500 ms upper bound
"""
import common
import pipeline as pl


def main():
    args = common.parse_args(__doc__)
    df, label, out = common.setup(args)

    prep = pl.preprocess(df, upper="3sd")
    prep["flow"].to_csv(out / "exclusion_flow.csv", index=False)
    prep["participants"].to_csv(out / "participants.csv")
    pl.descriptives(prep).to_csv(out / "descriptives.csv", index=False)
    keep = ["participant_number", "trial_number", "condition", "key", "reaction_time", "accuracy", "status"]
    prep["trials"][[c for c in keep if c in prep["trials"].columns]].to_csv(out / "trial_status.csv", index=False)
    prep["rt_data"].to_csv(out / "rt_data.csv", index=False)
    prep["acc_data"].to_csv(out / "accuracy_data.csv", index=False)

    alt = pl.preprocess(df, upper="fixed")
    alt["flow"].to_csv(out / "sensitivity_flow_fixed1500.csv", index=False)

    print("\nExclusion flow (main: mean + 3 SD):")
    print(prep["flow"].to_string(index=False))
    print("\nParticipants excluded:")
    ex = prep["participants"][prep["participants"]["excluded"]]
    print(ex[["accuracy_valid", "invalid_share", "exclusion_reason"]].to_string() if len(ex) else "  none")
    print("\nDescriptives (retained trials):")
    print(pl.descriptives(prep).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
