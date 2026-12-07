"""
06_reliability.py -- split-half reliability of the flanker effect (incongruent - congruent RT).

    python analysis/06_reliability.py [--data PATH] [--label NAME] [--splits 5000]

Why: a within-person effect such as the flanker effect can be robust at the group level and still rank
people poorly (Hedge, Powell & Sumner, 2018). Reporting its reliability says how far the per-participant
effects can be trusted, for example before correlating them with anything else.

Method (permutation split-half, as in Parsons, Kruijt & Fox, 2019, and the R package `splithalf`):
  * uses the same trials as the RT model (valid, correct, >= 150 ms, slow outliers removed, retained participants);
  * for each of `--splits` random splits, each participant's trials are split at random into two halves
    *within each condition* (so both halves keep the condition balance);
  * the flanker effect (mean incon - mean con, in ms) is computed in each half, the two halves are correlated
    across participants (Pearson r), and r is stepped up to full length with Spearman-Brown: 2r / (1 + r);
  * reported: the mean of the split estimates and the 2.5th-97.5th percentiles of the split distribution.
    That interval shows how much the estimate depends on the particular split; it is NOT a sampling CI.
    A participant-level bootstrap gives the sampling uncertainty (`--boot`, default 1000).
  * also reported: the classic odd/even split (by trial order within condition), and the same numbers for
    mean congruent RT, which is usually far more reliable than a difference score -- a useful comparison.

Writes results/<label>/reliability.csv and reliability.json.
"""
import json

import numpy as np
import pandas as pd

import common
import config as cfg
import pipeline as pl


def _halves_index(n: int, rng) -> np.ndarray:
    """Boolean mask: True = first half. Random, as equal as possible."""
    m = np.zeros(n, dtype=bool)
    m[rng.permutation(n)[: n // 2]] = True
    return m


def _prepare(rt: pd.DataFrame):
    """List of per-participant dicts: condition -> array of RTs in trial order."""
    rt = rt.sort_values(["participant_number", "trial_number"])
    parts = []
    for pid, g in rt.groupby("participant_number"):
        parts.append({c: g.loc[g["condition"] == c, "rt_ms"].to_numpy() for c in ("con", "incon")})
    return parts


def _scores(parts, masks):
    """Flanker effect and congruent mean in half A and half B for every participant."""
    eff_a, eff_b, con_a, con_b = [], [], [], []
    for p, m in zip(parts, masks):
        ca, cb = p["con"][m["con"]].mean(), p["con"][~m["con"]].mean()
        ia, ib = p["incon"][m["incon"]].mean(), p["incon"][~m["incon"]].mean()
        eff_a.append(ia - ca); eff_b.append(ib - cb); con_a.append(ca); con_b.append(cb)
    return map(np.asarray, (eff_a, eff_b, con_a, con_b))


def _sb(r: float) -> float:
    return 2 * r / (1 + r)


def _split_half(parts, rng):
    masks = [{c: _halves_index(len(p[c]), rng) for c in p} for p in parts]
    ea, eb, ca, cb = _scores(parts, masks)
    return _sb(np.corrcoef(ea, eb)[0, 1]), _sb(np.corrcoef(ca, cb)[0, 1])


def _odd_even(parts):
    masks = [{c: (np.arange(len(p[c])) % 2 == 0) for c in p} for p in parts]
    ea, eb, ca, cb = _scores(parts, masks)
    return _sb(np.corrcoef(ea, eb)[0, 1]), _sb(np.corrcoef(ca, cb)[0, 1])


def main():
    def extra(ap):
        ap.add_argument("--splits", type=int, default=5000, help="random splits (default 5000)")
        ap.add_argument("--boot", type=int, default=1000, help="participant bootstrap draws (default 1000, 0 = off)")
    args = common.parse_args(__doc__, extra)
    df, label, out = common.setup(args)
    rt = pl.preprocess(df, upper="3sd")["rt_data"]
    parts = _prepare(rt)
    n = len(parts)
    min_trials = min(min(len(p["con"]), len(p["incon"])) for p in parts)
    rng = np.random.default_rng(cfg.SEED)

    draws = np.array([_split_half(parts, rng) for _ in range(args.splits)])   # columns: effect, congruent
    oe = _odd_even(parts)

    # participant-level bootstrap: resample participants, one random split per draw
    boot = None
    if args.boot:
        bd = []
        for _ in range(args.boot):
            idx = rng.integers(0, n, n)
            bd.append(_split_half([parts[i] for i in idx], rng))
        boot = np.array(bd)

    rows, js = [], {"label": label, "n_participants": n, "min_trials_per_condition_per_participant": int(min_trials),
                    "splits": args.splits, "bootstrap_draws": args.boot}
    for j, name in enumerate(["flanker effect (incon - con RT)", "mean congruent RT (comparison)"]):
        est = float(draws[:, j].mean())
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        row = {"measure": name, "split_half_SB": round(est, 3),
               "split_range_2.5_97.5": f"[{lo:.3f}, {hi:.3f}]", "odd_even_SB": round(float(oe[j]), 3)}
        if boot is not None:
            blo, bhi = np.nanpercentile(boot[:, j], [2.5, 97.5])
            row["bootstrap_95CI"] = f"[{blo:.3f}, {bhi:.3f}]"
        rows.append(row)
        js[name] = row
    table = pd.DataFrame(rows)
    table.to_csv(out / "reliability.csv", index=False)
    (out / "reliability.json").write_text(json.dumps(js, indent=2))

    print(f"Participants: {n}   fewest trials in one condition for one participant: {min_trials}")
    print(table.to_string(index=False))
    print("\nSB = Spearman-Brown corrected. Split range = spread over random splits (not a sampling CI);")
    print("bootstrap 95% CI = uncertainty from resampling participants.")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
