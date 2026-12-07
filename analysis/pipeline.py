"""
pipeline.py -- shared functions for the Flanker analysis (Python / statsmodels).

Implements ANALYSIS_PLAN.md:
  section 3  preprocessing + exclusion counts          preprocess()
  section 4  RT mixed model, accuracy models            fit_rt_model(), fit_accuracy_models(), ...
  section 5  effect sizes                               effect_sizes()

The numbered scripts (01_ ... 05_) are thin wrappers around these functions.

Notes
-----
* Condition coding: `con` is the reference. d_incon / d_neu are 0/1 dummies, so
  d_incon's coefficient is the flanker effect (incongruent - congruent).
* The `target` column is NOT used. In files from the current experiment script it is
  shifted (target is appended twice per trial), so it cannot be trusted.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import norm, t as t_dist, ttest_1samp
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

import config as cfg

REQUIRED = ["participant_number", "trial_number", "type", "reaction_time", "accuracy"]
CONTRASTS = {                      # coefficient order: Intercept, d_incon, d_neu
    "incon - con": np.array([0.0, 1.0, 0.0]),
    "neu - con": np.array([0.0, 0.0, 1.0]),
    "incon - neu": np.array([0.0, 1.0, -1.0]),
}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_data(path) -> tuple[pd.DataFrame, str]:
    """Read the combined data file (.csv or .xlsx), or a folder of per-participant files
    (flanker_participant_*.csv, as written by the experiment). Returns (dataframe, label)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("flanker_participant_*.csv"))
        if not files:
            raise ValueError(f"no flanker_participant_*.csv files in {path}")
        frames = []
        for f in files:
            one = pd.read_csv(f)
            one.columns = [str(c).strip() for c in one.columns]
            # the participant number in the file NAME wins: files renamed after a wrong number was typed
            # into the start dialog would otherwise be merged with another participant
            stem = f.stem.replace("flanker_participant_", "").split("_")[0]
            if stem.isdigit():
                pid = int(stem)
                inside = set(one["participant_number"].unique())
                if inside != {pid}:
                    print(f"WARNING: {f.name} says participant {sorted(inside)} inside; using {pid} from the file name")
                one["participant_number"] = pid
            frames.append(one)
        df = pd.concat(frames, ignore_index=True)
        print(f"Read {len(files)} participant files from {path}")
    else:
        df = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]      # the experiment header has spaces
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    df = df.reset_index(drop=True)
    df["condition"] = df["type"].astype(str).str.strip()
    bad = set(df["condition"]) - set(cfg.CONDITIONS)
    if bad:
        raise ValueError(f"unknown condition labels: {bad}")
    df["rt_ms"] = df["reaction_time"].astype(float) * 1000.0
    df["accuracy"] = df["accuracy"].astype(int)
    label = "simulated" if "simulated" in df.columns and df["simulated"].astype(str).str.lower().eq("true").all() else "real"
    return df, label


def add_dummies(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["d_incon"] = (d["condition"] == "incon").astype(float)
    d["d_neu"] = (d["condition"] == "neu").astype(float)
    return d


# --------------------------------------------------------------------------- #
# Section 3: preprocessing
# --------------------------------------------------------------------------- #
def preprocess(df: pd.DataFrame, upper: str = "3sd", exclude_participants: bool = True) -> dict:
    """
    Apply the plan's steps in order and label every row with a `status`:

      invalid              accuracy = -1 (timeout, mouse click, key other than a/l)
      anticipation         valid response with RT < 150 ms
      error                wrong answer (dropped for the RT model only)
      slow_outlier         RT above the participant's mean + 3 SD (or a fixed 1500 ms)
      participant_excluded left over trials of an excluded participant
      kept                 used in the RT model

    `acc_ok` marks rows used in the accuracy model (valid, RT >= 150 ms, any accuracy,
    no upper trimming, retained participants only).
    """
    d = df.copy()
    n_present = len(d)
    d["status"] = "kept"
    d.loc[d["accuracy"] == -1, "status"] = "invalid"                                   # step 1
    d.loc[(d["status"] == "kept") & (d["rt_ms"] < cfg.MIN_RT_MS), "status"] = "anticipation"   # step 3
    d["acc_ok"] = d["status"] == "kept"                                                # valid and >= 150 ms
    d.loc[(d["status"] == "kept") & (d["accuracy"] == 0), "status"] = "error"          # step 4

    rem = d[d["status"] == "kept"]                                                     # step 5
    if upper == "3sd":
        g = rem.groupby("participant_number")["rt_ms"]
        slow = rem.index[rem["rt_ms"] > g.transform("mean") + cfg.SD_MULT * g.transform("std")]
    elif upper == "fixed":
        slow = rem.index[rem["rt_ms"] > cfg.FIXED_UPPER_MS]
    else:
        raise ValueError("upper must be '3sd' or 'fixed'")
    d.loc[slow, "status"] = "slow_outlier"

    # step 6: participant exclusion, decided in advance (plan 3.6)
    pn = "participant_number"
    pres = d.groupby(pn).size()
    invalid = (d["status"] == "invalid").groupby(d[pn]).sum()
    acc = d[d["accuracy"] >= 0].groupby(pn)["accuracy"].mean()
    usable = (d[d["status"] == "kept"].groupby([pn, "condition"]).size()
              .unstack(fill_value=0).reindex(columns=list(cfg.CONDITIONS), fill_value=0)
              .reindex(pres.index, fill_value=0))
    parts = pd.DataFrame({
        "trials_presented": pres,
        "invalid_share": (invalid / pres).round(4),
        "accuracy_valid": acc.reindex(pres.index).round(4),
        **{f"usable_{c}": usable[c] for c in cfg.CONDITIONS},
    })
    reasons = []
    for pid, r in parts.iterrows():
        why = []
        if r["accuracy_valid"] < cfg.MIN_PARTICIPANT_ACCURACY:
            why.append(f"accuracy {r['accuracy_valid']:.0%} < {cfg.MIN_PARTICIPANT_ACCURACY:.0%}")
        if r["invalid_share"] > cfg.MAX_INVALID_SHARE:
            why.append(f"invalid trials {r['invalid_share']:.0%} > {cfg.MAX_INVALID_SHARE:.0%}")
        if min(r[f"usable_{c}"] for c in cfg.CONDITIONS) < cfg.MIN_TRIALS_PER_CONDITION:
            why.append(f"< {cfg.MIN_TRIALS_PER_CONDITION} usable trials in a condition")
        reasons.append("; ".join(why))
    parts["exclusion_reason"] = reasons
    parts["excluded"] = parts["exclusion_reason"] != "" if exclude_participants else False
    excluded_ids = parts.index[parts["excluded"]]
    is_ex = d[pn].isin(excluded_ids)
    d.loc[is_ex & (d["status"] == "kept"), "status"] = "participant_excluded"
    d.loc[is_ex, "acc_ok"] = False

    rt_data = d[d["status"] == "kept"].copy()
    acc_data = d[d["acc_ok"]].copy()

    # exclusion flow table
    def step(label, mask, note=""):
        sub = d[mask]
        return {"step": label, "trials_removed": int(len(sub)),
                "pct_of_presented": round(100 * len(sub) / n_present, 2),
                "participants_affected": int(sub[pn].nunique()), "note": note}
    flow = pd.DataFrame([
        {"step": "Trials presented", "trials_removed": np.nan, "pct_of_presented": 100.0,
         "participants_affected": int(d[pn].nunique()), "note": f"{n_present} rows"},
        step("1. Not a valid response", d["status"] == "invalid", "timeout / click / key other than a, l"),
        step("3. Anticipation (RT < %d ms)" % cfg.MIN_RT_MS, d["status"] == "anticipation"),
        step("4. Errors", d["status"] == "error", "RT model only; kept for accuracy model"),
        step("5. Slow outliers (%s)" % ("mean + 3 SD per participant" if upper == "3sd" else "fixed %d ms" % cfg.FIXED_UPPER_MS),
             d["status"] == "slow_outlier", "RT model only"),
        step("6. Participants excluded (%d)" % len(excluded_ids), d["status"] == "participant_excluded",
             "remaining trials of excluded participants"),
        {"step": "= Trials in RT model", "trials_removed": np.nan,
         "pct_of_presented": round(100 * len(rt_data) / n_present, 2),
         "participants_affected": int(rt_data[pn].nunique()), "note": f"{len(rt_data)} rows"},
        {"step": "= Trials in accuracy model", "trials_removed": np.nan,
         "pct_of_presented": round(100 * len(acc_data) / n_present, 2),
         "participants_affected": int(acc_data[pn].nunique()), "note": f"{len(acc_data)} rows"},
    ])
    return {"trials": d, "rt_data": rt_data, "acc_data": acc_data, "flow": flow, "participants": parts}


def descriptives(prep: dict) -> pd.DataFrame:
    rt, acc = prep["rt_data"], prep["acc_data"]
    rows = []
    for c in cfg.CONDITIONS:
        r, a = rt[rt.condition == c], acc[acc.condition == c]
        rows.append({"condition": c, "n_rt_trials": len(r), "mean_rt_ms": r.rt_ms.mean(), "sd_rt_ms": r.rt_ms.std(),
                     "median_rt_ms": r.rt_ms.median(), "n_accuracy_trials": len(a),
                     "accuracy": a.accuracy.mean(), "error_rate": 1 - a.accuracy.mean()})
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- #
# Section 4.1: RT mixed model (statsmodels MixedLM) with the pre-set fallback order
# --------------------------------------------------------------------------- #
SPECS = [
    {"name": "(1 + condition | participant)", "re_formula": "~ d_incon + d_neu", "vc": None},
    {"name": "(1 + condition || participant)", "re_formula": "1", "vc": {"incon": "0 + d_incon", "neu": "0 + d_neu"}},
    {"name": "(1 | participant)", "re_formula": "1", "vc": None},
]


def _is_singular(res) -> bool:
    cov = np.atleast_2d(np.asarray(res.cov_re))
    var = np.diag(cov)
    if var.min() < 1e-4 * res.scale:
        return True
    if len(var) > 1:
        sd = np.sqrt(var)
        corr = cov / np.outer(sd, sd)
        if np.abs(corr[np.triu_indices(len(var), 1)]).max() > 0.99:
            return True
    vc = np.asarray(res.vcomp)
    return bool(vc.size and vc.min() < 1e-4 * res.scale)


def _fit_spec(frame: pd.DataFrame, y: str, spec: dict, methods=("lbfgs", "powell")):
    """
    Try the optimisers in order (lbfgs, then powell). Returns (result, info dict) for the first fit that is
    fully fine ('ok'); otherwise the first fit that at least converged; otherwise the last attempt.
    """
    last = None
    converged_fallback = None
    for method in methods:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                model = smf.mixedlm(f"{y} ~ d_incon + d_neu", frame, groups=frame["participant_number"],
                                    re_formula=spec["re_formula"], vc_formula=spec["vc"])
                res = model.fit(reml=True, method=method)
            except Exception as exc:                       # noqa: BLE001
                last = (None, {"spec": spec["name"], "method": method, "converged": False,
                               "singular": None, "warnings": f"error: {exc}", "ok": False})
                continue
        conv_warn = any(issubclass(x.category, ConvergenceWarning) for x in w)
        singular = _is_singular(res)
        with np.errstate(invalid="ignore"):
            finite_se = bool(np.isfinite(res.bse_fe).all())      # non-PSD covariance gives NaN standard errors
        ok = bool(res.converged) and not conv_warn and not singular and finite_se
        info = {"spec": spec["name"], "method": method, "converged": bool(res.converged),
                "singular": singular, "warnings": ("convergence warning" if conv_warn else "") + ("" if finite_se else " undefined SE"),
                "ok": ok}
        last = (res, info)
        if ok:
            return res, info
        if converged_fallback is None and info["converged"]:       # point estimates are usable (SEs may not be)
            converged_fallback = last
    return converged_fallback if converged_fallback is not None else last


def fit_rt_model(rt_data: pd.DataFrame, y: str = "rt_ms", start_spec: int = 0):
    """Fit with the fallback order; returns dict(res, spec_index, attempts)."""
    frame = add_dummies(rt_data)
    if y == "log_rt":
        frame["log_rt"] = np.log(frame["rt_ms"])
    attempts, chosen = [], None
    for i in range(start_spec, len(SPECS)):
        res, info = _fit_spec(frame, y, SPECS[i])
        attempts.append(info)
        if res is not None and (info["ok"] or i == len(SPECS) - 1):
            chosen = (res, i)
            if info["ok"]:
                break
    if chosen is None:
        raise RuntimeError("no mixed model could be fitted: " + str(attempts))
    return {"res": chosen[0], "spec_index": chosen[1], "attempts": attempts, "frame": frame}


def wald_contrasts(res) -> pd.DataFrame:
    b = res.fe_params
    v = res.cov_params().loc[b.index, b.index].values
    rows = []
    for name, c in CONTRASTS.items():
        est = float(c @ b.values)
        se = float(np.sqrt(c @ v @ c))
        z = est / se
        rows.append({"contrast": name, "estimate": est, "se": se, "ci_low": est - 1.96 * se,
                     "ci_high": est + 1.96 * se, "z": z, "p": 2 * norm.sf(abs(z))})
    return pd.DataFrame(rows)


def _boot_one(args):
    """One bootstrap draw (top-level so it can run in a worker process)."""
    frame_groups, pick, spec_index, methods = args
    parts = []
    for k, pid in enumerate(pick):
        g = frame_groups[pid].copy()
        g["participant_number"] = k
        parts.append(g)
    bf = pd.concat(parts, ignore_index=True)
    res, _ = _fit_spec(bf, "rt_ms", SPECS[spec_index], methods=methods)
    if res is None or not res.converged:
        return None
    b = res.fe_params.values
    return {name: float(c @ b) for name, c in CONTRASTS.items()}


def parallel_map(func, items, jobs: int = 1, chunksize: int = 4):
    """Map `func` over `items`, in `jobs` worker processes (1 = plain loop)."""
    if jobs <= 1:
        return [func(x) for x in items]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(func, items, chunksize=chunksize))


def cluster_bootstrap(rt_data: pd.DataFrame, rt_fit: dict, draws: int, seed: int, jobs: int = 1) -> pd.DataFrame:
    """
    Participant-level bootstrap: resample participants with replacement and refit the model
    spec that was selected for the real data (using the optimiser that worked for it first).
    """
    rng = np.random.default_rng(seed)
    frame = add_dummies(rt_data)
    groups = {pid: g for pid, g in frame.groupby("participant_number")}
    ids = np.array(list(groups))
    first = rt_fit["attempts"][-1]["method"]
    methods = (first,) + tuple(m for m in ("lbfgs", "powell") if m != first)
    jobs_list = [(groups, rng.choice(ids, size=len(ids), replace=True), rt_fit["spec_index"], methods)
                 for _ in range(draws)]
    results = parallel_map(_boot_one, jobs_list, jobs=jobs)
    ok = [r for r in results if r is not None]
    res_df = pd.DataFrame(ok)
    res_df.attrs["failed"] = len(results) - len(ok)
    return res_df


def gamma_gee(rt_data: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():       # identity link triggers a harmless DomainWarning
        warnings.simplefilter("ignore")
        return _gamma_gee(rt_data)


def _gamma_gee(rt_data: pd.DataFrame) -> pd.DataFrame:
    """Sensitivity: Gamma GEE (identity link; log link as fallback), clustered on participant."""
    frame = add_dummies(rt_data)
    for link_name, link in (("identity", sm.families.links.Identity()), ("log", sm.families.links.Log())):
        try:
            fit = smf.gee("rt_ms ~ d_incon + d_neu", groups="participant_number", data=frame,
                          family=sm.families.Gamma(link), cov_struct=sm.cov_struct.Exchangeable()).fit()
            if not np.isfinite(fit.params).all():
                continue
            if link_name == "identity":
                b, v = fit.params, fit.cov_params().loc[fit.params.index, fit.params.index].values
                rows = []
                for name, c in CONTRASTS.items():
                    est, se = float(c @ b.values), float(np.sqrt(c @ v @ c))
                    rows.append({"contrast": name, "estimate": est, "se": se, "ci_low": est - 1.96 * se,
                                 "ci_high": est + 1.96 * se, "scale": "ms (identity link)"})
                return pd.DataFrame(rows)
            b = fit.params
            v = fit.cov_params().loc[b.index, b.index].values
            rows = []
            for name, c in CONTRASTS.items():
                if name == "incon - neu":
                    cc = np.array([0.0, 1.0, -1.0])
                else:
                    cc = c
                est, se = float(cc @ b.values), float(np.sqrt(cc @ v @ cc))
                rows.append({"contrast": name + " (log ratio)", "estimate": est, "se": se, "ci_low": est - 1.96 * se,
                             "ci_high": est + 1.96 * se, "scale": "log link: ratio of means = exp(estimate)"})
            return pd.DataFrame(rows)
        except Exception:                                   # noqa: BLE001
            continue
    return pd.DataFrame()


def log_rt_summary(logfit: dict) -> pd.DataFrame:
    """Contrasts on the log scale, plus percentage change = exp(b) - 1."""
    w = wald_contrasts(logfit["res"])
    for col in ("estimate", "ci_low", "ci_high"):
        w[f"pct_{col}"] = (np.exp(w[col]) - 1) * 100
    return w


# --------------------------------------------------------------------------- #
# Section 4.2: accuracy
# --------------------------------------------------------------------------- #
def fit_accuracy_models(acc_data: pd.DataFrame, seed: int = 0) -> dict:
    """
    Primary: BinomialBayesMixedGLM (variational Bayes), random intercept + condition slopes
    (independent variance components). Cross-check: GEE (binomial, exchangeable).
    Outcome is 'correct' (1/0); odds ratios < 1 mean fewer correct answers.
    """
    d = add_dummies(acc_data)
    d["pid"] = d["participant_number"].astype(str)
    out = {}

    vc = {"intercept": "0 + C(pid)", "incon_slope": "0 + C(pid):d_incon", "neu_slope": "0 + C(pid):d_neu"}
    mod = BinomialBayesMixedGLM.from_formula("accuracy ~ d_incon + d_neu", vc, d)
    res = mod.fit_vb()
    names = list(mod.exog_names)
    mean, sd = np.asarray(res.fe_mean), np.asarray(res.fe_sd)
    rows = []
    for nm, m_, s_ in zip(names, mean, sd):
        rows.append({"term": nm, "post_mean_logit": m_, "post_sd": s_,
                     "ci_low_logit": m_ - 1.96 * s_, "ci_high_logit": m_ + 1.96 * s_,
                     "odds_ratio": np.exp(m_), "or_ci_low": np.exp(m_ - 1.96 * s_), "or_ci_high": np.exp(m_ + 1.96 * s_),
                     "odds_ratio_of_error": np.exp(-m_), "oe_ci_low": np.exp(-(m_ + 1.96 * s_)),
                     "oe_ci_high": np.exp(-(m_ - 1.96 * s_))})
    out["bayes"] = pd.DataFrame(rows)
    # model-estimated error rate for a typical participant (random effects = 0)
    rng = np.random.default_rng(seed)
    draws = rng.normal(mean, sd, size=(4000, len(mean)))
    est = []
    for cond, x in (("con", [1, 0, 0]), ("neu", [1, 0, 1]), ("incon", [1, 1, 0])):
        err = 1 - expit(draws @ np.array(x, dtype=float))
        est.append({"condition": cond, "error_rate_typical_participant": err.mean(),
                    "ci_low": np.quantile(err, .025), "ci_high": np.quantile(err, .975)})
    out["bayes_error_rates"] = pd.DataFrame(est)
    out["bayes_vcp"] = pd.DataFrame({"component": list(mod.vcp_names), "post_mean_log_sd": res.vcp_mean,
                                     "sd_of_random_effect": np.exp(res.vcp_mean)})

    gee = smf.gee("accuracy ~ d_incon + d_neu", groups="participant_number", data=d,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    ci = gee.conf_int()
    g_rows = []
    for nm in gee.params.index:
        g_rows.append({"term": nm, "logit": gee.params[nm], "se_robust": gee.bse[nm], "p": gee.pvalues[nm],
                       "odds_ratio": np.exp(gee.params[nm]), "or_ci_low": np.exp(ci.loc[nm, 0]),
                       "or_ci_high": np.exp(ci.loc[nm, 1]),
                       "odds_ratio_of_error": np.exp(-gee.params[nm]),
                       "oe_ci_low": np.exp(-ci.loc[nm, 1]), "oe_ci_high": np.exp(-ci.loc[nm, 0])})
    out["gee"] = pd.DataFrame(g_rows)
    return out


# --------------------------------------------------------------------------- #
# Section 5: effect sizes
# --------------------------------------------------------------------------- #
def participant_effects(rt_data: pd.DataFrame) -> pd.DataFrame:
    m = rt_data.groupby(["participant_number", "condition"])["rt_ms"].mean().unstack()
    m["flanker_effect_ms"] = m["incon"] - m["con"]
    return m


def model_implied_variance(res, spec_index: int, condition: str) -> float:
    """Marginal variance of one observation in `condition` under the fitted model."""
    x = {"con": (1, 0, 0), "neu": (1, 0, 1), "incon": (1, 1, 0)}[condition]
    cov = np.atleast_2d(np.asarray(res.cov_re))
    if spec_index == 0:                       # correlated slopes: full 3x3 covariance
        xv = np.array(x, dtype=float)
        return float(xv @ cov @ xv + res.scale)
    var = float(cov[0, 0]) + float(res.scale)
    if spec_index == 1:                       # uncorrelated: add slope variances that apply
        names = list(res.model.exog_vc.names)
        for nm, v in zip(names, np.asarray(res.vcomp)):
            if (nm == "incon" and condition == "incon") or (nm == "neu" and condition == "neu"):
                var += float(v)
    return var


def effect_sizes(rt_data: pd.DataFrame, rt_fit: dict, boot: pd.DataFrame | None, seed: int = 0) -> dict:
    eff = participant_effects(rt_data)["flanker_effect_ms"].dropna()
    n = len(eff)
    mean, sd = float(eff.mean()), float(eff.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = t_dist.ppf(0.975, n - 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(cfg.DZ_BOOTSTRAP_DRAWS, n))
    samp = eff.values[idx]
    dz_boot = samp.mean(axis=1) / samp.std(axis=1, ddof=1)
    tt = ttest_1samp(eff.values, 0.0)
    res, si = rt_fit["res"], rt_fit["spec_index"]
    b = float(res.fe_params["d_incon"])
    v_con, v_inc = model_implied_variance(res, si, "con"), model_implied_variance(res, si, "incon")
    d_model = b / np.sqrt((v_con + v_inc) / 2)
    wald = wald_contrasts(res).set_index("contrast").loc["incon - con"]
    out = {
        "n_participants": int(n),
        "flanker_effect_ms_model": float(wald["estimate"]),
        "flanker_effect_ms_model_ci_wald": [float(wald["ci_low"]), float(wald["ci_high"])],
        "flanker_effect_ms_model_se": float(wald["se"]),
        "flanker_effect_ms_participant_mean": mean,
        "flanker_effect_ms_participant_mean_ci_t": [mean - tcrit * se, mean + tcrit * se],
        "sd_of_participant_effects_ms": sd,
        "d_z": mean / sd,
        "d_z_ci_bootstrap": [float(np.quantile(dz_boot, .025)), float(np.quantile(dz_boot, .975))],
        "paired_t": float(tt.statistic), "paired_t_df": int(n - 1), "paired_t_p": float(tt.pvalue),
        "d_model_based": float(d_model),
        "model_spec_used": SPECS[si]["name"],
    }
    if boot is not None and len(boot):
        q = boot["incon - con"].quantile([.025, .975])
        out["flanker_effect_ms_model_ci_cluster_bootstrap"] = [float(q.iloc[0]), float(q.iloc[1])]
        out["bootstrap_draws_ok"] = int(len(boot))
        out["bootstrap_draws_failed"] = int(boot.attrs.get("failed", 0))
    return out
