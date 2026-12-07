"""
04_figures.py -- plan section 8: figures.

    python analysis/04_figures.py [--data PATH] [--label NAME]

Writes to results/<label>/:
  fig1_flanker_effect.png   (A) participant means + model estimates with 95 % CI, (B) RT distributions
  fig2_delta_plot.png       flanker effect across the RT distribution (quantile delta plot)
  fig3_accuracy.png         error rate per condition (participants + model estimate)
Condition colours are fixed (config.COLOURS) so a condition never changes colour between figures.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

import common
import config as cfg
import pipeline as pl

ORDER = ["con", "neu", "incon"]
NAMES = {"con": "congruent", "neu": "neutral", "incon": "incongruent"}


def style():
    plt.rcParams.update({
        "figure.facecolor": cfg.SURFACE, "axes.facecolor": cfg.SURFACE, "savefig.facecolor": cfg.SURFACE,
        "axes.edgecolor": cfg.INK_SECONDARY, "axes.labelcolor": cfg.INK_SECONDARY,
        "xtick.color": cfg.INK_SECONDARY, "ytick.color": cfg.INK_SECONDARY, "text.color": cfg.INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "regular", "axes.titlelocation": "left", "legend.frameon": False,
    })


def footer(fig, label, text=""):
    msg = common.banner(label)
    if msg:
        fig.text(0.01, 0.005, msg, color="#b03a2e", fontsize=8, ha="left", va="bottom")
    if text:
        fig.text(0.99, 0.005, text, color=cfg.INK_SECONDARY, fontsize=8, ha="right", va="bottom")


def model_means(fit):
    b = fit["res"].fe_params
    v = fit["res"].cov_params().loc[b.index, b.index].values
    out = {}
    for c, x in (("con", [1, 0, 0]), ("neu", [1, 0, 1]), ("incon", [1, 1, 0])):
        x = np.array(x, float)
        m, se = float(x @ b.values), float(np.sqrt(x @ v @ x))
        out[c] = (m, m - 1.96 * se, m + 1.96 * se)
    return out


def fig1(rt, fit, label, out):
    pm = pl.participant_effects(rt)
    mm = model_means(fit)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})
    xs = np.arange(3)
    for _, r in pm.iterrows():
        a.plot(xs, [r[c] for c in ORDER], color="#c9c8c2", lw=0.7, zorder=1)
    rng = np.random.default_rng(1)
    for i, c in enumerate(ORDER):
        a.scatter(i + rng.uniform(-0.06, 0.06, len(pm)), pm[c], s=14, color=cfg.COLOURS[c], alpha=0.55,
                  linewidths=0, zorder=2)
        m, lo, hi = mm[c]
        a.vlines(i, lo, hi, color=cfg.INK, lw=2, zorder=3)
        a.scatter([i], [m], s=60, color=cfg.COLOURS[c], edgecolor=cfg.SURFACE, linewidths=1.5, zorder=4)
        a.annotate(f"{m:.0f} ms", (i, m), xytext=(10, -3), textcoords="offset points", fontsize=9, color=cfg.INK)
    a.set_xticks(xs, [NAMES[c] for c in ORDER])
    a.set_xlim(-0.4, 2.6)
    a.set_ylabel("Mean reaction time (ms)")
    a.set_title("A  Participants (thin lines) and model estimate (95% CI)")
    a.grid(axis="x", visible=False)

    allv = rt["rt_ms"]
    grid = np.linspace(max(allv.min() - 20, 0), np.quantile(allv, 0.995), 400)
    for c in ORDER:
        v = rt.loc[rt.condition == c, "rt_ms"].values
        dens = gaussian_kde(v)(grid)
        b.plot(grid, dens, color=cfg.COLOURS[c], lw=2, label=NAMES[c])
        b.axvline(np.mean(v), color=cfg.COLOURS[c], lw=0.8, ls=(0, (3, 3)))
    b.set_xlabel("Reaction time (ms), correct trials kept")
    b.set_ylabel("Density")
    b.set_yticks([])
    b.set_title("B  RT distributions (dashed = condition mean)")
    b.legend(loc="upper right")
    b.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig, label, f"model: {pl.SPECS[fit['spec_index']]['name']}")
    fig.savefig(out / "fig1_flanker_effect.png", dpi=200)
    plt.close(fig)


def fig2(rt, label, out):
    qs = np.arange(0.1, 0.91, 0.1)
    rows = []
    for pid, g in rt.groupby("participant_number"):
        qc = g.loc[g.condition == "con", "rt_ms"].quantile(qs).values
        qi = g.loc[g.condition == "incon", "rt_ms"].quantile(qs).values
        rows.append(np.vstack([(qc + qi) / 2, qi - qc]))
    arr = np.array(rows)                                  # participants x 2 x quantiles
    x, d = arr[:, 0, :].mean(0), arr[:, 1, :]
    m, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(len(d))
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=cfg.COLOURS["incon"], alpha=0.18, linewidth=0)
    ax.plot(x, m, color=cfg.COLOURS["incon"], lw=2, marker="o", ms=7, mec=cfg.SURFACE, mew=1.5)
    ax.axhline(0, color=cfg.INK_SECONDARY, lw=0.8)
    ax.set_xlabel("Mean RT of the two conditions at each decile (ms)")
    ax.set_ylabel("Incongruent - congruent (ms)")
    ax.set_title("Flanker effect across the RT distribution (deciles 10 to 90)")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig, label, "band = 95% CI across participants")
    fig.savefig(out / "fig2_delta_plot.png", dpi=200)
    plt.close(fig)


def fig3(acc, label, out, results_dir):
    per = acc.groupby(["participant_number", "condition"])["accuracy"].mean().unstack()
    err = 1 - per
    est_path = results_dir / "model_accuracy_bayes_error_rates.csv"
    est = pd.read_csv(est_path).set_index("condition") if est_path.exists() else None
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    rng = np.random.default_rng(2)
    for i, c in enumerate(ORDER):
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(err)), err[c] * 100, s=14, color=cfg.COLOURS[c], alpha=0.5, linewidths=0)
        if est is not None:
            m, lo, hi = (est.loc[c, k] * 100 for k in ("error_rate_typical_participant", "ci_low", "ci_high"))
        else:
            m = lo = hi = err[c].mean() * 100
        ax.vlines(i, lo, hi, color=cfg.INK, lw=2)
        ax.scatter([i], [m], s=60, color=cfg.COLOURS[c], edgecolor=cfg.SURFACE, linewidths=1.5, zorder=4)
        ax.annotate(f"{m:.1f}%", (i, m), xytext=(10, -3), textcoords="offset points", fontsize=9)
    ax.set_xticks(range(3), [NAMES[c] for c in ORDER])
    ax.set_xlim(-0.4, 2.6)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Error rate (%)")
    ax.set_title("Errors by condition (dots = participants)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    footer(fig, label, "marker + bar: model estimate for a typical participant, 95% interval" if est is not None else "")
    fig.savefig(out / "fig3_accuracy.png", dpi=200)
    plt.close(fig)


def main():
    args = common.parse_args(__doc__)
    df, label, out = common.setup(args)
    style()
    prep = pl.preprocess(df, upper="3sd")
    fit = pl.fit_rt_model(prep["rt_data"])
    fig1(prep["rt_data"], fit, label, out)
    fig2(prep["rt_data"], label, out)
    fig3(prep["acc_data"], label, out, out)
    print(f"Saved fig1_flanker_effect.png, fig2_delta_plot.png, fig3_accuracy.png to {out}")


if __name__ == "__main__":
    main()
