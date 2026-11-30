"""Question 3 (risk-neutral part): figures and statistics from the saved results.

Reads only what q3_run.py wrote under results/q3/ (no solver needed) and writes
    results/q3/figures/*.pdf and *.png     the report figures
    results/q3/figures/vss_paired_test.csv  paired comparison of each SDP^E against DP on the common out-of-sample set
    results/q3/figures/ir_by_member.csv     IR out of sample, member by member (expected gain, worst gain, frequency)

Usage (from the repository root):  python -m src.q3_figures
        (after `python q3_run.py compare --ns 5,10` and `python q3_run.py nstudy --ns 1,2,3,5,10`)
Sign convention: the figures show the community COST (= - welfare, DKK/day); lower is better.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results" / "q3"     # src/ -> repository root
FIG = RES / "figures"
VARIANT = "bb_ir"

# validated categorical slots (fixed order): DP, SDP^E(5), SDP^E(10); violet for the N study
COL = {"DP": "#257de0", "SDPE_N5": "#f47230", "SDPE_N10": "#00b894"}
LAB = {"DP": "DP (θ = 1)", "SDPE_N5": r"SDP$^E$, N = 5", "SDPE_N10": r"SDP$^E$, N = 10"}
VIOLET, INK, INK2, GRID = "#6a4ce2", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print("  wrote", FIG / f"{name}.pdf")


def ecdf(ax, values, key, **kw):
    v = np.sort(np.asarray(values))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COL[key], label=LAB[key], **kw)


# --------------------------------------------------------------------------------------------- data
def load():
    folder = RES / "compare" / VARIANT
    dist = pd.read_csv(folder / "out_of_sample_distributions.csv")
    dist["cost"] = -dist["welfare"]
    models = [m for m in COL if m in dist["model"].unique()]
    members = {m: pd.read_csv(folder / f"members_{m}.csv").set_index("member") for m in models}
    nstudy = pd.read_csv(RES / "nstudy" / VARIANT / "nstudy.csv")
    prices = {p.stem: json.loads(p.read_text()) for p in (RES / "prices").glob("*.json")}
    return dist, models, members, nstudy, prices


# --------------------------------------------------------------------------------------------- statistics
def paired_test(dist, models):
    """VSS out of sample with common random numbers: per-scenario differences cost_DP - cost_SDP (> 0: SDP better)."""
    c = dist.pivot(index="scenario", columns="model", values="cost")
    rows = []
    for m in models:
        if m == "DP":
            continue
        d = c["DP"] - c[m]
        n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
        h = stats.t.ppf(0.975, n - 1) * se
        rows.append(dict(model=m, n_scenarios=n, VSS_mean=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h,
                         sd=d.std(ddof=1), t_test_p=stats.ttest_rel(c["DP"], c[m]).pvalue,
                         wilcoxon_p=stats.wilcoxon(d).pvalue, share_SDP_better=(d > 1e-6).mean(),
                         share_SDP_worse=(d < -1e-6).mean(), largest_gain=d.max(), largest_loss=d.min()))
    out = pd.DataFrame(rows).set_index("model")
    out.to_csv(FIG / "vss_paired_test.csv")
    return out, c


def ir_table(members):
    t = pd.concat(members, axis=1)
    t.to_csv(FIG / "ir_by_member.csv")
    return t


# --------------------------------------------------------------------------------------------- figures
def fig_convergence(nstudy, prices):
    """In-sample vs out-of-sample expected cost of SDP^E(N), against DP out of sample."""
    dp_oos = None
    cmp = pd.read_csv(RES / "compare" / VARIANT / "comparison.csv", index_col=0)
    if "DP | out-of-sample" in cmp.index:
        dp_oos = -cmp.loc["DP | out-of-sample", "E[welfare]"]
    n = nstudy["N"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    ax.plot(n, -nstudy["oos_E_welfare"], color=VIOLET, marker="o", ms=6, label="out of sample (100 scenarios)")
    ax.plot(n, -nstudy["in_E_welfare"], color=VIOLET, ls="--", marker="o", ms=6, mfc="white",
            label="in sample (the N scenarios solved)")
    if dp_oos is not None:
        ax.axhline(dp_oos, color=COL["DP"], ls=":", lw=1.5, label="DP, out of sample")
    for _, r in nstudy.iterrows():
        if str(r["status"]).startswith("time limit"):
            gap = prices.get(f"SDPE_{VARIANT}_N{int(r['N'])}", {}).get("mip_gap")
            if gap is not None:
                ax.annotate(f"gap {100 * gap:.1f} %", (r["N"], -r["in_E_welfare"]), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(n)
    ax.set_xlim(n.min() - 0.6, n.max() + 0.6)
    ax.set_xlabel("number of in-sample scenarios N")
    ax.set_ylabel("expected community cost (DKK/day)")
    ax.set_title(r"SDP$^E$: the in-sample and out-of-sample costs meet at N = 10", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "q3_convergence_N")


def fig_cost_distribution(c, models):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for m in models:
        ecdf(ax, c[m], m)
        q = np.quantile(c[m], 0.95)
    ax.set_xlabel("daily community cost out of sample (DKK)")
    ax.set_ylabel("share of scenarios ≤ cost")
    ax.set_title("Out-of-sample cost distribution (100 common scenarios)", loc="left")
    ax.axhline(0.95, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0], 0.955, " 95 %", fontsize=7.5, color=INK2, va="bottom")
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "q3_cost_ecdf")


def fig_paired(c, models, test):
    """Per-scenario saving of each SDP^E against DP on the same scenario (common random numbers)."""
    sdp = [m for m in models if m != "DP"]
    fig, ax = plt.subplots(figsize=(5.6, 2.6 + 0.4 * len(sdp)))
    rng = np.random.default_rng(0)
    for k, m in enumerate(sdp):
        d = (c["DP"] - c[m]).to_numpy()
        ax.scatter(d, k + rng.uniform(-0.18, 0.18, len(d)), s=14, color=COL[m], alpha=0.75, edgecolor="white",
                   linewidth=0.4, label=LAB[m])
        r = test.loc[m]
        ax.errorbar(r["VSS_mean"], k + 0.34, xerr=[[r["VSS_mean"] - r["ci95_low"]], [r["ci95_high"] - r["VSS_mean"]]],
                    fmt="D", color=INK, ms=5, capsize=3, lw=1.2)
        ax.annotate(f"mean {r['VSS_mean']:+.2f} DKK/day, 95 % CI [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]",
                    (r["ci95_high"], k + 0.34), textcoords="offset points", xytext=(6, -3), fontsize=7.5, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(sdp)), [LAB[m] for m in sdp])
    ax.set_ylim(-0.5, len(sdp) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("cost of DP − cost of SDP$^E$ on the same scenario (DKK/day; > 0: SDP$^E$ better)")
    ax.set_title("Value of the stochastic solution, scenario by scenario", loc="left")
    save(fig, "q3_vss_paired")


def fig_budget(dist, models):
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for m in models:
        ecdf(ax, dist.loc[dist.model == m, "budget_surplus"], m)
    ax.axvline(0, color=INK2, lw=1)
    ax.text(0, 0.02, " balance", fontsize=7.5, color=INK2)
    ax.set_xlabel("daily budget surplus of the manager out of sample (DKK; < 0: deficit)")
    ax.set_ylabel("share of scenarios ≤ surplus")
    ax.set_title("Budget balance holds in expectation in sample, not day by day", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "q3_budget_ecdf")


def fig_ir(table, models):
    """Frequency of IR violations out of sample, for the members that lose in at least one scenario."""
    p = pd.DataFrame({m: table[(m, "prob_ir_violated")] for m in models})
    p = p[(p > 0).any(axis=1)]
    if p.empty:
        return
    fig, ax = plt.subplots(figsize=(5.6, 0.9 + 0.42 * len(p) * len(models) / 2))
    h = 0.8 / len(models)
    for k, m in enumerate(models):
        y = np.arange(len(p)) + (k - (len(models) - 1) / 2) * h
        ax.barh(y, 100 * p[m], height=h * 0.9, color=COL[m], label=LAB[m])
    ax.set_yticks(range(len(p)), p.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("out-of-sample scenarios in which the member loses against its individual contract (%)")
    ax.set_title("IR in expectation: who loses, and how often", loc="left", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models), fontsize=8, borderaxespad=0.2)
    save(fig, "q3_ir_members")


def fig_computation(nstudy, prices):
    """Model size and solve time against N: two panels, one scale each."""
    n = nstudy["N"].to_numpy()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.4, 2.8))
    a1.plot(n, nstudy["binaries"], color=VIOLET, marker="o", ms=6)
    a1.set_xticks(n)
    a1.set_xlabel("N")
    a1.set_ylabel("binary variables")
    a1.set_title("Model size", loc="left")
    tl = nstudy["status"].str.startswith("time limit").to_numpy()
    a2.plot(n, nstudy["solve_time_s"], color=VIOLET, lw=1.2)
    a2.scatter(n[~tl], nstudy["solve_time_s"][~tl], color=VIOLET, s=36, zorder=3, label="optimal (gap ≤ 0.5 %)")
    a2.scatter(n[tl], nstudy["solve_time_s"][tl], facecolor="white", edgecolor=VIOLET, linewidth=1.5, s=36, zorder=3,
               label="time limit reached")
    for x, r in zip(n, nstudy.itertuples()):
        gap = prices.get(f"SDPE_{VARIANT}_N{x}", {}).get("mip_gap")
        if gap is not None:
            a2.annotate(f"{100 * gap:.1f} %", (x, r.solve_time_s), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color=INK2)
    a2.set_yscale("log")
    a2.set_xticks(n)
    a2.set_xlim(n.min() - 0.8, n.max() + 0.8)
    a2.set_ylim(top=nstudy["solve_time_s"].max() * 3)
    a2.set_xlabel("N")
    a2.set_ylabel("solve time (s, log scale)")
    a2.set_title("Solve time (labels: final gap)", loc="left")
    a2.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "q3_computation")


def main():
    dist, models, members, nstudy, prices = load()
    FIG.mkdir(parents=True, exist_ok=True)
    test, c = paired_test(dist, models)
    table = ir_table(members)
    print("Paired out-of-sample comparison with DP (VSS > 0: SDP^E cheaper):")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(test)
    fig_convergence(nstudy, prices)
    fig_cost_distribution(c, models)
    fig_paired(c, models, test)
    fig_budget(dist, models)
    fig_ir(table, models)
    fig_computation(nstudy, prices)


if __name__ == "__main__":
    main()
