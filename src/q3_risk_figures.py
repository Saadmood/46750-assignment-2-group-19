"""Question 3 (risk management): figures and tables from the saved results of `q3_run.py risk` and `q3_run.py recommend`.

Reads only what q3_run.py wrote (no solver needed) and writes results/q3/figures/:
    q3r_sensitivity.pdf       the mandatory sensitivity study: expected cost, CVaR of the cost and violation frequency
                              against the protection parameter of each family (w, epsilon, delta), in and out of sample
    q3r_frontier.pdf          trade-off: expected cost against CVaR_90 of the cost, one curve per family
    q3r_cost_ecdf.pdf         out-of-sample cost distribution of DP, SDP^E and the most protective model of each family
    q3r_ir_members.pdf        who is protected: out-of-sample frequency of IR violations per member
    q3r_worst_scenarios.pdf   the tail traced back to the draws: theta of every member in the 10 worst scenarios of SDP^E
    q3r_recommendation.pdf    penalty alpha x uncertainty kappa: value of the stochastic solution, of the risk-aware models
    risk_summary.csv, recommendation.csv

Usage (repository root):  python -m src.q3_risk_figures --variant bb_ir --n 10 --rec-n 5
Conventions: cost = community cost = - welfare (DKK/day, lower is better); violation = manager in deficit OR at least one
member worse off than in its outside option; CVaR_90 = mean of the worst 10 % of the scenarios.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parent.parent / "results" / "q3"

# same palette as q3_figures.py for DP and SDP^E; one colour per risk family
COL = {"DP": "#257de0", "SDPE": "#f47230", "cvar": "#6a4ce2", "cc": "#00b894", "cvar_ir": "#d63384", "cc_ir": "#0e8a6e",
       "pen": "#b8860b", "es": "#444444"}
LAB = {"DP": "DP (θ = 1)", "SDPE": r"SDP$^E$", "cvar": r"SDP$^{CVaR}$", "cc": r"SDP$^{CC}$", "cvar_ir": r"SDP$^{CVaR\text{-}c}$",
       "cc_ir": r"SDP$^{CC,IR}$", "pen": r"SDP$^{pen}$", "es": r"SDP$^{ES}$"}
PARAM = {"cvar": ("w", "CVaR weight w in (1-w) E + w CVaR$_{90}$", False),
         "cc": ("ε", "allowed violation probability ε", True),
         "cvar_ir": ("δ", "bound δ on CVaR of the DKK missing", True),
         "cc_ir": ("ε", "allowed IR-violation probability ε", True),
         "pen": ("ρ", "penalty ρ per expected DKK missing", False),
         "es": ("", "every scenario", False)}
FAMS = ("cvar", "pen", "cc", "cc_ir", "cvar_ir")      # True: protection grows when the value decreases
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}")
    plt.close(fig)
    print("  wrote", folder / f"{name}.pdf")


# --------------------------------------------------------------------------------------------- data
def load_sweeps(folder: Path) -> pd.DataFrame:
    """All sweep_<family>.csv of one (variant, N); the reference rows (DP, SDP^E) are kept once."""
    parts = [pd.read_csv(f) for f in sorted(folder.glob("sweep_*.csv"))]
    if not parts:
        raise FileNotFoundError(f"no sweep_*.csv in {folder}: run `python q3_run.py risk ...` first")
    df = pd.concat(parts, ignore_index=True)
    ref = df[df["family"] == "reference"].drop_duplicates("model")
    return pd.concat([ref, df[df["family"] != "reference"]], ignore_index=True)


def ref_name(df, kind):
    m = df.loc[(df["family"] == "reference") & df["model"].str.startswith(kind), "model"]
    return m.iloc[0] if len(m) else None


def dist(folder, model, sample="out-of-sample"):
    f = folder / f"dist_{model}_{sample}.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["cost"] = -d["welfare"]
    return d


def strongest(df, fam):
    """The most protective solved model of a family (largest w; smallest epsilon or delta)."""
    d = df[(df["family"] == fam) & df["oos E[cost]"].notna()]
    if d.empty:
        return None
    return d.sort_values("value", ascending=PARAM[fam][2]).iloc[0]


# --------------------------------------------------------------------------------------------- figures
def fig_sensitivity(df, out):
    """Rows: E[cost], CVaR90[cost], P(violation); one column per family; x = its protection parameter.
    Hollow dashed = in sample (what the model targets), filled solid = out of sample (what it achieves)."""
    fams = [f for f in FAMS if (df["family"] == f).any() and
            df.loc[df["family"] == f, "oos E[cost]"].notna().any()]
    rows = [("E[cost]", "expected cost\n(DKK/day)"), ("CVaR90[cost]", "CVaR$_{90}$ of the cost\n(DKK/day)"),
            ("P(violation)", "scenarios with a deficit\nor an IR loss (share)")]
    fig, axes = plt.subplots(len(rows), len(fams), figsize=(3.2 * len(fams) + 0.6, 7.2), sharex="col", squeeze=False)
    refs = {k: df[df["model"] == ref_name(df, k)] for k in ("DP", "SDPE")}
    for j, fam in enumerate(fams):
        d = df[df["family"] == fam].sort_values("value")
        x = d["value"].to_numpy()
        for i, (key, lab) in enumerate(rows):
            ax = axes[i][j]
            ax.plot(x, d[f"in {key}"], ls="--", marker="o", mfc="white", color=COL[fam], label="in sample (targeted)")
            ax.plot(x, d[f"oos {key}"], marker="o", color=COL[fam], label="out of sample (achieved)")
            for k, r in refs.items():
                if len(r) and f"oos {key}" in r and np.isfinite(r[f"oos {key}"].iloc[0]):
                    ax.axhline(r[f"oos {key}"].iloc[0], color=COL[k], ls=":", lw=1.3, label=f"{LAB[k]}, out of sample")
            if key == "P(violation)" and fam == "cc":
                ax.plot(x, x, color=INK2, lw=1, label="target ε")
            if key == "P(violation)":
                ax.set_ylim(-0.04, 1.04)
            if j == 0:
                ax.set_ylabel(lab)
            if i == 0:
                ax.set_title(LAB[fam], loc="left")
            if i == len(rows) - 1:
                ax.set_xlabel(PARAM[fam][1])
            if PARAM[fam][2]:
                ax.invert_xaxis() if i == 0 else None          # shared x: protection increases to the right
        for r_, st in d.iterrows():
            if str(st["status"]).startswith("time limit"):
                axes[0][j].annotate(f"gap {100 * st['gap']:.1f}%", (st["value"], st["oos E[cost]"]), textcoords="offset points",
                                    xytext=(0, 8), ha="center", fontsize=7, color=INK2)
    h, l = axes[-1][0].get_legend_handles_labels()
    for ax in axes[-1][1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("What each level of protection costs and buys, in and out of sample (protection increases →)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    save(fig, out, "q3r_sensitivity")


def fig_frontier(df, out):
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for k in ("DP", "SDPE"):
        r = df[df["model"] == ref_name(df, k)]
        if len(r):
            ax.scatter(r["oos E[cost]"], r["oos CVaR90[cost]"], s=60, marker="D", color=COL[k], zorder=4, label=LAB[k])
    for fam in FAMS:
        d = df[(df["family"] == fam) & df["oos E[cost]"].notna()].sort_values("value")
        if d.empty:
            continue
        ax.plot(d["oos E[cost]"], d["oos CVaR90[cost]"], marker="o", color=COL[fam], label=f"{LAB[fam]}, out of sample")
        ax.plot(d["in E[cost]"], d["in CVaR90[cost]"], marker="o", mfc="white", ls="--", lw=1, color=COL[fam], alpha=0.7)
        for _, r in d.iterrows():
            ax.annotate(f"{PARAM[fam][0]}={r['value']:g}", (r["oos E[cost]"], r["oos CVaR90[cost]"]), textcoords="offset points",
                        xytext=(5, 3), fontsize=7, color=COL[fam])
    ax.set_xlabel("expected community cost (DKK/day)")
    ax.set_ylabel("CVaR$_{90}$ of the cost (DKK/day)")
    ax.set_title("Mean against tail: the exchange rate between them (dashed: in sample)", loc="left")
    ax.legend(fontsize=8, loc="best")
    save(fig, out, "q3r_frontier")


def fig_cost_ecdf(df, folder, out):
    models = [(ref_name(df, "DP"), "DP"), (ref_name(df, "SDPE"), "SDPE")]
    for fam in FAMS:
        s = strongest(df, fam)
        if s is not None:
            models.append((s["model"], fam))
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    for m, k in models:
        d = dist(folder, m) if m else None
        if d is None:
            continue
        v = np.sort(d["cost"].to_numpy())
        lab = LAB[k] if k in ("DP", "SDPE") else f"{LAB[k]}, {PARAM[k][0]} = {df.loc[df.model == m, 'value'].iloc[0]:g}"
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COL[k], label=lab)
        cv = df.loc[df.model == m, "oos CVaR90[cost]"].iloc[0]
        ax.plot([cv], [1.03], marker="v", color=COL[k], ms=7, clip_on=False)
    ax.axhline(0.9, color=INK2, lw=0.8, ls=":")
    ax.text(ax.get_xlim()[0], 0.905, " 90 % (triangles: CVaR$_{90}$)", fontsize=7.5, color=INK2, va="bottom")
    ax.set_xlabel("daily community cost out of sample (DKK)")
    ax.set_ylabel("share of scenarios ≤ cost")
    ax.set_title("Out-of-sample cost: what the risk-aware prices change in the tail", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, out, "q3r_cost_ecdf")


def fig_ir_members(df, folder, out):
    models = [(ref_name(df, "SDPE"), "SDPE")] + [(strongest(df, f)["model"], f) for f in ("cc", "cc_ir", "cvar_ir", "pen", "cvar")
                                                  if strongest(df, f) is not None]
    tabs = {}
    for m, k in models:
        f = folder / f"members_{m}.csv"
        if m and f.exists():
            tabs[(m, k)] = pd.read_csv(f).set_index("member")["prob_ir_violated"]
    if not tabs:
        return
    p = pd.DataFrame({m: t for (m, _), t in tabs.items()})
    p = p[(p > 0).any(axis=1)]
    if p.empty:
        print("  no member ever loses against its outside option out of sample: q3r_ir_members skipped")
        return
    fig, ax = plt.subplots(figsize=(5.8, 1.0 + 0.32 * len(p) * len(tabs)))
    h = 0.8 / len(tabs)
    for k, ((m, fam), _) in enumerate(tabs.items()):
        y = np.arange(len(p)) + (k - (len(tabs) - 1) / 2) * h
        ax.barh(y, 100 * p[m], height=h * 0.9, color=COL[fam], label=LAB[fam] if fam == "SDPE" else
                f"{LAB[fam]}, {PARAM[fam][0]} = {df.loc[df.model == m, 'value'].iloc[0]:g}")
    ax.set_yticks(range(len(p)), p.index)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("out-of-sample scenarios in which the member loses against its outside option (%)")
    ax.set_title("Who the protection protects", loc="left", pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, borderaxespad=0.2)
    save(fig, out, "q3r_ir_members")


def fig_worst_scenarios(df, folder, out, k=10, scen_file="base_d1_out_of_sample.json"):
    """The tail of SDP^E traced back to the draws: theta of every member in its k most expensive scenarios."""
    m = ref_name(df, "SDPE")
    d = dist(folder, m) if m else None
    f = RES / "scenarios" / scen_file
    if d is None or not f.exists():
        return
    scen = {str(s["id"]): s["theta"]["profile"] for s in json.loads(f.read_text())["scenarios"]}
    worst = d.sort_values("cost", ascending=False).head(k)
    ids = list(next(iter(scen.values())))
    th = np.array([[scen[str(s)][i] for s in worst["scenario"]] for i in ids])
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(6.2, 1.6 + 0.24 * len(ids)), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1, 3.2]))
    med = d["cost"].median()
    a0.bar(range(k), worst["cost"] - med, color=COL["SDPE"])
    a0.set_ylabel("cost − median\n(DKK)")
    a0.set_title(r"The 10 most expensive out-of-sample days of SDP$^E$, and the draws behind them", loc="left")
    im = a1.imshow(th, aspect="auto", cmap="RdBu", vmin=0.8, vmax=1.2, interpolation="nearest")
    a1.set_yticks(range(len(ids)), ids, fontsize=7.5)
    a1.set_xticks(range(k), [str(s) for s in worst["scenario"]], fontsize=7.5)
    a1.grid(False)
    cb = fig.colorbar(im, ax=[a0, a1], shrink=0.7, pad=0.02)
    cb.ax.set_title("θ", fontsize=9)
    a1.set_xlabel("out-of-sample scenario (id), most expensive first   —   θ < 1 (red): the member needs MORE energy than declared")
    save(fig, out, "q3r_worst_scenarios")


def fig_recommendation(grid: pd.DataFrame, out):
    """alpha x kappa: (a) VSS of SDP^E against DP, (b) CVaR90 reduction of the best risk-aware model against SDP^E,
    (c) what that model gives up in expected cost. Out of sample; grey cells were not run (cross design)."""
    g = grid.copy()
    alphas, kappas = sorted(g["alpha"].unique()), sorted(g["kappa"].unique())
    def cell(a, k, fam):
        r = g[(g.alpha == a) & (g.kappa == k) & (g.family == fam)]
        return r.iloc[0] if len(r) and np.isfinite(r["oos E[cost]"].iloc[0]) else None
    A = np.full((3, len(alphas), len(kappas)), np.nan)
    best_lab = np.full((len(alphas), len(kappas)), "", dtype=object)
    rows = []
    for i, a in enumerate(alphas):
        for j, k in enumerate(kappas):
            dp, e = cell(a, k, "DP"), cell(a, k, "SDPE")
            risk = g[(g.alpha == a) & (g.kappa == k) & ~g.family.isin(["DP", "SDPE"]) & g["oos E[cost]"].notna()]
            if dp is not None and e is not None:
                A[0, i, j] = dp["oos E[cost]"] - e["oos E[cost]"]
            if e is not None and len(risk):
                b = risk.loc[risk["oos CVaR90[cost]"].idxmin()]
                A[1, i, j] = e["oos CVaR90[cost]"] - b["oos CVaR90[cost]"]
                A[2, i, j] = b["oos E[cost]"] - e["oos E[cost]"]
                best_lab[i, j] = f"{b['family']}" + (f" {b['value']:g}" if np.isfinite(b["value"]) else "")
                rows.append(dict(alpha=a, kappa=k, VSS=A[0, i, j], best_risk_model=b["model"],
                                 CVaR90_reduction=A[1, i, j], E_cost_increase=A[2, i, j],
                                 P_violation_SDPE=e["oos P(violation)"], P_violation_best=b["oos P(violation)"]))
    pd.DataFrame(rows).to_csv(out / "recommendation.csv", index=False)
    titles = ["(a) VSS: E[cost] DP − SDP$^E$", "(b) CVaR$_{90}$ saved by the best\nrisk-aware model vs SDP$^E$",
              "(c) expected cost it gives up"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 0.9 + 0.75 * len(alphas) + 1.2))
    for p, ax in enumerate(axes):
        M = np.ma.masked_invalid(A[p])
        cmap = plt.get_cmap("RdBu" if p < 2 else "RdBu_r").copy()
        cmap.set_bad("#eeeeee")
        lim = np.nanmax(np.abs(A[p])) if np.isfinite(A[p]).any() else 1.0
        ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(alphas)):
            for j in range(len(kappas)):
                if np.isfinite(A[p, i, j]):
                    txt = f"{A[p, i, j]:+.2f}" + (f"\n{best_lab[i, j]}" if p == 1 else "")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5)
        ax.set_xticks(range(len(kappas)), [f"{k:g}" for k in kappas])
        ax.set_yticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_xlabel("κ (2 = uniform θ; larger = members less uncertain)")
        ax.set_ylabel("penalty α (DKK/kWh)") if p == 0 else None
        ax.set_title(titles[p], loc="left", fontsize=9)
        ax.grid(False)
    fig.suptitle("When is protection worth it? Out of sample, DKK/day (> 0 in (a), (b): the more sophisticated model helps)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "q3r_recommendation")


# --------------------------------------------------------------------------------------------- main
def main():
    global RES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="bb_ir")
    ap.add_argument("--n", type=int, default=10, help="N of the risk sweeps")
    ap.add_argument("--rec-n", type=int, default=5, help="N of the recommendation grid")
    ap.add_argument("--results", default=str(RES), help="results/q3 folder (default: the repository's)")
    args = ap.parse_args()
    RES = Path(args.results)
    out = RES / "figures"
    out.mkdir(parents=True, exist_ok=True)
    folder = RES / "risk" / f"{args.variant}_N{args.n}"
    if folder.exists():
        df = load_sweeps(folder)
        keep = ["family", "value", "model", "status", "gap", "solve_time_s", "binaries"] + \
               [c for c in df.columns if c.startswith(("in ", "oos "))]
        df[keep].to_csv(out / "risk_summary.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_columns", 14, "display.precision", 3):
            print(df[["model", "status", "gap", "in E[cost]", "oos E[cost]", "in CVaR90[cost]", "oos CVaR90[cost]",
                      "in P(violation)", "oos P(violation)"]])
        fig_sensitivity(df, out)
        fig_frontier(df, out)
        fig_cost_ecdf(df, folder, out)
        fig_ir_members(df, folder, out)
        fig_worst_scenarios(df, folder, out)
    else:
        print("no risk sweep in", folder)
    gfile = RES / "recommend" / f"{args.variant}_N{args.rec_n}" / "grid.csv"
    if gfile.exists():
        fig_recommendation(pd.read_csv(gfile), out)
    else:
        print("no recommendation grid in", gfile)


if __name__ == "__main__":
    main()