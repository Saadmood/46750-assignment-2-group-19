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
         "pen": ("γ", "penalty γ per expected DKK missing", False),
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


def best_tail(df, fam):
    """The model of a family with the lowest out-of-sample CVaR90 of the cost (the most useful one for the tail)."""
    d = df[(df["family"] == fam) & df["oos CVaR90[cost]"].notna()]
    return None if d.empty else d.loc[d["oos CVaR90[cost]"].idxmin()]


def same_as(df, row, ref_kind, tol=1e-3):
    """True when a model's out-of-sample E[cost] and CVaR90 equal those of DP / SDP^E (same dispatch: not worth a line)."""
    r = df[df["model"] == ref_name(df, ref_kind)]
    return bool(len(r)) and all(abs(row[k] - r[k].iloc[0]) < tol for k in ("oos E[cost]", "oos CVaR90[cost]"))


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
    fams = [f for f in FAMS if
            df.loc[df["family"] == f, "oos E[cost]"].notna().sum() >= 2]
    rows = [("E[cost]", "expected cost\n(DKK/day)"), ("CVaR90[cost]", "CVaR$_{90}$ of the cost\n(DKK/day)"),
            ("P(any IR violated)", "days on which at least\none member loses (share)")]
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
            if key == "P(any IR violated)" and fam in ("cc", "cc_ir"):
                ax.plot(x, x, color=INK2, lw=1, label="target ε")
            if key == "P(any IR violated)":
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


def fig_tradeoff(df, out):
    """Cost of the protection against what it buys, out of sample: expected community cost against the share of days on
    which a member loses (left) and on which the manager is in deficit (right). One point per distinct outcome; models
    whose outcome equals that of SDP^E are listed in the title instead of drawn on top of it."""
    pts, merged = [], []
    for k in ("DP", "SDPE"):
        r = df[df["model"] == ref_name(df, k)]
        if len(r):
            pts.append((k, "", r.iloc[0]))
    keys = ("oos E[cost]", "oos P(any IR violated)", "oos P(deficit)")
    for fam in FAMS:
        d = df[(df["family"] == fam) & df["oos E[cost]"].notna()].sort_values("value")
        groups = {}
        for _, r in d.iterrows():
            groups.setdefault(tuple(round(r[k], 3) for k in keys), []).append(r)
        for rows in groups.values():
            r = rows[0]
            txt = f"{PARAM[fam][0]}=" + ",".join(f"{x['value']:g}" for x in rows)
            if same_as(df, r, "SDPE") and abs(r["oos P(any IR violated)"] - df.loc[df.model == ref_name(df, "SDPE"),
                                                                                  "oos P(any IR violated)"].iloc[0]) < 1e-3:
                merged.append(f"{LAB[fam]} ({txt})")
                continue
            pts.append((fam, txt, r))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, key, lab in ((axes[0], "oos P(any IR violated)", "days on which at least one member loses (%)"),
                         (axes[1], "oos P(deficit)", "days on which the manager is in deficit (%)")):
        for fam in FAMS:
            d = [r for f, _, r in pts if f == fam]
            if len(d) > 1:
                ax.plot([100 * r[key] for r in d], [r["oos E[cost]"] for r in d], color=COL[fam], lw=1, alpha=0.5)
        labelled = set()
        for n, (fam, txt, r) in enumerate(pts):
            mk = "D" if fam in ("DP", "SDPE") else "o"
            ax.scatter(100 * r[key], r["oos E[cost]"], s=55, marker=mk, color=COL[fam], zorder=3,
                       label=LAB[fam] if fam not in labelled else None)
            labelled.add(fam)
            if txt:
                ax.annotate(txt, (100 * r[key], r["oos E[cost]"]), textcoords="offset points",
                            xytext=(6, 6 if n % 2 else -11), fontsize=7, color=COL[fam])
        ax.set_xlabel(lab)
    axes[0].set_ylabel("expected community cost out of sample (DKK/day)")
    axes[0].annotate("better", xy=(0.03, 0.05), xytext=(0.18, 0.2), xycoords="axes fraction", fontsize=8, color=INK2,
                     arrowprops=dict(arrowstyle="->", color=INK2))
    axes[1].legend(fontsize=7.5, loc="upper left")
    title = "What protection costs and what it buys (out of sample, 100 days)"
    if merged:
        title += "\nsame outcome as SDP$^E$: " + "; ".join(merged)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out, "q3r_tradeoff")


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
    models, hidden = [(ref_name(df, "DP"), "DP"), (ref_name(df, "SDPE"), "SDPE")], []
    for fam in FAMS:
        s = best_tail(df, fam)
        if s is None:
            continue
        if same_as(df, s, "SDPE") or same_as(df, s, "DP"):
            hidden.append(LAB[fam])                 # same out-of-sample distribution as a reference: no extra line
        else:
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
    ax.legend(loc="lower right", fontsize=7.5, title=("same distribution as DP or SDP$^E$: " + ", ".join(hidden))
              if hidden else None, title_fontsize=7)
    save(fig, out, "q3r_cost_ecdf")


def fig_ir_members(df, folder, out):
    models = [(ref_name(df, "SDPE"), "SDPE")] + [(best_tail(df, f)["model"], f) for f in ("cc", "cc_ir", "cvar_ir", "pen", "cvar")
                                                  if best_tail(df, f) is not None]
    tabs = {}
    for m, k in models:
        f = folder / f"members_{m}.csv"
        if m and f.exists():
            tabs[(m, k)] = pd.read_csv(f).set_index("member")["prob_ir_violated"]
    if not tabs:
        return
    p = pd.DataFrame({m: t for (m, _), t in tabs.items()})
    ref = models[0][0]
    if ref in p:                                  # drop the models whose members lose exactly as under SDP^E
        dup = [m for m in p.columns if m != ref and np.allclose(p[m].to_numpy(), p[ref].to_numpy())]
        p = p.drop(columns=dup)
        tabs = {k: v for k, v in tabs.items() if k[0] not in dup}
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
    ax.set_xlabel("out-of-sample days on which the member loses\nagainst its outside option (%)")
    ax.set_title("Who the protection protects", loc="left", pad=48)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, fontsize=7.5, borderaxespad=0.2)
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
        lim = max(np.nanmax(np.abs(A[p])) if np.isfinite(A[p]).any() else 0.0, 1.0)   # |x| < 1 DKK stays pale
        ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(alphas)):
            for j in range(len(kappas)):
                if np.isfinite(A[p, i, j]):
                    v = 0.0 if abs(A[p, i, j]) < 5e-3 else A[p, i, j]
                    txt = f"{v:+.2f}" + (f"\n{best_lab[i, j]}" if p == 1 else "")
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
    ap.add_argument("--n", type=int, default=5, help="N of the risk sweeps (5 = the report's figures)")
    ap.add_argument("--rec-n", type=int, default=5, help="N of the recommendation grid")
    ap.add_argument("--results", default=str(RES), help="results/q3 folder (default: the repository's)")
    args = ap.parse_args()
    RES = Path(args.results)
    # the report uses N = 5: other N go to their own folder so that they never overwrite the report's figures
    out = RES / "figures" if args.n == 5 else RES / "figures" / f"N{args.n}"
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
        fig_tradeoff(df, out)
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