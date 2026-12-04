"""Figures for Question 2: dynamic pricing DP, step by step (cap only -> + budget balance -> + individual rationality).

Uses DynamicPricingModel of models_q2.py as it is, and the Q1 models (q1_model.py) as references.
Run from the folder that contains models_q2.py:

    python plots_q2.py                         # base case d1: the five variants below + figures G1-G5
    python plots_q2.py --time-limit 120        # time limit per MILP (s), default 300
    python plots_q2.py --ir-benchmark R        # individual rationality against R instead of I
    python plots_q2.py --variants cap BB       # only some variants
    python plots_q2.py --sweep beta --values 0.25 0.5 0.75 1.0    # G6: sensitivity (several MILPs per value: slow)
    python plots_q2.py --sweep f --values 1.0 1.3 1.6 2.0         # G6 on the cap tightness

Variants (one switch at a time, same data):
    DP^cap        cap only (no requirement on the payments)
    DP^BB         + budget balance:          sum_i sum_t x_t q_i,t = manager's cost at the meter
    DP^BB+IR      + individual rationality:  every member's cost <= its cost alone (I or R), hard
    DP^BB+IR,soft same, IR soft: the slack s_i is what member i would have to be paid -> blocking members
    DP^BB+IR,disc same, hard IR, but one price per member (price discrimination)

All metrics are recomputed EX POST from the members' dispatch, with the cost definition of Q1's model C
(meter cost = (p+a) P_imp - (p-b) P_exp + (alpha-a) exceedance, with P_imp/P_exp from the net community exchange),
so that every number is comparable with R, I and C. A non-zero "budget residual" for a BB variant means that the
budget-balance constraint inside models_q2.py does not use the same meter cost as C.

Outputs in results/q2/<day>/: G*.png/.pdf, summary_q2.csv (one row per variant), members_q2.csv (one row per member x variant).
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "src", HERE.parent, HERE.parent / "src"):   # works with q1_model.py at the root or in src/
    if _p.exists() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from data_loader import load_community
except ImportError:
    from src.data_loader import load_community
from q1_model import solve_individual, solve_community
from src.models_q2 import DynamicPricingModel

HOURS = np.arange(24)
EPS = 1e-4

VARIANTS = {
    "cap":        dict(),
    "BB":         dict(require_bb=True),
    "BB+IR":      dict(require_bb=True, require_ir=True),
    "BB+IR,soft": dict(require_bb=True, require_ir=True, soft_ir=True),
    "BB+IR,disc": dict(require_bb=True, require_ir=True, differentiated_prices=True),
}
LABEL = {
    "R": r"$\mathcal{R}$", "I": r"$\sum_i\mathcal{I}_i$", "C": r"$\mathcal{C}$ (duals)",
    "cap": r"$\mathcal{DP}^{cap}$", "BB": r"$\mathcal{DP}^{BB}$", "BB+IR": r"$\mathcal{DP}^{BB+IR}$",
    "BB+IR,soft": r"$\mathcal{DP}^{BB+IR}_{soft}$", "BB+IR,disc": r"$\mathcal{DP}^{BB+IR}_{disc}$",
}
COLOR = {"R": "#7f7f7f", "I": "#1f77b4", "C": "#d62728", "cap": "#ff7f0e", "BB": "#2ca02c",
         "BB+IR": "#9467bd", "BB+IR,soft": "#8c564b", "BB+IR,disc": "#e377c2"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "font.size": 10})


# ======================================================================================================================
# Ex-post evaluation (same definitions as model C of Q1)
# ======================================================================================================================
def contract_terms(com):
    c = com.contract
    a = (1 - c.tariff_discount_ratio) * com.import_tariff
    b = (1 - c.tariff_discount_ratio) * com.export_tariff
    return com.energy_price, a, b, c.penalty_DKK_per_kWh, np.asarray(c.capacity_limit_kW)


def meter_cost_t(com, net_community):
    """Hourly cost of the community at the meter for a net exchange G_t = P_imp - P_exp (DKK)."""
    p, a, b, alpha, cap = contract_terms(com)
    gimp, gexp = np.maximum(net_community, 0), np.maximum(-net_community, 0)
    exc = np.maximum(gimp - cap, 0)
    return (p + a) * gimp - (p - b) * gexp + (alpha - a) * exc, gimp, exc


def evaluate(com, dispatch, prices, alone_I, alone_R):
    """dispatch: {i: dict(load, pv, net)}; prices: {i: 24 internal prices}. Returns community and member metrics."""
    members, net_G = {}, np.zeros(24)
    for m in com.members:
        i = m.consumer_id
        d = dispatch[i]
        net_G += d["net"]
        dis = m.linear_disutility * np.abs(d["load"] - m.reference_load).sum()
        pv = m.pv_marginal_cost * d["pv"].sum()
        pay = float(prices[i] @ d["net"])
        cost = pay + dis + pv
        members[i] = dict(payment=pay, disutility=dis, pv_cost=pv, cost=cost,
                          gain_vs_I=alone_I[i] - cost, gain_vs_R=alone_R[i] - cost,
                          shifted_kWh=0.5 * np.abs(d["load"] - m.reference_load).sum())
    meter, gimp, exc = meter_cost_t(com, net_G)
    welfare_cost = meter.sum() + sum(v["disutility"] + v["pv_cost"] for v in members.values())
    collected = sum(v["payment"] for v in members.values())
    return dict(members=members, import_=gimp, net=net_G, exceedance=float(exc.sum()), peak=float(gimp.max()),
                welfare_cost=float(welfare_cost), meter_cost=float(meter.sum()), collected=float(collected),
                budget=float(collected - meter.sum()))


def run_C(com):
    """Model C of Q1 with its dual settlement, in the format of evaluate()."""
    res = solve_community(com)
    lam = np.asarray(res["dual_price"], float)
    lam = -lam if lam.mean() < 0 else lam
    dispatch = {i: dict(load=res["members"][i]["load"], pv=res["members"][i]["pv"], net=res["net"][i])
                for i in res["members"]}
    return res, dispatch, {i: lam for i in dispatch}


def run_variant(com, name, alone, time_limit, verbose=False):
    """Build and solve one DP variant. Returns dict(status, time, gap, prices, dispatch, slack) - prices None if no solution."""
    kw = dict(VARIANTS[name])
    if kw.get("require_ir"):
        kw["alone_costs"] = alone
    dp = DynamicPricingModel(com, time_limit=time_limit, **kw)
    dp.model.Params.OutputFlag = int(verbose)
    t0 = time.time()
    dp.build()
    try:
        res = dp.solve()
    except Exception as err:   # e.g. GurobiError (licence, numerical trouble): record it, keep the other variants
        print(f"  {name:11s}: solver error - {err}")
        return dict(name=name, status="error", time=time.time() - t0, gap=np.nan, prices=None, dispatch=None,
                    slack=None, n_bin=dp.model.NumBinVars)
    out = dict(name=name, status=res.status, time=time.time() - t0, gap=np.nan, prices=None, dispatch=None, slack=None,
               grb_status=dp.model.Status, n_bin=dp.model.NumBinVars, n_var=dp.model.NumVars, n_con=dp.model.NumConstrs)
    if res.status != "optimal":
        print(f"  {name:11s}: {res.status} after {out['time']:.1f} s")
        return out
    if dp.model.IsMIP:
        out["gap"] = dp.model.MIPGap
    T = range(24)
    if kw.get("differentiated_prices"):
        out["prices"] = {m.consumer_id: np.array([dp.vars["price"][m.consumer_id][t].X for t in T]) for m in com.members}
    else:
        out["prices"] = {m.consumer_id: np.asarray(res.prices) for m in com.members}
    out["dispatch"] = {}
    for m in com.members:
        r = res.members[m.consumer_id]
        out["dispatch"][m.consumer_id] = dict(load=r.load, pv=r.pv, net=r.imp - r.exp)
    if kw.get("soft_ir"):
        out["slack"] = {m.consumer_id: dp.vars["ir_slack"][m.consumer_id].X for m in com.members}
    print(f"  {name:11s}: solved in {out['time']:.1f} s (gap {out['gap']:.2%}, {out['n_bin']} binaries)")
    return out


def run_all(com, variants, time_limit, ir_benchmark="I", verbose=False):
    """Solve R, I, C and the DP variants on one community; evaluate everything ex post."""
    alone_I = {m.consumer_id: solve_individual(m, com.contract)["cost"] for m in com.members}
    alone_R = {m.consumer_id: solve_individual(m)["cost"] for m in com.members}
    alone = alone_I if ir_benchmark == "I" else alone_R
    res_C, disp_C, price_C = run_C(com)
    runs = {"C": dict(name="C", status="optimal", prices=price_C, dispatch=disp_C, time=np.nan, gap=0.0, slack=None)}
    runs["C"]["eval"] = evaluate(com, disp_C, price_C, alone_I, alone_R)
    for v in variants:
        r = run_variant(com, v, alone, time_limit, verbose)
        if r["prices"] is not None:
            r["eval"] = evaluate(com, r["dispatch"], r["prices"], alone_I, alone_R)
        runs[v] = r
    return dict(runs=runs, alone_I=alone_I, alone_R=alone_R, ir_benchmark=ir_benchmark,
                cost_R=sum(alone_R.values()), cost_I=sum(alone_I.values()))


def solved(runs, names):
    return [v for v in names if v in runs and runs[v].get("eval") is not None]


# ======================================================================================================================
# Helpers
# ======================================================================================================================
def shade_hours(ax, mask, color="tab:orange", alpha=0.12, label=None):
    mask, t = np.asarray(mask, bool), 0
    while t < len(mask):
        if mask[t]:
            s = t
            while t < len(mask) and mask[t]:
                t += 1
            ax.axvspan(s - 0.5, t - 0.5, color=color, alpha=alpha, lw=0, label=label)
            label = None
        else:
            t += 1


def hour_axis(ax):
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of the day")


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_dir / name}.png/.pdf")


def write_csv(com, R, out_dir):
    runs = R["runs"]
    with open(out_dir / "summary_q2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "status", "time_s", "mip_gap", "binaries", "welfare_cost_DKK", "gap_vs_C_DKK",
                    "saving_vs_R_DKK", "budget_surplus_DKK", "exceedance_kWh", "peak_kW",
                    f"n_worse_than_{R['ir_benchmark']}", "total_IR_slack_DKK"])
        cC = runs["C"]["eval"]["welfare_cost"]
        for v, r in runs.items():
            e = r.get("eval")
            if e is None:
                w.writerow([v, r["status"], round(r["time"], 1)] + [""] * 10)
                continue
            gains = [mm[f"gain_vs_{R['ir_benchmark']}"] for mm in e["members"].values()]
            w.writerow([v, r["status"], round(r["time"], 1) if np.isfinite(r["time"]) else "", r["gap"],
                        r.get("n_bin", 0), round(e["welfare_cost"], 3), round(e["welfare_cost"] - cC, 3),
                        round(R["cost_R"] - e["welfare_cost"], 3), round(e["budget"], 3), round(e["exceedance"], 3),
                        round(e["peak"], 3), sum(g < -EPS for g in gains),
                        round(sum(r["slack"].values()), 3) if r.get("slack") else ""])
    with open(out_dir / "members_q2.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "member", "archetype", "payment", "disutility", "pv_cost", "cost", "cost_alone_I",
                    "cost_alone_R", "gain_vs_I", "gain_vs_R", "shifted_kWh", "IR_slack"])
        for v, r in runs.items():
            if r.get("eval") is None:
                continue
            for m in com.members:
                i, mm = m.consumer_id, r["eval"]["members"][m.consumer_id]
                w.writerow([v, i, m.archetype] + [round(mm[k], 3) for k in ("payment", "disutility", "pv_cost", "cost")]
                           + [round(R["alone_I"][i], 3), round(R["alone_R"][i], 3), round(mm["gain_vs_I"], 3),
                              round(mm["gain_vs_R"], 3), round(mm["shifted_kWh"], 3),
                              round(r["slack"][i], 3) if r.get("slack") else ""])
    print(f"  saved {out_dir / 'summary_q2.csv'} and members_q2.csv")


# ======================================================================================================================
# Figures
# ======================================================================================================================
def fig_prices(com, R, out_dir):
    """G1. Posted uniform price of each DP variant against the dual price of C and the market bounds."""
    runs = R["runs"]
    p, a, b, _, cap = contract_terms(com)
    binding = runs["C"]["eval"]["import_"] >= cap - EPS
    first = com.members[0].consumer_id
    fig, ax = plt.subplots(figsize=(10, 5))
    shade_hours(ax, binding, label=r"cap binding in $\mathcal{C}$")
    ax.plot(HOURS, p, "k", drawstyle="steps-mid", lw=1.2, label=r"$p_t$")
    ax.plot(HOURS, p + a, color="0.5", ls="--", drawstyle="steps-mid", lw=1, label=r"$p_t+(1-\beta)\tau^{imp}$")
    ax.plot(HOURS, p - b, color="0.5", ls=":", drawstyle="steps-mid", lw=1, label=r"$p_t-(1-\beta)\tau^{exp}$")
    ax.plot(HOURS, runs["C"]["prices"][first], color=COLOR["C"], lw=3, alpha=0.5, drawstyle="steps-mid",
            label=r"$\lambda_t$ of $\mathcal{C}$ (dual)")
    for v in solved(runs, ["cap", "BB", "BB+IR", "BB+IR,soft"]):
        ax.plot(HOURS, runs[v]["prices"][first], color=COLOR[v], lw=1.6, drawstyle="steps-mid", label=LABEL[v] + r": $x_t$")
    ax.set_ylabel("Price (DKK/kWh)")
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax.set_title("Posted prices: does $\\mathcal{DP}^{cap}$ find the duals of $\\mathcal{C}$, and what do the requirements change?")
    hour_axis(ax)
    save(fig, out_dir, "G1_posted_prices_vs_duals")


def fig_import(com, R, out_dir):
    """G2. What the DSO sees under each variant: import at the meter against the cap."""
    runs = R["runs"]
    cap = contract_terms(com)[4]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(HOURS, cap, "k--", lw=1.2, label=r"cap $\bar P^{DSO}_t$")
    ax.plot(HOURS, runs["C"]["eval"]["import_"], color=COLOR["C"], lw=3, alpha=0.5, drawstyle="steps-mid",
            label=f"{LABEL['C']}: exceedance {runs['C']['eval']['exceedance']:.1f} kWh")
    for v in solved(runs, list(VARIANTS)):
        e = runs[v]["eval"]
        ax.plot(HOURS, e["import_"], color=COLOR[v], lw=1.6, drawstyle="steps-mid",
                label=f"{LABEL[v]}: exceedance {e['exceedance']:.1f} kWh, peak {e['peak']:.1f} kW")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    ax.set_ylabel("Import at the connection point (kW)")
    ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("Flexibility delivered to the DSO under each pricing variant")
    hour_axis(ax)
    save(fig, out_dir, "G2_import_vs_cap")


def fig_cost_of_requirements(com, R, out_dir):
    """G3. Community cost of each step (top) and the manager's budget / members worse off (bottom)."""
    runs = R["runs"]
    names = ["C"] + [v for v in VARIANTS if v in runs]
    cC = runs["C"]["eval"]["welfare_cost"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(names))
    for k, v in enumerate(names):
        e = runs[v].get("eval")
        if e is None:
            ax1.bar(k, cC, color="white", edgecolor=COLOR[v], hatch="//", lw=1.2)
            ax1.text(k, cC * 1.01, runs[v]["status"], ha="center", va="bottom", fontsize=8.5, color=COLOR[v])
            continue
        ax1.bar(k, e["welfare_cost"], color=COLOR[v])
        ax1.text(k, e["welfare_cost"] * 1.005, f"{e['welfare_cost']:.1f}\n({(e['welfare_cost'] - cC) + 0.0:+.1f})",
                 ha="center", va="bottom", fontsize=8.5)
    ax1.axhline(R["cost_R"], color=COLOR["R"], ls="--", lw=1.5, label=f"{LABEL['R']} = {R['cost_R']:.1f}")
    ax1.axhline(R["cost_I"], color=COLOR["I"], ls="--", lw=1.5, label=f"{LABEL['I']} = {R['cost_I']:.1f}")
    vals = [R["cost_R"], R["cost_I"]] + [runs[v]["eval"]["welfare_cost"] for v in names if runs[v].get("eval")]
    ax1.set_ylim(bottom=min(vals) * 0.85, top=max(vals) * 1.12)
    ax1.set_ylabel("Community cost = welfare loss (DKK/day)\n(meter + disutility + PV)")
    ax1.legend(fontsize=8.5, loc="lower left", frameon=True, framealpha=0.9)
    ax1.set_title("What each requirement costs the community as a whole (in brackets: extra cost vs $\\mathcal{C}$)")

    bench = R["ir_benchmark"]
    w = 0.38
    budgets = [runs[v]["eval"]["budget"] if runs[v].get("eval") else np.nan for v in names]
    worse = [sum(mm[f"gain_vs_{bench}"] < -EPS for mm in runs[v]["eval"]["members"].values()) if runs[v].get("eval")
             else np.nan for v in names]
    ax2.bar(x - w / 2, budgets, width=w, color="#17becf", label="manager budget surplus (DKK)")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("Budget surplus (DKK)")
    ax2b = ax2.twinx()
    ax2b.bar(x + w / 2, worse, width=w, color="#bcbd22", label=f"members worse off than {bench}")
    ax2b.set_ylabel(f"# members worse off than {bench}")
    ax2b.set_ylim(0, len(com.members))
    ax2b.grid(False)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels([LABEL[v] for v in names])
    fig.tight_layout()
    save(fig, out_dir, "G3_cost_of_requirements")


def fig_members(com, R, out_dir):
    """G4. Gain of every member against its alone benchmark under C (duals) and each DP variant: the blocking members."""
    runs = R["runs"]
    bench = R["ir_benchmark"]
    names = ["C"] + solved(runs, ["cap", "BB", "BB+IR", "BB+IR,soft", "BB+IR,disc"])
    ids = com.member_ids
    fig, ax = plt.subplots(figsize=(13, 5.5))
    w = 0.8 / len(names)
    for k, v in enumerate(names):
        g = [runs[v]["eval"]["members"][i][f"gain_vs_{bench}"] for i in ids]
        ax.bar(np.arange(len(ids)) + (k - (len(names) - 1) / 2) * w, g, width=w, color=COLOR[v], label=LABEL[v])
    if "BB+IR,soft" in names and runs["BB+IR,soft"].get("slack"):
        sl = runs["BB+IR,soft"]["slack"]
        for j, i in enumerate(ids):
            if sl[i] > EPS:
                ax.annotate(f"needs\n{sl[i]:.1f}", (j, 0), textcoords="offset points", xytext=(0, 12), ha="center",
                            fontsize=7.5, color=COLOR["BB+IR,soft"], fontweight="bold")
    ax.axhline(0, color="k", lw=0.8)
    for k in range(4, len(ids), 4):
        ax.axvline(k - 0.5, color="0.6", lw=0.8, ls=":")
    ax.set_xticks(range(len(ids)))
    ax.set_xticklabels([f"{i}\n{com.member(i).archetype}" for i in ids], fontsize=7.5)
    ax.set_ylabel(f"Gain vs {bench} (DKK/day)\n< 0: worse off than alone -> IR violated")
    ax.legend(fontsize=8.5, ncol=len(names))
    ax.set_title(f"Who gains, who blocks: individual rationality against {bench}, member by member "
                 "(labels: IR slack in the soft variant)")
    save(fig, out_dir, f"G4_member_gains_vs_{bench}")


def fig_heatmaps(com, R, out_dir):
    """G5. Where DP^cap does not reproduce C (load difference per member-hour), and, if solved, the discriminated prices."""
    runs = R["runs"]
    panels = []
    if runs.get("cap", {}).get("eval"):
        d = np.array([runs["cap"]["dispatch"][i]["load"] - runs["C"]["dispatch"][i]["load"] for i in com.member_ids])
        panels.append((d, r"load in $\mathcal{DP}^{cap}$ - load in $\mathcal{C}$ (kWh)", "RdBu_r"))
    if runs.get("BB+IR,disc", {}).get("eval"):
        lam = runs["C"]["prices"][com.member_ids[0]]
        d = np.array([runs["BB+IR,disc"]["prices"][i] - lam for i in com.member_ids])
        panels.append((d, r"$x_{i,t}$ in $\mathcal{DP}^{BB+IR}_{disc}$ - $\lambda_t$ of $\mathcal{C}$ (DKK/kWh)", "PuOr_r"))
    if not panels:
        print("  G5 skipped (DP^cap and DP^BB+IR,disc not solved)")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 5.5), squeeze=False)
    for ax, (d, lab, cmap) in zip(axes[0], panels):
        vmax = max(np.abs(d).max(), 1e-3)
        im = ax.imshow(d, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                       extent=(-0.5, 23.5, len(d) - 0.5, -0.5), interpolation="nearest")
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels([f"{i} ({com.member(i).archetype})" for i in com.member_ids], fontsize=8)
        ax.grid(False)
        fig.colorbar(im, ax=ax, label=lab, shrink=0.85)
        hour_axis(ax)
    axes[0][0].set_title("Indifferent member-hours: where the anticipated response differs from $\\mathcal{C}$")
    if len(panels) == 2:
        axes[0][1].set_title("Price discrimination: who gets a different price, and when")
    fig.tight_layout()
    save(fig, out_dir, "G5_heatmaps_dispatch_prices")


def with_contract(com, beta=None, f=None):
    """Copy with another discount beta and/or cap energy factor f (individual caps rebuilt as kappa_i x cap)."""
    c = deepcopy(com)
    if beta is not None:
        c.contract.tariff_discount_ratio = float(beta)
    if f is not None:
        c.contract.capacity_limit_kW = np.asarray(com.contract.capacity_limit_kW) * f / com.contract.capacity_limit_daily_energy_factor
        c.contract.capacity_limit_daily_energy_factor = f
        c.contract.individual_capacity_limit_kW = {k: c.contract.share[k] * c.contract.capacity_limit_kW for k in c.contract.share}
    return c


def fig_sweep(com, param, values, variants, time_limit, ir_benchmark, out_dir, verbose=False):
    """G6. Sensitivity on one contract term: extra cost of each step vs C (top) and blocking members (bottom)."""
    rows = []
    for v in values:
        print(f"{param} = {v}")
        Rv = run_all(with_contract(com, **{param: v}), variants, time_limit, ir_benchmark, verbose)
        runs = Rv["runs"]
        cC = runs["C"]["eval"]["welfare_cost"]
        row = dict(value=v, cost_C=cC, cost_R=Rv["cost_R"], cost_I=Rv["cost_I"])
        for name in variants:
            e = runs[name].get("eval")
            row[f"extra_{name}"] = e["welfare_cost"] - cC if e else np.nan
            row[f"feasible_{name}"] = e is not None
            if name == "BB+IR,soft" and e is not None:
                row["n_block"] = sum(s > EPS for s in runs[name]["slack"].values())
                row["slack"] = sum(runs[name]["slack"].values())
        rows.append(row)
    with open(out_dir / f"sweep_{param}_q2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)

    x = np.array([r["value"] for r in rows])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for name in variants:
        y = np.array([r[f"extra_{name}"] for r in rows])
        ax1.plot(x, y, "o-", color=COLOR[name], label=LABEL[name])
        infeas = ~np.array([r[f"feasible_{name}"] for r in rows])
        if infeas.any():
            ax1.plot(x[infeas], np.zeros(infeas.sum()), "x", color=COLOR[name], ms=10, mew=2)
    ax1.plot(x, [r["cost_R"] - r["cost_C"] for r in rows], "--", color=COLOR["R"],
             label=r"cost$_\mathcal{R}$ - cost$_\mathcal{C}$ (above this line: worse than no contract)")
    ax1.axhline(0, color=COLOR["C"], lw=1)
    ax1.set_ylabel("Extra community cost vs $\\mathcal{C}$ (DKK/day)")
    ax1.legend(fontsize=8.5)
    ax1.set_title("Efficiency cost of each requirement along the contract term (x at 0: infeasible)")
    if any("n_block" in r for r in rows):
        ax2.bar(x, [r.get("n_block", np.nan) for r in rows], width=0.6 * np.min(np.diff(x)) if len(x) > 1 else 0.1,
                color=COLOR["BB+IR,soft"], alpha=0.7, label="# blocking members (IR slack > 0)")
        ax2b = ax2.twinx()
        ax2b.plot(x, [r.get("slack", np.nan) for r in rows], "ks-", label="total slack needed (DKK)")
        ax2b.set_ylabel("Total IR slack (DKK)")
        ax2b.grid(False)
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2b.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, fontsize=8.5)
    ax2.set_ylabel("# blocking members")
    ax2.set_xlabel({"beta": r"tariff discount $\beta^{DSO}$", "f": r"cap energy factor $f$"}[param])
    fig.tight_layout()
    save(fig, out_dir, f"G6_sweep_{param}")


# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="d1")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--time-limit", type=float, default=300.0, help="per MILP, in seconds")
    ap.add_argument("--ir-benchmark", default="I", choices=["I", "R"])
    ap.add_argument("--sweep", choices=["beta", "f"], help="G6: sensitivity on the discount or the cap tightness")
    ap.add_argument("--values", nargs="+", type=float, help="values of the swept parameter")
    ap.add_argument("--sweep-variants", nargs="+", default=["cap", "BB", "BB+IR", "BB+IR,soft"], choices=list(VARIANTS))
    ap.add_argument("--verbose", action="store_true", help="show the Gurobi log")
    args = ap.parse_args()

    com = load_community("base", day=args.day)
    out_dir = Path.cwd() / "results" / "q2" / args.day
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Solving R, I, C and {len(args.variants)} DP variants on {args.day} ...")
    R = run_all(com, args.variants, args.time_limit, args.ir_benchmark, args.verbose)
    runs = R["runs"]
    cC = runs["C"]["eval"]["welfare_cost"]
    print(f"\nValidation: welfare cost C = {cC:.2f} DKK; R = {R['cost_R']:.2f}; sum I = {R['cost_I']:.2f}")
    if runs.get("cap", {}).get("eval"):
        gap = runs["cap"]["eval"]["welfare_cost"] - cC
        print(f"  DP^cap - C = {gap:.3f} DKK  ->  " + ("C reproduced" if abs(gap) < 1e-2 * max(1, abs(cC)) else
              "C NOT reproduced: check the KKT system of models_q2.py before interpreting the results"))
    for v in solved(runs, ["BB", "BB+IR", "BB+IR,soft", "BB+IR,disc"]):
        print(f"  ex-post budget residual of {v}: {runs[v]['eval']['budget']:.3f} DKK (should be ~0)")

    write_csv(com, R, out_dir)
    fig_prices(com, R, out_dir)
    fig_import(com, R, out_dir)
    fig_cost_of_requirements(com, R, out_dir)
    fig_members(com, R, out_dir)
    fig_heatmaps(com, R, out_dir)

    if args.sweep:
        values = args.values or ([0.25, 0.5, 0.75, 1.0] if args.sweep == "beta" else [1.0, 1.3, 1.6, 2.0])
        fig_sweep(com, args.sweep, values, args.sweep_variants, args.time_limit, args.ir_benchmark, out_dir, args.verbose)


if __name__ == "__main__":
    main()
