"""Figures for Question 1: reference R, individual contracts I, community under central dispatch C.

Run from the folder that contains q1_model.py:

    python plots_q1.py                      # base case (d1): all figures except the beta x f map
    python plots_q1.py --map                # + the beta x cap-tightness map (about 100 extra solves)
    python plots_q1.py --day d3             # another day
    python plots_q1.py --asset _PV          # load-profile figure on the PV members (C1_PV ... C4_PV)
    python plots_q1.py --battery C2_B       # battery figure zoomed on another battery owner

Every figure is written to results/q1/<day>/ as .png (preview) and .pdf (report).
The settlement table (dual prices of C, member by member) is also written there as a .csv.

Sign conventions used in all figures
    cost       > 0 : what the community / member pays (DKK over the day)
    gain vs X  > 0 : the member / community pays less than under model X
    battery    > 0 : charging, < 0 : discharging (kW)
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from data_loader import load_community
except ImportError:  # run from the repository root
    from src.data_loader import load_community

from q1_model import (
    solve_individual,
    solve_community,
    individual_cost_breakdown,
    community_cost_breakdown,
    congestion_metrics,
)

HOURS = np.arange(24)
EPS = 1e-6

# Same colour / label for the same model in every figure
COLORS = {"R": "#7f7f7f", "I": "#1f77b4", "C": "#d62728"}
LABELS = {
    "R": r"$\mathcal{R}$ (no contract)",
    "I": r"$\sum_i \mathcal{I}_i$ (individual contracts)",
    "C": r"$\mathcal{C}$ (community, central dispatch)",
}
COST_PARTS = ["energy", "tariff", "penalty", "disutility", "pv"]
COST_LABELS = {"energy": "energy (day-ahead)", "tariff": "grid tariffs", "penalty": "cap penalty",
               "disutility": "disutility", "pv": "PV marginal cost"}
COST_COLORS = {"energy": "#4c72b0", "tariff": "#55a868", "penalty": "#c44e52",
               "disutility": "#8172b2", "pv": "#ccb974"}

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "font.size": 10})


# ======================================================================================================================
# Solving and post-processing
# ======================================================================================================================
def run_models(com):
    """Solve R and I for every member and C for the community. Returns (res_R, res_I, res_C)."""
    res_R = {m.consumer_id: solve_individual(m) for m in com.members}
    res_I = {m.consumer_id: solve_individual(m, com.contract) for m in com.members}
    res_C = solve_community(com)
    return res_R, res_I, res_C


def aggregate(res, key="import"):
    """Sum of one hourly quantity over the members (R and I: what the DSO sees at the feeder)."""
    return np.sum([r[key] for r in res.values()], axis=0)


def internal_price(res_C):
    """Uniform internal price of C (DKK/kWh) = dual of the hourly balance behind the meter.
    Gurobi's sign depends on how the constraint is written; the price of an importing community is positive."""
    lam = np.asarray(res_C["dual_price"], dtype=float)
    return -lam if lam.mean() < 0 else lam


def discounted_prices(com):
    """Day-ahead price + discounted import tariff, and day-ahead price - discounted export tariff (DKK/kWh)."""
    beta = com.contract.tariff_discount_ratio
    p = com.energy_price
    return p + (1 - beta) * com.import_tariff, p - (1 - beta) * com.export_tariff


def hourly_meter_cost(com, res_C):
    """What the manager pays the DSO in each hour under C (same cost definition as solve_community)."""
    beta, alpha = com.contract.tariff_discount_ratio, com.contract.penalty_DKK_per_kWh
    a, b = (1 - beta) * com.import_tariff, (1 - beta) * com.export_tariff
    p = com.energy_price
    return (p + a) * res_C["import"] - (p - b) * res_C["export"] + (alpha - a) * res_C["exceedance"]


def settlement(com, res_R, res_I, res_C):
    """Dual settlement of C: member i pays lambda_t x net_i,t to the manager, plus its own disutility and PV cost.
    Returns one row per member and the manager's budget (collected - paid to the DSO)."""
    lam = internal_price(res_C)
    rows = []
    for m in com.members:
        i = m.consumer_id
        pay = float(lam @ res_C["net"][i])
        cost_C = pay + float(res_C["local_cost"][i])
        rows.append({
            "member": i, "archetype": m.archetype,
            "payment_to_manager": pay, "cost_C": cost_C,
            "cost_R": float(res_R[i]["cost"]), "cost_I": float(res_I[i]["cost"]),
            "gain_vs_R": float(res_R[i]["cost"]) - cost_C,
            "gain_vs_I": float(res_I[i]["cost"]) - cost_C,
        })
    collected_t = lam * (res_C["import"] - res_C["export"])   # = sum_i lam_t net_i,t (internal balance)
    paid_t = hourly_meter_cost(com, res_C)
    budget = {"collected": float(collected_t.sum()), "paid_to_DSO": float(paid_t.sum()),
              "surplus": float((collected_t - paid_t).sum()), "surplus_t": collected_t - paid_t}
    return rows, budget


# ======================================================================================================================
# Contract variations (built in code, data files untouched)
# ======================================================================================================================
def with_contract(com, beta=None, f=None):
    """Copy of the community with another discount beta and/or another cap energy factor f (base f = 1.3).
    The community cap is scaled by f / f_base and the individual caps of I are rebuilt as kappa_i x cap."""
    c = deepcopy(com)
    if beta is not None:
        c.contract.tariff_discount_ratio = float(beta)
    if f is not None:
        scale = f / com.contract.capacity_limit_daily_energy_factor
        c.contract.capacity_limit_kW = np.asarray(com.contract.capacity_limit_kW) * scale
        c.contract.capacity_limit_daily_energy_factor = f
        c.contract.capacity_limit_daily_energy_kWh = float(c.contract.capacity_limit_kW.sum())
        c.contract.individual_capacity_limit_kW = {
            k: c.contract.share[k] * c.contract.capacity_limit_kW for k in c.contract.share}
    return c


def sweep(com, param, values, res_R=None):
    """Solve I and C for every value of `param` ("beta" or "f"); R does not depend on the contract.
    Returns a dict of arrays: total costs, exceedance above the (swept) cap, hours above cap, peak import."""
    if res_R is None:
        res_R = {m.consumer_id: solve_individual(m) for m in com.members}
    imp_R, cost_R = aggregate(res_R), sum(r["cost"] for r in res_R.values())
    out = {k: [] for k in ("value", "cost_R", "cost_I", "cost_C", "exc_R", "exc_I", "exc_C",
                           "hours_R", "hours_I", "hours_C", "peak_I", "peak_C")}
    for v in values:
        c = with_contract(com, **{param: v})
        cap = c.contract.capacity_limit_kW
        res_I = {m.consumer_id: solve_individual(m, c.contract) for m in c.members}
        res_C = solve_community(c)
        imp = {"R": imp_R, "I": aggregate(res_I), "C": res_C["import"]}
        out["value"].append(v)
        out["cost_R"].append(cost_R)
        out["cost_I"].append(sum(r["cost"] for r in res_I.values()))
        out["cost_C"].append(res_C["cost"])
        for k in "RIC":
            met = congestion_metrics(imp[k], cap)
            out[f"exc_{k}"].append(met["total_exceedance"])
            out[f"hours_{k}"].append(met["congested_hours"])
        out["peak_I"].append(imp["I"].max())
        out["peak_C"].append(imp["C"].max())
        print(f"  {param} = {v:.3f}: cost R {cost_R:7.2f} | I {out['cost_I'][-1]:7.2f} | C {out['cost_C'][-1]:7.2f}"
              f" | exceedance R {out['exc_R'][-1]:5.1f} I {out['exc_I'][-1]:5.1f} C {out['exc_C'][-1]:5.1f} kWh")
    return {k: np.asarray(v) for k, v in out.items()}


def crossings(x, y):
    """x values where y changes sign (linear interpolation): the break-even points of a sweep."""
    s = np.sign(np.where(np.abs(y) < EPS, 0, y))
    idx = np.where(s[:-1] * s[1:] < 0)[0]
    return [x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k]) for k in idx]


# ======================================================================================================================
# Plot helpers
# ======================================================================================================================
def shade_hours(ax, mask, color="tab:orange", alpha=0.12, label=None):
    """Shade the hours where `mask` is True (one band per run of consecutive hours)."""
    mask = np.asarray(mask, bool)
    t = 0
    while t < len(mask):
        if mask[t]:
            s = t
            while t < len(mask) and mask[t]:
                t += 1
            ax.axvspan(s - 0.5, t - 0.5, color=color, alpha=alpha, lw=0, label=label)
            label = None  # one legend entry only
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


# ======================================================================================================================
# Figures
# ======================================================================================================================
def fig_import_vs_cap(com, res_R, res_I, res_C, out_dir):
    """F1. What the DSO sees: aggregated import against the cap (top) and the prices that explain it (bottom)."""
    cap = com.contract.capacity_limit_kW
    imp = {"R": aggregate(res_R), "I": aggregate(res_I), "C": res_C["import"]}
    met = {k: congestion_metrics(imp[k], cap) for k in imp}
    lam = internal_price(res_C)
    p_imp, p_exp = discounted_prices(com)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    shade_hours(ax1, imp["R"] > cap + EPS, label=f"hours where $\\mathcal{{R}}$ exceeds the cap ({met['R']['congested_hours']})")
    for k in "RIC":
        ax1.plot(HOURS, imp[k], drawstyle="steps-mid", color=COLORS[k], lw=2.2 if k == "C" else 1.6,
                 label=f"{LABELS[k]}: exceedance {met[k]['total_exceedance']:.1f} kWh, peak {met[k]['peak']:.1f} kW")
    ax1.plot(HOURS, cap, "k--", lw=1.2, label=r"cap $\bar P^{DSO}_t$")
    ax1.set_ylabel("Import at the connection point (kW)")
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.5)   # headroom for the legend
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.set_title("Aggregated import against the cap: who removes the congestion?")

    ax2.plot(HOURS, com.energy_price, drawstyle="steps-mid", color="k", lw=1.4, label=r"day-ahead price $p_t$")
    ax2.plot(HOURS, p_imp, drawstyle="steps-mid", color="0.5", ls="--", lw=1, label=r"$p_t + (1-\beta)\tau^{imp}$")
    ax2.plot(HOURS, p_exp, drawstyle="steps-mid", color="0.5", ls=":", lw=1, label=r"$p_t - (1-\beta)\tau^{exp}$")
    ax2.plot(HOURS, lam, drawstyle="steps-mid", color=COLORS["C"], lw=2, label=r"internal price $\lambda_t$ of $\mathcal{C}$ (dual)")
    shade_hours(ax2, res_C["import"] >= cap - 1e-4, color=COLORS["C"], alpha=0.08, label="cap binding in $\\mathcal{C}$")
    ax2.set_ylabel("Price (DKK/kWh)")
    ax2.legend(loc="upper left", fontsize=8.5, ncol=2)
    hour_axis(ax2)
    save(fig, out_dir, "F1_import_vs_cap_and_prices")


def fig_load_profiles(com, res_R, res_I, res_C, out_dir, asset_suffix=""):
    """F2. One member per slope class (same assets): load under R, I, C against its reference and its +-Delta band."""
    ids = [f"C{k}{asset_suffix}" for k in range(1, 5)]
    ids = [i for i in ids if i in com.member_ids]
    binding = res_C["import"] >= com.contract.capacity_limit_kW - 1e-4
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, cid in zip(axes.flat, ids):
        m = com.member(cid)
        shade_hours(ax, binding, label="cap binding in $\\mathcal{C}$")
        ax.fill_between(HOURS, m.load_lower_kWh, m.load_upper_kWh, step="mid", color="0.88", lw=0,
                        label=r"allowed band $\ell^{ref}\pm\Delta$")
        ax.plot(HOURS, m.reference_load, "k:", lw=1.3, drawstyle="steps-mid", label=r"reference $\ell^{ref}$")
        ax.plot(HOURS, res_R[cid]["load"], drawstyle="steps-mid", color=COLORS["R"], lw=1.5, label=LABELS["R"])
        ax.plot(HOURS, res_I[cid]["load"], drawstyle="steps-mid", color=COLORS["I"], lw=1.5, label=LABELS["I"])
        ax.plot(HOURS, res_C["members"][cid]["load"], drawstyle="steps-mid", color=COLORS["C"], lw=2, label=LABELS["C"])
        shifted = {k: 0.5 * np.abs(r - m.reference_load).sum() for k, r in
                   (("R", res_R[cid]["load"]), ("I", res_I[cid]["load"]), ("C", res_C["members"][cid]["load"]))}
        ax.set_title(f"{cid} ({m.archetype}, $c^L$ = {m.linear_disutility} DKK/kWh) - shifted R/I/C: "
                     f"{shifted['R']:.1f} / {shifted['I']:.1f} / {shifted['C']:.1f} kWh", fontsize=9)
        hour_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Load (kWh/h)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Load shifting by slope class: the flexible classes move first, the stiff ones keep their profile")
    fig.tight_layout()
    save(fig, out_dir, f"F2_load_profiles{asset_suffix or '_noasset'}")


def fig_shift_heatmap(com, res_I, res_C, out_dir):
    """F3. Shifted energy (load - reference) per member and hour under I and under C, on one diverging scale."""
    ids = com.member_ids
    dev_I = np.array([res_I[i]["load"] - com.member(i).reference_load for i in ids])
    dev_C = np.array([res_C["members"][i]["load"] - com.member(i).reference_load for i in ids])
    vmax = max(np.abs(dev_I).max(), np.abs(dev_C).max(), 1e-3)
    binding = res_C["import"] >= com.contract.capacity_limit_kW - 1e-4
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, dev, k in ((axes[0], dev_I, "I"), (axes[1], dev_C, "C")):
        im = ax.imshow(dev, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       extent=(-0.5, 23.5, len(ids) - 0.5, -0.5), interpolation="nearest")
        ax.set_yticks(range(len(ids)))
        ax.set_yticklabels([f"{i} ({com.member(i).archetype})" for i in ids], fontsize=8)
        ax.set_title(LABELS[k])
        ax.grid(False)
        for t in np.where(binding)[0]:   # mark the hours where the community cap binds
            ax.plot(t, -0.9, marker="v", color=COLORS["C"], ms=5, clip_on=False)
        hour_axis(ax)
    fig.colorbar(im, ax=axes, label="load - reference (kWh)  [red: consumes more, blue: less]", shrink=0.85)
    fig.suptitle("Who shifts, and when (triangles: hours where the community cap binds in $\\mathcal{C}$)")
    save(fig, out_dir, "F3_shift_heatmap_I_vs_C")


def fig_batteries(com, res_R, res_I, res_C, out_dir, member_id=None):
    """F4. Batteries: aggregated charge/discharge of the 8 batteries (top), state of charge of one owner (middle),
    and the price it reacts to (bottom)."""
    bat_ids = [m.consumer_id for m in com.members if m.has_battery]
    if not bat_ids:
        print("  no battery in this community: F4 skipped")
        return
    member_id = member_id if member_id in bat_ids else bat_ids[0]
    power = {
        "R": sum(res_R[i]["charge"] - res_R[i]["discharge"] for i in bat_ids),
        "I": sum(res_I[i]["charge"] - res_I[i]["discharge"] for i in bat_ids),
        "C": sum(res_C["members"][i]["charge"] - res_C["members"][i]["discharge"] for i in bat_ids),
    }
    soc = {"R": res_R[member_id]["soc"], "I": res_I[member_id]["soc"], "C": res_C["members"][member_id]["soc"]}
    binding = res_C["import"] >= com.contract.capacity_limit_kW - 1e-4
    m = com.member(member_id)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2, 2]})
    w = 0.27
    for j, k in enumerate("RIC"):
        ax1.bar(HOURS + (j - 1) * w, power[k], width=w, color=COLORS[k], label=LABELS[k])
    ax1.axhline(0, color="k", lw=0.8)
    shade_hours(ax1, binding, label="cap binding in $\\mathcal{C}$")
    ax1.set_ylabel(f"Net charging of the {len(bat_ids)} batteries (kW)\n> 0 charge, < 0 discharge")
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.6)   # headroom for the legend
    ax1.legend(fontsize=8.5, ncol=2, loc="upper left")
    ax1.set_title("Battery behaviour: arbitrage on prices alone (R, I) vs. relief of the cap (C)")

    for k in "RIC":
        ax2.plot(np.r_[-1, HOURS], np.r_[m.battery_initial_soc_kWh, soc[k]], color=COLORS[k],
                 lw=2 if k == "C" else 1.5, marker="o", ms=3, label=LABELS[k])
    ax2.axhline(m.battery_capacity_kWh, color="k", ls="--", lw=0.8)
    ax2.set_ylim(-0.1, m.battery_capacity_kWh + 0.2)
    ax2.set_ylabel(f"SoC of {member_id} (kWh)")
    shade_hours(ax2, binding)

    p_imp, _ = discounted_prices(com)
    ax3.plot(HOURS, com.energy_price, drawstyle="steps-mid", color="k", lw=1.3, label=r"$p_t$")
    ax3.plot(HOURS, p_imp, drawstyle="steps-mid", color="0.5", ls="--", lw=1, label=r"$p_t+(1-\beta)\tau^{imp}$")
    ax3.plot(HOURS, internal_price(res_C), drawstyle="steps-mid", color=COLORS["C"], lw=2, label=r"$\lambda_t$ in $\mathcal{C}$")
    ax3.set_ylabel("Price (DKK/kWh)")
    ax3.legend(fontsize=8.5, ncol=3)
    shade_hours(ax3, binding)
    hour_axis(ax3)
    save(fig, out_dir, f"F4_batteries_{member_id}")


def _stacked_bars(ax, categories, parts, values, colors, labels):
    """Stacked bars that handle negative parts (stacked below zero) and mark the net total."""
    x = np.arange(len(categories))
    pos, neg = np.zeros(len(x)), np.zeros(len(x))
    for p in parts:
        v = np.array([values[c][p] for c in categories])
        bottom = np.where(v >= 0, pos, neg)
        ax.bar(x, v, bottom=bottom, color=colors[p], label=labels[p], width=0.6)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    total = pos + neg
    ax.scatter(x, total, color="k", zorder=3, marker="D", s=25, label="total")
    for xi, tot in zip(x, total):
        ax.annotate(f"{tot:.1f}", (xi, max(pos[xi], tot)), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.axhline(0, color="k", lw=0.8)


def fig_cost_breakdown(com, res_R, res_I, res_C, out_dir):
    """F5. Community cost decomposed under R, sum I and C (DKK over the day)."""
    br = {"R": individual_cost_breakdown(com, res_R),
          "I": individual_cost_breakdown(com, res_I, com.contract),
          "C": community_cost_breakdown(com, res_C)}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    _stacked_bars(ax, list("RIC"), COST_PARTS, br, COST_COLORS, COST_LABELS)
    ax.set_xticklabels([LABELS[k].split(" (")[0] + "\n(" + LABELS[k].split(" (")[1] for k in "RIC"], fontsize=9)
    ax.set_ylabel("Cost over the day (DKK)")
    ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title("Where the community's cost comes from")
    save(fig, out_dir, "F5_cost_breakdown")


def fig_settlement(com, res_R, res_I, res_C, out_dir):
    """F6. Dual settlement of C: gain of every member against R and against I (top), manager's budget per hour (bottom).
    Also writes the settlement table as a CSV."""
    rows, budget = settlement(com, res_R, res_I, res_C)
    with open(out_dir / "settlement_C.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  manager budget: collected {budget['collected']:.2f}, paid to DSO {budget['paid_to_DSO']:.2f}, "
          f"surplus {budget['surplus']:.2f} DKK")
    print(f"  members worse off than R: {[r['member'] for r in rows if r['gain_vs_R'] < -EPS]}")
    print(f"  members worse off than I: {[r['member'] for r in rows if r['gain_vs_I'] < -EPS]}")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(rows))
    w = 0.38
    gR = np.array([r["gain_vs_R"] for r in rows])
    gI = np.array([r["gain_vs_I"] for r in rows])
    ax1.bar(x - w / 2, gR, width=w, color=COLORS["R"], label=r"gain vs $\mathcal{R}$ (cost$_\mathcal{R}$ - cost$_\mathcal{C}$)")
    ax1.bar(x + w / 2, gI, width=w, color=COLORS["I"], label=r"gain vs $\mathcal{I}$ (cost$_\mathcal{I}$ - cost$_\mathcal{C}$)")
    ax1.axhline(0, color="k", lw=0.8)
    for k in range(4, len(rows), 4):          # separate the slope classes
        ax1.axvline(k - 0.5, color="0.6", lw=0.8, ls=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{r['member']}\n{r['archetype']}" for r in rows], fontsize=7.5)
    ax1.set_ylabel("Gain of the member (DKK/day)\n< 0: worse off in the community")
    ax1.legend(fontsize=8.5)
    ax1.set_title("Individual rationality under the dual settlement of $\\mathcal{C}$ "
                  "(member pays $\\sum_t \\lambda_t\\, q_{i,t}$ + its disutility and PV cost)")

    ax2.bar(HOURS, budget["surplus_t"], color=["#2ca02c" if s >= 0 else "#d62728" for s in budget["surplus_t"]])
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_ylabel("Manager surplus (DKK)\ncollected - paid to DSO")
    ax2.set_title(f"Manager's budget: collected {budget['collected']:.1f}, paid {budget['paid_to_DSO']:.1f}, "
                  f"surplus {budget['surplus']:.1f} DKK (congestion rent)", fontsize=10)
    hour_axis(ax2)
    fig.tight_layout()
    save(fig, out_dir, "F6_settlement_IR_budget")


def fig_sensitivity(sw, param_label, base_value, out_dir, name):
    """F7/F8. A contract sweep: community savings against R (top, community's view) and exceedance (bottom, DSO's view)."""
    x = sw["value"]
    sav_I, sav_C = sw["cost_R"] - sw["cost_I"], sw["cost_R"] - sw["cost_C"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 7.5), sharex=True)
    ax1.axhline(0, color=COLORS["R"], lw=1.5, label=LABELS["R"] + " (reference)")
    ax1.plot(x, sav_I, "o-", color=COLORS["I"], label=LABELS["I"])
    ax1.plot(x, sav_C, "s-", color=COLORS["C"], label=LABELS["C"])
    ax1.fill_between(x, sav_I, sav_C, color=COLORS["C"], alpha=0.1, label="value of pooling ($\\mathcal{C}$ vs $\\sum\\mathcal{I}$)")
    for k, s in (("I", sav_I), ("C", sav_C)):
        for xc in crossings(x, s):
            ax1.axvline(xc, color=COLORS[k], ls=":", lw=1)
            ax1.annotate(f"break-even {xc:.3f}", (xc, 0), textcoords="offset points", xytext=(4, 8 if k == "C" else -14),
                         color=COLORS[k], fontsize=8.5)
    ax1.axvline(base_value, color="k", ls="--", lw=0.8)
    ax1.set_ylabel("Community saving vs $\\mathcal{R}$ (DKK/day)\n> 0: contract worth signing")
    ax1.legend(fontsize=8.5)
    ax1.set_title("Community's view: is the contract worth signing?")

    for k, mk in (("R", "^"), ("I", "o"), ("C", "s")):
        ax2.plot(x, sw[f"exc_{k}"], marker=mk, color=COLORS[k], label=LABELS[k])
    ax2.axvline(base_value, color="k", ls="--", lw=0.8, label="base case")
    ax2.set_ylabel("Energy above the cap (kWh/day)")
    ax2.set_xlabel(param_label)
    ax2.legend(fontsize=8.5)
    ax2.set_title("DSO's view: how much congestion is left?")
    fig.tight_layout()
    save(fig, out_dir, name)


def fig_contract_map(com, betas, fs, out_dir, res_R=None):
    """F9. Saving of C against R over a grid discount x cap tightness, with the break-even contours of C and of sum I."""
    if res_R is None:
        res_R = {m.consumer_id: solve_individual(m) for m in com.members}
    cost_R = sum(r["cost"] for r in res_R.values())
    sav_C = np.zeros((len(fs), len(betas)))
    sav_I = np.zeros_like(sav_C)
    for a, f in enumerate(fs):
        for b, beta in enumerate(betas):
            c = with_contract(com, beta=beta, f=f)
            sav_C[a, b] = cost_R - solve_community(c)["cost"]
            sav_I[a, b] = cost_R - sum(solve_individual(m, c.contract)["cost"] for m in c.members)
        print(f"  f = {f:.2f} done")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    vmax = np.abs(sav_C).max()
    im = ax.pcolormesh(betas, fs, sav_C, cmap="RdBu", vmin=-vmax, vmax=vmax, shading="nearest")
    cs1 = ax.contour(betas, fs, sav_C, levels=[0], colors=COLORS["C"], linewidths=2)
    cs2 = ax.contour(betas, fs, sav_I, levels=[0], colors=COLORS["I"], linewidths=2, linestyles="--")
    ax.clabel(cs1, fmt={0: "C = R"}, fontsize=8)
    ax.clabel(cs2, fmt={0: "ΣI = R"}, fontsize=8)
    ax.plot(com.contract.tariff_discount_ratio, com.contract.capacity_limit_daily_energy_factor, "k*", ms=12, label="base case")
    fig.colorbar(im, ax=ax, label="saving of $\\mathcal{C}$ vs $\\mathcal{R}$ (DKK/day), blue = community gains")
    ax.set_xlabel(r"tariff discount $\beta^{DSO}$")
    ax.set_ylabel(r"cap energy factor $f$ (cap = $f\,E^R/24$)")
    ax.legend(loc="lower right")
    ax.grid(False)
    ax.set_title("Contracts worth signing for the community (right of the contour)")
    save(fig, out_dir, "F9_contract_map_beta_f")


# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default="d1")
    ap.add_argument("--asset", default="", choices=["", "_PV", "_B", "_PVB"], help="asset class of the members in F2")
    ap.add_argument("--battery", default="C4_B", help="battery owner zoomed on in F4")
    ap.add_argument("--map", action="store_true", help="also compute the beta x f map (F9)")
    ap.add_argument("--no-sweeps", action="store_true", help="skip the sensitivity sweeps (F7, F8)")
    args = ap.parse_args()

    com = load_community("base", day=args.day)
    out_dir = Path.cwd() / "results" / "q1" / args.day
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Solving R, I, C on {args.day} ...")
    res_R, res_I, res_C = run_models(com)
    ref = com.contract.reference_model_R
    print(f"  check R: daily import {aggregate(res_R).sum():.1f} kWh (file {ref.get('daily_import_kWh')}), "
          f"cost {sum(r['cost'] for r in res_R.values()):.2f} DKK (file {ref.get('cost_DKK')})")

    fig_import_vs_cap(com, res_R, res_I, res_C, out_dir)
    fig_load_profiles(com, res_R, res_I, res_C, out_dir, args.asset)
    fig_shift_heatmap(com, res_I, res_C, out_dir)
    fig_batteries(com, res_R, res_I, res_C, out_dir, args.battery)
    fig_cost_breakdown(com, res_R, res_I, res_C, out_dir)
    fig_settlement(com, res_R, res_I, res_C, out_dir)

    if not args.no_sweeps:
        print("Sweep over the discount beta ...")
        betas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.75, 0.9, 1.0]
        sw_b = sweep(com, "beta", betas, res_R)
        fig_sensitivity(sw_b, r"tariff discount $\beta^{DSO}$", com.contract.tariff_discount_ratio, out_dir,
                        "F7_sensitivity_discount")
        print("Sweep over the cap tightness f ...")
        fs = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2.0]
        sw_f = sweep(com, "f", fs, res_R)
        fig_sensitivity(sw_f, r"cap energy factor $f$ (cap = $f\,E^R/24$; smaller = tighter)",
                        com.contract.capacity_limit_daily_energy_factor, out_dir, "F8_sensitivity_cap")

    if args.map:
        print("Map beta x f ...")
        fig_contract_map(com, np.linspace(0, 1, 11), np.linspace(0.8, 2.0, 13), out_dir, res_R)


if __name__ == "__main__":
    main()
