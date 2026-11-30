"""Question 3 - evaluation of a posted price vector x on a set of scenarios (in-sample or out-of-sample).

This is step 3 of the lecture's evaluation protocol: the here-and-now decision (the 24 internal prices x_t) is FIXED, and
in every scenario only the wait-and-see decisions are re-optimised - here the members' own responses to x. Every model
of Question 3 (the deterministic baseline DP, SDP^E, and the risk-aware variants of the teammate) must be evaluated with
THIS function on the SAME scenario sets, so that differences come from the decisions, not from the evaluation.

For one scenario s and prices x:

    members      each member i solves its LP at x (buys and sells at x_t)                     -> q_{i,t,s}
    meter        net_t = sum_i q_{i,t,s};  P_imp = max(net, 0),  P_exp = max(-net, 0)
    exceedance   e_t = max(P_imp_t - cap_t, 0)
    DSO cost     sum_t p_t (P_imp - P_exp) + (1-beta)(tau_imp (P_imp - e_t) + tau_exp P_exp) + alpha e_t   (paid by the manager;
                 as in Q1, the kWh above the cap pay the penalty instead of the tariff)
    collected    sum_i sum_t x_t q_{i,t,s}                                                      (paid by the members)
    budget       surplus_s = collected - DSO cost            (budget balance holds if >= 0)
    IR           gain_{i,s} = cost in the outside option (model I or R, same scenario) - cost in the community at x  (>= 0)
    welfare      W_s = - (DSO cost + sum_i disutility + sum_i PV cost)   (payments inside the community cancel)

Tie-breaking (indifference). With a linear disutility a member's best response is a SET. Two rules are offered:
    "independent" : each member's LP is solved alone; the solver picks one optimal schedule (arbitrary, reproducible)
    "optimistic"  : one joint LP picks, among all members' optimal schedules, the combination that maximises the
                    community's welfare (DSO cost + disutility + PV cost) - exactly what DP/SDP anticipate.
State which one a number comes from. (A pessimistic rule would maximise the DSO cost: a MILP, not implemented.)
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB

from src import member_model as mm
from src import q3_scenarios as q3s
from src.data_loader import CommunityData

TOL = 1e-6


@dataclass
class ScenarioResult:
    """Everything measured in one scenario for one price vector. Energy in kWh, money in DKK."""
    scenario_id: int | str
    probability: float
    net: np.ndarray              # community net import per hour (kWh/h)
    P_imp: np.ndarray
    P_exp: np.ndarray
    exceedance: np.ndarray       # kWh above the cap per hour
    dso_energy: float            # sum p (P_imp - P_exp)
    dso_tariffs: float           # (1-beta)(tau_imp (P_imp - e) + tau_exp P_exp)
    dso_penalty: float           # alpha sum e
    dso_cost: float              # the three above
    collected: float             # sum_i sum_t x_t q_{i,t}
    budget_surplus: float        # collected - dso_cost
    disutility: float
    pv_cost: float
    welfare: float
    member_cost: dict            # i -> cost at x (bill + disutility + PV cost)
    member_alone: dict           # i -> cost in model R (same scenario)
    ir_gain: dict                # i -> member_alone - member_cost
    schedules: list = field(default_factory=list, repr=False)


# ------------------------------------------------------------------------------------------ cache of model R costs
_ALONE_CACHE: dict = {}


def alone_costs(com: CommunityData, scenario: dict, members=None, outside: str = "I") -> dict:
    """Cost of every member in its outside option in this scenario: "I" (individual contract, as the group's Q2) or
    "R" (alone, full tariffs). It does not depend on x, so it is computed once per scenario and cached."""
    key = (outside, com.community, com.day, str(scenario["id"]),
           tuple(round(v, 12) for v in scenario["theta"]["profile"].values()),
           tuple(round(v, 12) for v in scenario["theta"]["cL"].values()), com.contract.tariff_discount_ratio,
           com.contract.penalty_DKK_per_kWh, float(com.contract.capacity_limit_kW[0]))
    if key not in _ALONE_CACHE:
        members = members or q3s.members_for_scenario(com, scenario)
        solve = mm.solve_alone if outside == "R" else (lambda m: mm.solve_individual_contract(m, com.contract))
        _ALONE_CACHE[key] = {m.consumer_id: solve(m).objective for m in members}
    return _ALONE_CACHE[key]


# ------------------------------------------------------------------------------------------ responses at x
def responses_independent(members, x) -> list[mm.MemberSchedule]:
    """Each member solved alone at the internal price x (solver's choice among optimal schedules)."""
    return [mm.solve_at_internal_price(m, x) for m in members]


def responses_optimistic(com: CommunityData, members, x) -> list[mm.MemberSchedule]:
    """Among every member's optimal schedules at x, the combination that maximises welfare (the DP/SDP anticipation).

    Step 1: each member's optimal cost V_i at x.  Step 2: one LP over all members, each constrained to cost <= V_i
    (+ tolerance), minimising DSO cost + disutility + PV cost. Both steps are LPs.
    """
    x = np.asarray(x, float)
    V = {m.consumer_id: mm.solve_at_internal_price(m, x).objective for m in members}
    c, T = com.contract, len(x)
    p, ti, te = com.energy_price, com.import_tariff, com.export_tariff
    md = gp.Model("optimistic_response", env=mm.env())
    Pi = [md.addVar(lb=0.0, name=f"P_imp[{t}]") for t in range(T)]
    Pe = [md.addVar(lb=0.0, name=f"P_exp[{t}]") for t in range(T)]
    e = [md.addVar(lb=0.0, name=f"e[{t}]") for t in range(T)]
    vs, terms = [], []
    for m in members:
        v = mm.add_member(md, m)
        bill, disu, pvc = mm.member_cost_terms(m, v, x, x)
        md.addConstr(bill + disu + pvc <= V[m.consumer_id] + TOL * max(1.0, abs(V[m.consumer_id])), name=f"{m.consumer_id}.opt")
        vs.append(v); terms.append((bill, disu, pvc))
    for t in range(T):
        md.addConstr(Pi[t] - Pe[t] == gp.quicksum(v["q_imp"][t] - v["q_exp"][t] for v in vs), name=f"meter[{t}]")
        md.addConstr(e[t] >= Pi[t] - float(c.capacity_limit_kW[t]), name=f"exceed[{t}]")
    a, b = (1 - c.tariff_discount_ratio) * ti, (1 - c.tariff_discount_ratio) * te
    local = gp.quicksum(tr[1] + tr[2] for tr in terms)
    md.setObjective(gp.quicksum(float(p[t]) * (Pi[t] - Pe[t]) + a * (Pi[t] - e[t]) + b * Pe[t]
                                + c.penalty_DKK_per_kWh * e[t] for t in range(T)) + local, GRB.MINIMIZE)
    md.optimize()
    if md.Status != GRB.OPTIMAL:
        raise RuntimeError(f"optimistic response LP not optimal (status {md.Status})")
    out = [mm.read_schedule(m, v, *tr, sum(t.getValue() for t in tr)) for m, v, tr in zip(members, vs, terms)]
    md.dispose()
    return out


# ------------------------------------------------------------------------------------------ one scenario, one x
def settle(com: CommunityData, x, schedules, alone: dict, scenario_id, probability) -> ScenarioResult:
    """All the metrics of one scenario from the members' schedules at x (see the module docstring)."""
    x = np.asarray(x, float)
    c = com.contract
    beta, alpha = c.tariff_discount_ratio, c.penalty_DKK_per_kWh
    net = sum(s.q_net for s in schedules)
    P_imp, P_exp = np.maximum(net, 0.0), np.maximum(-net, 0.0)
    exc = np.maximum(P_imp - c.capacity_limit_kW, 0.0)
    dso_energy = float(com.energy_price @ (P_imp - P_exp))
    dso_tariffs = float((1 - beta) * (com.import_tariff * (P_imp - exc).sum() + com.export_tariff * P_exp.sum()))
    dso_penalty = float(alpha * exc.sum())
    dso = dso_energy + dso_tariffs + dso_penalty
    collected = float(sum(x @ s.q_net for s in schedules))
    disu = float(sum(s.disutility for s in schedules))
    pvc = float(sum(s.pv_cost for s in schedules))
    cost = {s.consumer_id: s.objective for s in schedules}
    return ScenarioResult(
        scenario_id=scenario_id, probability=probability, net=net, P_imp=P_imp, P_exp=P_exp, exceedance=exc,
        dso_energy=dso_energy, dso_tariffs=dso_tariffs, dso_penalty=dso_penalty, dso_cost=dso,
        collected=collected, budget_surplus=collected - dso, disutility=disu, pv_cost=pvc, welfare=-(dso + disu + pvc),
        member_cost=cost, member_alone=dict(alone), ir_gain={i: alone[i] - cost[i] for i in cost}, schedules=schedules,
    )


def evaluate(com: CommunityData, x, scenarios: list[dict], tie_break: str = "optimistic", outside: str = "I") -> list[ScenarioResult]:
    """Evaluate the fixed prices x on every scenario of the set (the out-of-sample step of the protocol)."""
    out = []
    for s in scenarios:
        members = q3s.members_for_scenario(com, s)
        alone = alone_costs(com, s, members, outside)
        sched = responses_optimistic(com, members, x) if tie_break == "optimistic" else responses_independent(members, x)
        out.append(settle(com, x, sched, alone, s["id"], s["probability"]))
    return out


# ------------------------------------------------------------------------------------------ tables of metrics
def per_scenario_table(results: list[ScenarioResult], ir_tol: float = 1e-4) -> pd.DataFrame:
    """One row per scenario: the distributions asked for by the assignment (objective and constraint satisfaction)."""
    rows = []
    for r in results:
        g = np.array(list(r.ir_gain.values()))
        rows.append(dict(
            scenario=r.scenario_id, prob=r.probability, welfare=r.welfare, dso_cost=r.dso_cost,
            dso_energy=r.dso_energy, dso_tariffs=r.dso_tariffs, dso_penalty=r.dso_penalty, disutility=r.disutility,
            pv_cost=r.pv_cost, collected=r.collected, budget_surplus=r.budget_surplus,
            bb_violated=r.budget_surplus < -ir_tol, exceed_kWh=r.exceedance.sum(), hours_above_cap=int((r.exceedance > 1e-6).sum()),
            peak_kW=r.P_imp.max(), import_kWh=r.P_imp.sum(), export_kWh=r.P_exp.sum(),
            ir_violations=int((g < -ir_tol).sum()), ir_worst_gain=g.min(), ir_shortfall_total=-np.minimum(g, 0).sum(),
        ))
    return pd.DataFrame(rows)


def per_member_table(results: list[ScenarioResult]) -> pd.DataFrame:
    """Rows = members, columns = expected gain over being alone, worst gain, share of scenarios where IR fails."""
    ids = list(results[0].ir_gain)
    G = np.array([[r.ir_gain[i] for i in ids] for r in results])
    w = np.array([r.probability for r in results])
    return pd.DataFrame(dict(member=ids, expected_gain=w @ G, worst_gain=G.min(0),
                             prob_ir_violated=w @ (G < -1e-4))).set_index("member")


def summary(results: list[ScenarioResult], name: str = "") -> pd.Series:
    """Probability-weighted means plus the tails of the main quantities (one column per model in the report)."""
    df = per_scenario_table(results)
    w = df["prob"].to_numpy()
    E = lambda col: float(w @ df[col].to_numpy())
    q = lambda col, a: float(np.quantile(df[col], a))
    return pd.Series({
        "E[welfare]": E("welfare"), "welfare 5%": q("welfare", 0.05), "E[DSO cost]": E("dso_cost"),
        "E[penalty]": E("dso_penalty"), "penalty 95%": q("dso_penalty", 0.95),
        "E[budget surplus]": E("budget_surplus"), "P(budget violated)": E("bb_violated"),
        "budget surplus 5%": q("budget_surplus", 0.05),
        "E[exceedance kWh]": E("exceed_kWh"), "exceedance 95%": q("exceed_kWh", 0.95), "E[hours above cap]": E("hours_above_cap"),
        "E[# IR violations]": E("ir_violations"), "P(any IR violated)": float(w @ (df["ir_violations"] > 0)),
        "worst IR gain": float(df["ir_worst_gain"].min()),
    }, name=name)
