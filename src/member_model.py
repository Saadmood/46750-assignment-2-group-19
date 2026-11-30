"""One community member = one Assignment 1 consumer, scheduling its own appliances against given prices.

The SAME linear program is used in three places of the assignment, only the prices change:

    reference model R   import price  p_t + tau_imp,  export price  p_t - tau_exp   (alone, full tariffs)
    response to DP      import price  x_t,            export price  x_t             (posted internal price)
    individual model I  discounted tariffs + own cap  (not needed in Question 3, not implemented here)

Member problem (all quantities per hour t, kWh/h = kW):

    min   sum_t  pi_imp_t q_imp_t - pi_exp_t q_exp_t            energy bill
        + c_L    sum_t (d_up_t + d_dn_t)                         linear disutility |l_t - l_ref_t|
        + c_PV   sum_t g_t                                       PV marginal cost
    s.t.  q_imp_t - q_exp_t = l_t + p_ch_t - p_dis_t - g_t        member balance            : lambda_t
          l_t - l_ref_t     = d_up_t - d_dn_t                     deviation split
          load_lower_t <= l_t <= load_upper_t                     hourly bounds (ref +- 1 kWh, within 0-3)
          sum_t l_t >= E_min                                      daily minimum             : mu_E
          0 <= g_t <= pv_available_t                              PV (curtailment allowed)
          s_t = s_{t-1} + eta_ch p_ch_t - p_dis_t / eta_dis        battery state of charge
          0 <= s_t <= S_max, 0 <= p_ch_t <= P_ch, 0 <= p_dis_t <= P_dis
          s_T = s_0                                               END-OF-DAY CHOICE (see END_OF_DAY), as in Q1/Q2
          q_imp_t, q_exp_t, d_up_t, d_dn_t >= 0

It is an LP, so for given prices its KKT conditions are necessary and sufficient. With a LINEAR disutility the optimal
schedule is in general NOT unique (a member is indifferent in some hours): see `community_evaluation.py` for how the
evaluation picks one schedule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import gurobipy as gp
from gurobipy import GRB

# End-of-day battery treatment (the assignment leaves it to us). Same choice as the group's Q1/Q2 code: the battery ends
# the day at exactly its initial state of charge, so it cannot "sell" the energy it was given at the start of the day.
END_OF_DAY = "equal_initial"     # or "at_least_initial", "free"


@dataclass
class MemberSchedule:
    """Optimal schedule of one member for one set of prices. Units: kWh/h per hour, DKK for costs."""
    consumer_id: str
    q_net: np.ndarray            # net consumption q_t = q_imp_t - q_exp_t (> 0 imports, < 0 exports)
    q_imp: np.ndarray
    q_exp: np.ndarray
    load: np.ndarray             # l_t
    pv: np.ndarray               # g_t used
    p_ch: np.ndarray
    p_dis: np.ndarray
    soc: np.ndarray
    bill: float                  # sum_t pi_imp q_imp - pi_exp q_exp
    disutility: float            # c_L sum |l - l_ref|
    pv_cost: float               # c_PV sum g
    objective: float             # bill + disutility + pv_cost (the member's total cost)
    duals: dict = field(default_factory=dict)   # balance multipliers lambda_t, daily-minimum multiplier mu_E


_ENV = None


def add_member(md, m, prefix=""):
    """Add one member's variables and constraints (its feasible set) to the Gurobi model ``md``.

    Returns a dict with the variables (q_imp, q_exp, l, d_up, d_dn, g, p_ch, p_dis, s: lists of 24) and the
    constraints (balance, daily_min). Used by ``solve_member`` (one member alone) and by the community models
    (optimistic evaluation, and the scenario-indexed lower levels of SDP), so the member is written ONCE.
    """
    T = m.n_hours
    P = f"{prefix}{m.consumer_id}"
    v = {}
    v["q_imp"] = [md.addVar(lb=0.0, name=f"{P}.q_imp[{t}]") for t in range(T)]
    v["q_exp"] = [md.addVar(lb=0.0, name=f"{P}.q_exp[{t}]") for t in range(T)]
    v["l"] = [md.addVar(lb=float(m.load_lower_kWh[t]), ub=float(m.load_upper_kWh[t]), name=f"{P}.l[{t}]") for t in range(T)]
    v["d_up"] = [md.addVar(lb=0.0, name=f"{P}.d_up[{t}]") for t in range(T)]
    v["d_dn"] = [md.addVar(lb=0.0, name=f"{P}.d_dn[{t}]") for t in range(T)]
    v["g"] = [md.addVar(lb=0.0, ub=float(m.pv_available[t]), name=f"{P}.g[{t}]") for t in range(T)]
    if m.has_battery:
        eta_c, eta_d = m.battery_charging_efficiency, m.battery_discharging_efficiency
        v["p_ch"] = [md.addVar(lb=0.0, ub=m.battery_max_charge_kW, name=f"{P}.p_ch[{t}]") for t in range(T)]
        v["p_dis"] = [md.addVar(lb=0.0, ub=m.battery_max_discharge_kW, name=f"{P}.p_dis[{t}]") for t in range(T)]
        v["s"] = [md.addVar(lb=0.0, ub=m.battery_capacity_kWh, name=f"{P}.s[{t}]") for t in range(T)]
        for t in range(T):
            prev = m.battery_initial_soc_kWh if t == 0 else v["s"][t - 1]
            md.addConstr(v["s"][t] == prev + eta_c * v["p_ch"][t] - v["p_dis"][t] / eta_d, name=f"{P}.soc[{t}]")
        if END_OF_DAY == "equal_initial":
            md.addConstr(v["s"][T - 1] == m.battery_initial_soc_kWh, name=f"{P}.end_of_day")
        elif END_OF_DAY == "at_least_initial":
            md.addConstr(v["s"][T - 1] >= m.battery_initial_soc_kWh, name=f"{P}.end_of_day")
    else:
        v["p_ch"] = v["p_dis"] = v["s"] = [0.0] * T
    v["balance"] = [md.addConstr(v["q_imp"][t] - v["q_exp"][t] == v["l"][t] + v["p_ch"][t] - v["p_dis"][t] - v["g"][t],
                                 name=f"{P}.balance[{t}]") for t in range(T)]
    for t in range(T):
        md.addConstr(v["l"][t] - float(m.reference_load[t]) == v["d_up"][t] - v["d_dn"][t], name=f"{P}.dev[{t}]")
    v["daily_min"] = md.addConstr(gp.quicksum(v["l"]) >= float(m.min_daily_energy_kWh), name=f"{P}.daily_min")
    return v


def member_cost_terms(m, v, import_price, export_price):
    """The three parts of the member's cost as Gurobi expressions: (bill, disutility, PV cost)."""
    T = m.n_hours
    bill = gp.quicksum(float(import_price[t]) * v["q_imp"][t] - float(export_price[t]) * v["q_exp"][t] for t in range(T))
    disu = m.linear_disutility * gp.quicksum(v["d_up"][t] + v["d_dn"][t] for t in range(T))
    pvc = m.pv_marginal_cost * gp.quicksum(v["g"])
    return bill, disu, pvc


def read_schedule(m, v, bill, disu, pvc, objective) -> MemberSchedule:
    """Read a solved member's variables into a MemberSchedule."""
    val = lambda xs: np.array([x if isinstance(x, float) else x.X for x in xs])
    q_imp, q_exp = val(v["q_imp"]), val(v["q_exp"])
    return MemberSchedule(
        consumer_id=m.consumer_id, q_net=q_imp - q_exp, q_imp=q_imp, q_exp=q_exp, load=val(v["l"]), pv=val(v["g"]),
        p_ch=val(v["p_ch"]), p_dis=val(v["p_dis"]), soc=val(v["s"]),
        bill=float(bill.getValue()), disutility=float(disu.getValue()), pv_cost=float(pvc.getValue()),
        objective=float(objective),
        duals=dict(balance=np.array([c.Pi for c in v["balance"]]) if v["balance"][0].Pi is not None else None,
                   daily_min=v["daily_min"].Pi),
    )


def env():
    """A quiet Gurobi environment (no licence banner, no log), shared by all models of this package."""
    global _ENV
    if _ENV is None:
        e = gp.Env(empty=True)
        e.setParam("OutputFlag", 0)
        _ENV = e.start()
    return _ENV


def solve_member(m, import_price, export_price) -> MemberSchedule:
    """Solve one member's LP for the given hourly prices.

    m             : an Assignment 1 ``InputData`` (from ``data_loader`` or ``q3_scenarios.members_for_scenario``)
    import_price  : 24 values, DKK/kWh paid per kWh imported
    export_price  : 24 values, DKK/kWh received per kWh exported (must be <= import_price, else the LP is unbounded)
    """
    pi_i, pi_e = np.asarray(import_price, float), np.asarray(export_price, float)
    if (pi_e > pi_i + 1e-9).any():
        raise ValueError("export price above import price: the member could buy and sell the same kWh for a profit")
    md = gp.Model(f"member_{m.consumer_id}", env=env())
    v = add_member(md, m)
    bill, disu, pvc = member_cost_terms(m, v, pi_i, pi_e)
    md.setObjective(bill + disu + pvc, GRB.MINIMIZE)
    md.optimize()
    if md.Status != GRB.OPTIMAL:
        raise RuntimeError(f"member {m.consumer_id}: LP not optimal (status {md.Status})")
    out = read_schedule(m, v, bill, disu, pvc, md.ObjVal)
    md.dispose()
    return out


# ---------------------------------------------------------------------------------------------- convenient wrappers
def solve_alone(m) -> MemberSchedule:
    """Reference model R for one member: alone behind its own meter, day-ahead price plus FULL tariffs."""
    p = m.energy_price
    return solve_member(m, p + m.import_tariff, p - m.export_tariff)


def solve_at_internal_price(m, x) -> MemberSchedule:
    """The member's best response to the posted internal price x_t (models DP / SDP): it buys and sells at x_t."""
    x = np.asarray(x, float)
    return solve_member(m, x, x)


def solve_individual_contract(m, contract) -> MemberSchedule:
    """Model I for one member (same as solve_individual(member, contract) in q1_model.py): day-ahead price, DISCOUNTED
    tariffs (1-beta) tau on its own import below its own cap and on its export, penalty alpha on its import above
    cap_i,t = kappa_i cap_t (the exceeding kWh pay the penalty instead of the tariff, as in Q1)."""
    p = m.energy_price
    a = (1 - contract.tariff_discount_ratio) * m.import_tariff
    b = (1 - contract.tariff_discount_ratio) * m.export_tariff
    alpha, cap = contract.penalty_DKK_per_kWh, contract.individual_capacity_limit_kW[m.consumer_id]
    md = gp.Model(f"I_{m.consumer_id}", env=env())
    v = add_member(md, m)
    e = [md.addVar(lb=0.0, name=f"e[{t}]") for t in range(m.n_hours)]
    for t in range(m.n_hours):
        md.addConstr(e[t] >= v["q_imp"][t] - float(cap[t]), name=f"exceed[{t}]")
    bill, disu, pvc = member_cost_terms(m, v, p + a, p - b)
    pen = gp.quicksum((alpha - a) * e[t] for t in range(m.n_hours))
    md.setObjective(bill + pen + disu + pvc, GRB.MINIMIZE)
    md.optimize()
    if md.Status != GRB.OPTIMAL:
        raise RuntimeError(f"member {m.consumer_id}: model I not optimal (status {md.Status})")
    out = read_schedule(m, v, bill + pen, disu, pvc, md.ObjVal)
    md.dispose()
    return out
