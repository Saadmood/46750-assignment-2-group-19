"""Questions 2 and 3 - the community manager's pricing problem, deterministic (DP) and stochastic (SDP), in ONE class.

    DP      = PricingModel(com, [expected scenario])          one scenario, theta = 1  (Question 2, baseline of Q3)
    SDP^E   = PricingModel(com, N in-sample scenarios)        one price vector x, N scenario-indexed lower levels

Bilevel structure (optimistic):
    upper level (manager):  chooses ONE hourly internal price vector x_t, the same for all members and all scenarios
    lower levels:           in every scenario s, every member i schedules its appliances against x (an LP)

Single-level reformulation: every lower-level LP is replaced by its KKT conditions (necessary and sufficient, LP),
complementarities by big-M (one binary per pair), and the payments x_t q_{i,t,s} - bilinear - by strong duality.

Member LP in scenario s (written in the deviation variables of the hourly bounds, equivalent to member_model.py):
    min_y   sum_t x_t q_t + c_L sum_t (u_t + d_t) + c_PV sum_t g_t
    s.t.    q_t - u_t + d_t - p_ch_t + p_dis_t + g_t = l_ref_t          (lambda_t, free)  net consumption, l_t = l_ref_t + u_t - d_t
            sum_t (u_t - d_t) >= E_min - sum_t l_ref_t                   (nu >= 0)         daily minimum (= 0 by the rule E_min = sum l_ref)
            0 <= u_t <= U_t = l_upper_t - l_ref_t                        (su_lo, su_up)    upward deviation
            0 <= d_t <= D_t = l_ref_t - l_lower_t                        (sd_lo, sd_up)    downward deviation
            0 <= g_t <= G_t = PV available                               (sg_lo, sg_up)
            s_t - s_{t-1} - eta_ch p_ch_t + p_dis_t / eta_dis = 0         (psi_t, free)     battery (s_{-1} = s_0)
            0 <= p_ch_t <= P_ch, 0 <= p_dis_t <= P_dis, 0 <= s_t <= S     (sigma's)
            s_{T-1} = s_0                                                (omega, free)     end of day, as in Q1
    q_t is FREE: the member buys and sells at the same price x_t, so import and export need not be split.

KKT, with the Lagrangian L = f - sum(multiplier x constraint written as "= 0" or ">= 0"):
    dL/dq_t   : x_t - lambda_t = 0                                   -> lambda_t = x_t (substituted)
    dL/du_t   : c_L + x_t - nu - su_lo_t + su_up_t = 0
    dL/dd_t   : c_L - x_t + nu - sd_lo_t + sd_up_t = 0
    dL/dg_t   : c_PV - x_t - sg_lo_t + sg_up_t = 0
    dL/dpch_t : x_t + eta_ch psi_t - sc_lo_t + sc_up_t = 0
    dL/dpdis_t: -x_t - psi_t / eta_dis - sdis_lo_t + sdis_up_t = 0
    dL/ds_t   : -psi_t + psi_{t+1} - ss_lo_t + ss_up_t = 0   (t < T-1);   -psi_{T-1} - omega - ss_lo + ss_up = 0  (t = T-1)
    complementarity: every bound slack _|_ its multiplier;  sign: every sigma, nu >= 0.
    Strong duality: member cost = D_i = sum_t x_t l_ref_t + nu (E_min - sum l_ref) - sum_t (su_up U + sd_up D + sg_up G
                    + sc_up P_ch + sdis_up P_dis + ss_up S) + (psi_0 + omega) s_0          -> LINEAR in x and the duals
    so the payment x'q = D_i - c_L sum(u + d) - c_PV sum g is linear: no bilinear term in budget balance or IR.

Upper level, per scenario s (exact metering: import and export are not both positive, the exceedance is exact):
    G_t = sum_i q_{i,t,s} = P_imp_t - P_exp_t,   e_t = max(P_imp_t - cap_t, 0)
    DSO cost_s = sum_t p_t (P_imp - P_exp) + a (P_imp - e) + b P_exp + alpha e,   a, b = (1 - beta) tau_imp, tau_exp
    objective  : min sum_s pi_s [ DSO cost_s + sum_i (c_L sum(u + d) + c_PV sum g) ]          (= max expected welfare)
    budget     : "expectation":     sum_s pi_s (sum_i payment_{i,s} - DSO cost_s)  = 0   (or >= 0)
                 "every_scenario":  sum_i payment_{i,s} - DSO cost_s = 0 (or >= 0) for every s
    IR         : "expectation":     sum_s pi_s (D_{i,s} - alone_{i,s}) <= 0  for every member i
                 "every_scenario":  D_{i,s} <= alone_{i,s}  for every i and s
    with alone_{i,s} the member's cost in the chosen outside option (R or I) in scenario s; soft IR adds a penalised slack.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src import member_model as mm
from src import q3_scenarios as q3s
from src.data_loader import CommunityData

EPS = 1e-9


@dataclass
class PricingResult:
    status: str
    x: np.ndarray                    # posted prices (DKK/kWh)
    objective: float                 # expected (DSO cost + disutility + PV cost) = - expected welfare, DKK
    mip_gap: float
    runtime: float
    size: dict                       # numbers of variables, binaries, constraints
    anticipated: list = field(default_factory=list)   # per scenario: dict of the anticipated outcome (see read_solution)


def _bound_width(lo, hi):
    return max(0.0, float(hi) - float(lo))


class PricingModel:
    """One parametrised model for DP (one scenario) and the risk-neutral SDP^E (N scenarios).

    com           : CommunityData (contract terms are read from com.contract)
    scenarios     : list of joint scenarios (q3_scenarios); [q3s.expected_scenario(com)] gives DP
    require_bb    : impose budget balance;  bb_sense "eq" (payments = cost) or "geq" (no deficit)
    require_ir    : impose individual rationality against `outside` ("R" alone at full tariffs, or "I" individual contract)
    mode          : "expectation" (SDP^E, the base stochastic model) or "every_scenario" (all in-sample scenarios)
    soft_ir       : IR with a slack penalised by ir_penalty DKK per DKK of violation (keeps the model feasible)
    price bounds  : x_t in [price_lb, price_ub]
    big-M         : primal M from the variable bounds (tight, automatic); dual M = big_m_dual
    """

    def __init__(self, com: CommunityData, scenarios: list[dict], *, require_bb=False, bb_sense="eq", require_ir=False,
                 outside="R", mode="expectation", soft_ir=False, ir_penalty=1000.0, price_lb=0.0, price_ub=15.0,
                 big_m_dual=60.0, time_limit=600.0, mip_gap=0.005, threads=0, verbose=False, start_x=None,
                 complementarity="bigM", mip_focus=0):
        self.com, self.scenarios = com, scenarios
        self.require_bb, self.bb_sense, self.require_ir, self.outside = require_bb, bb_sense, require_ir, outside
        self.mode, self.soft_ir, self.ir_penalty = mode, soft_ir, ir_penalty
        self.price_lb, self.price_ub, self.Md = price_lb, price_ub, big_m_dual
        self.time_limit, self.mip_gap, self.threads, self.verbose = time_limit, mip_gap, threads, verbose
        self.start_x = start_x     # optional warm start of the prices (e.g. DP's prices for SDP); Gurobi completes the rest
        self.complementarity = complementarity   # "bigM" (one binary per pair) or "sos1" (Gurobi SOS1 constraints, no M)
        self.mip_focus = mip_focus               # Gurobi MIPFocus: 1 = find good feasible solutions quickly
        self.T = list(range(len(com.energy_price)))
        self.members_s = [q3s.members_for_scenario(com, s) for s in scenarios]
        self.alone = None
        if require_ir:
            solve = mm.solve_alone if outside == "R" else (lambda m: mm.solve_individual_contract(m, com.contract))
            self.alone = [{m.consumer_id: solve(m).objective for m in mem} for mem in self.members_s]
        self.md = None

    # ------------------------------------------------------------------------------------------ complementarity
    def _comp(self, slack, dual, Mp, name):
        """0 <= slack _|_ dual >= 0.  bigM: one binary z, slack <= Mp z, dual <= Md (1 - z).
        sos1: an auxiliary variable w = slack and an SOS1 set {w, dual} (at most one of them non-zero)."""
        if self.complementarity == "sos1":
            w = self.md.addVar(lb=0.0, name=f"w.{name}")
            self.md.addConstr(w == slack, name=f"ws.{name}")
            self.md.addSOS(GRB.SOS_TYPE1, [w, dual])
            self.n_comp += 1
            return
        z = self.md.addVar(vtype=GRB.BINARY, name=f"z.{name}")
        self.md.addConstr(slack <= Mp * z, name=f"cp.{name}")
        self.md.addConstr(dual <= self.Md * (1 - z), name=f"cd.{name}")
        self.n_comp += 1

    def _bounded(self, lo, hi, name):
        """A primal variable with bounds [lo, hi]; None if the interval is empty (the variable is fixed at lo = hi)."""
        return None if _bound_width(lo, hi) < EPS else self.md.addVar(lb=float(lo), ub=float(hi), name=name)

    # ------------------------------------------------------------------------------------------ one lower level
    def _add_lower_level(self, m, s):
        """Primal feasibility, stationarity, complementarity and the strong-duality cost of member m in scenario s."""
        md, T, x, Md = self.md, self.T, self.x, self.Md
        P = f"{m.consumer_id}.s{s}"
        cL, cpv = float(m.linear_disutility), float(m.pv_marginal_cost)
        ref = np.asarray(m.reference_load, float)
        U = np.asarray(m.load_upper_kWh, float) - ref
        D = ref - np.asarray(m.load_lower_kWh, float)
        G = np.asarray(m.pv_available, float)
        E_extra = float(m.min_daily_energy_kWh) - ref.sum()
        zero = lambda v: 0.0 if v is None else v
        def free(nm):
            v = md.addVar(lb=-Md, ub=Md, name=nm); self.duals.append(v); return v

        def pos(nm):
            v = md.addVar(lb=0.0, ub=Md, name=nm); self.duals.append(v); return v

        q = [md.addVar(lb=-GRB.INFINITY, name=f"{P}.q[{t}]") for t in T]
        u = [self._bounded(0.0, U[t], f"{P}.u[{t}]") for t in T]
        d = [self._bounded(0.0, D[t], f"{P}.d[{t}]") for t in T]
        g = [self._bounded(0.0, G[t], f"{P}.g[{t}]") for t in T]
        bat = m.has_battery
        if bat:
            Pc, Pd, S = m.battery_max_charge_kW, m.battery_max_discharge_kW, m.battery_capacity_kWh
            ec, ed, s0 = m.battery_charging_efficiency, m.battery_discharging_efficiency, m.battery_initial_soc_kWh
            ch = [md.addVar(lb=0.0, ub=Pc, name=f"{P}.pch[{t}]") for t in T]
            dis = [md.addVar(lb=0.0, ub=Pd, name=f"{P}.pdis[{t}]") for t in T]
            soc = [md.addVar(lb=0.0, ub=S, name=f"{P}.s[{t}]") for t in T]
        else:
            ch = dis = soc = [None] * len(T)

        # ---- primal feasibility
        for t in T:
            md.addConstr(q[t] - zero(u[t]) + zero(d[t]) - zero(ch[t]) + zero(dis[t]) + zero(g[t]) == float(ref[t]), name=f"{P}.bal[{t}]")
        e_slack = gp.quicksum(zero(u[t]) - zero(d[t]) for t in T) - E_extra
        md.addConstr(e_slack >= 0, name=f"{P}.daily")
        if bat:
            for t in T:
                prev = s0 if t == 0 else soc[t - 1]
                md.addConstr(soc[t] - prev - ec * ch[t] + dis[t] / ed == 0, name=f"{P}.soc[{t}]")
            md.addConstr(soc[T[-1]] == s0, name=f"{P}.eod")

        # ---- duals, stationarity, complementarity
        nu = pos(f"{P}.nu")
        self._comp(e_slack, nu, float(np.sum(U)) + float(np.sum(D)) + abs(E_extra) + 1.0, f"{P}.daily")
        dual_obj = gp.quicksum(float(ref[t]) * x[t] for t in T) + E_extra * nu
        for t in T:
            if u[t] is not None:
                lo, up = pos(f"{P}.su_lo[{t}]"), pos(f"{P}.su_up[{t}]")
                md.addConstr(cL + x[t] - nu - lo + up == 0, name=f"{P}.st_u[{t}]")
                self._comp(u[t], lo, U[t], f"{P}.u_lo[{t}]"); self._comp(U[t] - u[t], up, U[t], f"{P}.u_up[{t}]")
                dual_obj -= float(U[t]) * up
            if d[t] is not None:
                lo, up = pos(f"{P}.sd_lo[{t}]"), pos(f"{P}.sd_up[{t}]")
                md.addConstr(cL - x[t] + nu - lo + up == 0, name=f"{P}.st_d[{t}]")
                self._comp(d[t], lo, D[t], f"{P}.d_lo[{t}]"); self._comp(D[t] - d[t], up, D[t], f"{P}.d_up[{t}]")
                dual_obj -= float(D[t]) * up
            if g[t] is not None:
                lo, up = pos(f"{P}.sg_lo[{t}]"), pos(f"{P}.sg_up[{t}]")
                md.addConstr(cpv - x[t] - lo + up == 0, name=f"{P}.st_g[{t}]")
                self._comp(g[t], lo, G[t], f"{P}.g_lo[{t}]"); self._comp(G[t] - g[t], up, G[t], f"{P}.g_up[{t}]")
                dual_obj -= float(G[t]) * up
        if bat:
            psi = [free(f"{P}.psi[{t}]") for t in T]
            omega = free(f"{P}.omega")
            for t in T:
                clo, cup = pos(f"{P}.sc_lo[{t}]"), pos(f"{P}.sc_up[{t}]")
                dlo, dup = pos(f"{P}.sdis_lo[{t}]"), pos(f"{P}.sdis_up[{t}]")
                slo, sup = pos(f"{P}.ss_lo[{t}]"), pos(f"{P}.ss_up[{t}]")
                md.addConstr(x[t] + ec * psi[t] - clo + cup == 0, name=f"{P}.st_ch[{t}]")
                md.addConstr(-x[t] - psi[t] / ed - dlo + dup == 0, name=f"{P}.st_dis[{t}]")
                nxt = psi[t + 1] if t < T[-1] else -omega
                md.addConstr(-psi[t] + nxt - slo + sup == 0, name=f"{P}.st_s[{t}]")
                self._comp(ch[t], clo, Pc, f"{P}.ch_lo[{t}]"); self._comp(Pc - ch[t], cup, Pc, f"{P}.ch_up[{t}]")
                self._comp(dis[t], dlo, Pd, f"{P}.dis_lo[{t}]"); self._comp(Pd - dis[t], dup, Pd, f"{P}.dis_up[{t}]")
                self._comp(soc[t], slo, S, f"{P}.s_lo[{t}]"); self._comp(S - soc[t], sup, S, f"{P}.s_up[{t}]")
                dual_obj -= Pc * cup + Pd * dup + S * sup
            dual_obj += s0 * (psi[0] + omega)

        local = cL * gp.quicksum(zero(u[t]) + zero(d[t]) for t in T) + cpv * gp.quicksum(zero(g[t]) for t in T)
        return dict(q=q, u=u, d=d, g=g, ch=ch, dis=dis, soc=soc, nu=nu, cost=dual_obj, local=local, payment=dual_obj - local)

    # ------------------------------------------------------------------------------------------ build
    def build(self):
        t0 = time.time()
        md = self.md = gp.Model("SDP" if len(self.scenarios) > 1 else "DP", env=mm.env())
        md.setParam("OutputFlag", 1 if self.verbose else 0)
        md.setParam("TimeLimit", self.time_limit)
        md.setParam("MIPGap", self.mip_gap)
        if self.threads:
            md.setParam("Threads", self.threads)
        if self.mip_focus:
            md.setParam("MIPFocus", self.mip_focus)
        T, c = self.T, self.com.contract
        p = np.asarray(self.com.energy_price, float)
        a = (1 - c.tariff_discount_ratio) * self.com.import_tariff
        b = (1 - c.tariff_discount_ratio) * self.com.export_tariff
        alpha, cap = c.penalty_DKK_per_kWh, np.asarray(c.capacity_limit_kW, float)
        self.n_comp = 0
        self.duals = []
        self.x = [md.addVar(lb=self.price_lb, ub=self.price_ub, name=f"x[{t}]") for t in T]
        if self.start_x is not None:
            for v, x0 in zip(self.x, self.start_x):
                v.Start = float(min(max(x0, self.price_lb), self.price_ub))

        self.lower, self.meter = [], []
        exp_obj, exp_surplus = 0.0, 0.0
        ir_terms = {m.consumer_id: 0.0 for m in self.members_s[0]}
        Mg = sum(mb.load_max_kWh + (mb.battery_max_charge_kW or 0.0) + mb.pv_max_kW for mb in self.members_s[0]) + 1.0
        for s, (scen, members) in enumerate(zip(self.scenarios, self.members_s)):
            pi = float(scen["probability"])
            ll = {m.consumer_id: self._add_lower_level(m, s) for m in members}
            Pi = [md.addVar(lb=0.0, ub=Mg, name=f"P_imp.s{s}[{t}]") for t in T]
            Pe = [md.addVar(lb=0.0, ub=Mg, name=f"P_exp.s{s}[{t}]") for t in T]
            e = [md.addVar(lb=0.0, ub=Mg, name=f"e.s{s}[{t}]") for t in T]
            for t in T:
                md.addConstr(Pi[t] - Pe[t] == gp.quicksum(v["q"][t] for v in ll.values()), name=f"meter.s{s}[{t}]")
                md.addConstr(e[t] >= Pi[t] - cap[t], name=f"exc.s{s}[{t}]")
                if self.require_bb:      # exact metering, so that the cost in the budget equality is the real one
                    zi = md.addVar(vtype=GRB.BINARY, name=f"zimp.s{s}[{t}]")
                    md.addConstr(Pi[t] <= Mg * zi); md.addConstr(Pe[t] <= Mg * (1 - zi))
                    ze = md.addVar(vtype=GRB.BINARY, name=f"zexc.s{s}[{t}]")
                    md.addConstr(e[t] <= Pi[t] - cap[t] + Mg * (1 - ze)); md.addConstr(e[t] <= Mg * ze)
            dso = gp.quicksum(p[t] * (Pi[t] - Pe[t]) + a * (Pi[t] - e[t]) + b * Pe[t] + alpha * e[t] for t in T)
            local = gp.quicksum(v["local"] for v in ll.values())
            payments = gp.quicksum(v["payment"] for v in ll.values())
            exp_obj += pi * (dso + local)
            surplus = payments - dso
            exp_surplus += pi * surplus
            if self.require_bb and self.mode == "every_scenario":
                md.addConstr(surplus == 0 if self.bb_sense == "eq" else surplus >= 0, name=f"BB.s{s}")
            if self.require_ir:
                for i, v in ll.items():
                    gap = v["cost"] - self.alone[s][i]
                    if self.mode == "every_scenario":
                        self._ir(gap, f"{i}.s{s}")
                    else:
                        ir_terms[i] += pi * gap
            self.lower.append(ll)
            self.meter.append(dict(P_imp=Pi, P_exp=Pe, e=e, dso=dso, local=local, payments=payments))
        if self.require_bb and self.mode == "expectation":
            md.addConstr(exp_surplus == 0 if self.bb_sense == "eq" else exp_surplus >= 0, name="BB")
        if self.require_ir and self.mode == "expectation":
            for i, gap in ir_terms.items():
                self._ir(gap, i)
        self.ir_slacks = getattr(self, "ir_slacks", [])
        pen = self.ir_penalty * gp.quicksum(self.ir_slacks) if self.soft_ir else 0.0
        md.setObjective(exp_obj + pen, GRB.MINIMIZE)
        self.build_time = time.time() - t0
        return self

    def _ir(self, gap, name):
        if not hasattr(self, "ir_slacks"):
            self.ir_slacks = []
        if self.soft_ir:
            sl = self.md.addVar(lb=0.0, name=f"ir_slack.{name}")
            self.ir_slacks.append(sl)
            self.md.addConstr(gap <= sl, name=f"IR.{name}")
        else:
            self.md.addConstr(gap <= 0, name=f"IR.{name}")

    # ------------------------------------------------------------------------------------------ solve and read
    def solve(self) -> PricingResult:
        if self.md is None:
            self.build()
        md = self.md
        md.optimize()
        size = dict(variables=md.NumVars, binaries=md.NumBinVars, constraints=md.NumConstrs, complementarities=self.n_comp,
                    scenarios=len(self.scenarios), members=len(self.members_s[0]), build_time=self.build_time)
        if md.SolCount == 0:
            st = {GRB.INFEASIBLE: "infeasible", GRB.TIME_LIMIT: "time limit, no solution"}.get(md.Status, f"status {md.Status}")
            return PricingResult(st, np.full(len(self.T), np.nan), np.nan, np.nan, md.Runtime, size)
        status = "optimal" if md.Status == GRB.OPTIMAL else "time limit (feasible)"
        x = np.array([v.X for v in self.x])
        val = lambda e: e.getValue() if hasattr(e, "getValue") else float(e)
        arr = lambda xs: np.array([0.0 if v is None else v.X for v in xs])
        ant = []
        for s, (ll, mt) in enumerate(zip(self.lower, self.meter)):
            ant.append(dict(
                scenario=self.scenarios[s]["id"], probability=self.scenarios[s]["probability"],
                P_imp=arr(mt["P_imp"]), P_exp=arr(mt["P_exp"]), exceedance=arr(mt["e"]),
                dso_cost=val(mt["dso"]), local=val(mt["local"]), payments=val(mt["payments"]),
                q={i: arr(v["q"]) for i, v in ll.items()}, member_cost={i: val(v["cost"]) for i, v in ll.items()},
                alone=self.alone[s] if self.alone else None))
        gap = md.MIPGap if md.NumBinVars else 0.0
        return PricingResult(status, x, float(md.ObjVal), float(gap), float(md.Runtime), size, ant)


# ---------------------------------------------------------------------------------------------- validation
def validate(com: CommunityData, model: PricingModel, res: PricingResult, tol=1e-4) -> dict:
    """The checks of the Week 7 lecture for an MPEC solution:
    (1) re-solve every member's LP at the posted prices x: the anticipated schedule must be optimal (same cost);
    (2) the dual big-M is not binding; (3) the strong-duality cost equals the primal cost of the anticipated schedule."""
    worst_gap, n_checked = 0.0, 0
    for s, members in enumerate(model.members_s):
        for m in members:
            best = mm.solve_at_internal_price(m, res.x).objective
            ant = res.anticipated[s]["member_cost"][m.consumer_id]
            worst_gap = max(worst_gap, abs(ant - best)); n_checked += 1
    binding = [v.VarName for v in model.duals if abs(v.X) > model.Md - 1e-6]
    return dict(members_checked=n_checked, worst_cost_gap_vs_true_best_response=worst_gap,
                anticipated_responses_optimal=worst_gap < tol * 100, dual_bigM_binding=binding[:10], n_dual_bigM_binding=len(binding))
