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

Risk-aware variants (Question 3, risk management) - switches of the SAME class, one at a time:
    objective   risk_weight w > 0:  min (1 - w) E[Z] + w CVaR_alpha(Z),  Z_s = DSO cost_s + disutility_s + PV cost_s,
                linearised (Rockafellar-Uryasev):  CVaR = zeta + 1/(1-alpha) sum_s pi_s u_s,  u_s >= Z_s - zeta,  u_s >= 0
                                                                                              -> SDP^CVaR (w = 0: SDP^E)
    constraints mode "chance":  the requirements in expectation (as SDP^E) AND, in at least a share 1 - epsilon of the
                in-sample scenarios, no deficit (surplus_s >= 0) and every member at least as well off as alone:
                    v_s = 0  =>  surplus_s >= 0  and  D_{i,s} <= alone_{i,s} for all i     (Gurobi indicator constraints)
                    sum_s pi_s v_s <= epsilon,  v_s binary                                  -> SDP^CC   (joint over members,
                cc_scope "individual": one v per member for IR and one for BB, each with its own budget epsilon)     hours, BB+IR)
                epsilon = 1 gives SDP^E, epsilon = 0 gives "every_scenario" (with BB: surplus_s = 0 in every s).
                mode "cvar_ir": the requirements in expectation AND a bound on the TAIL of the violations (no binary):
                    V_s = sum_i max(D_{i,s} - alone_{i,s}, 0) + max(-surplus_s, 0)          (DKK missing in scenario s)
                    CVaR_{1-epsilon}(V) = zeta' + 1/epsilon sum_s pi_s u'_s <= delta,  u'_s >= V_s - zeta', u'_s >= 0
                                                                                              -> SDP^CVaR-c
                delta = 0 forces V_s = 0 in every scenario; a large delta gives SDP^E.
                mode "penalty": the requirements in expectation AND rho x E[V] added to the objective (soft protection,
                always feasible from the SDP^E start)                                        -> SDP^pen   (rho = 0: SDP^E)
                cc_targets "ir": the chance constraint covers IR only (BB stays in expectation); "bb": BB only.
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
    risk: dict = field(default_factory=dict)           # in-sample (anticipated) E[Z], CVaR_alpha(Z), violated scenarios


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
                 complementarity="bigM", mip_focus=0, norel_time=0.0, full_start=True,
                 relax_requirements=False, risk_weight=0.0, cvar_alpha=0.9, epsilon=0.1, cc_scope="joint", delta=0.0,
                 cc_targets="both", viol_penalty=0.0):
        if mode not in ("expectation", "every_scenario", "chance", "cvar_ir", "penalty"):
            raise ValueError(f"unknown mode {mode!r}")
        if not 0.0 <= risk_weight <= 1.0 or not 0.0 < cvar_alpha < 1.0:
            raise ValueError("risk_weight must be in [0, 1] and cvar_alpha in (0, 1)")
        if mode == "cvar_ir" and not 0.0 < epsilon <= 1.0:
            raise ValueError("cvar_ir needs epsilon in (0, 1] (the tail share of the violations)")
        self._kwargs = dict(require_bb=require_bb, bb_sense=bb_sense, require_ir=require_ir, outside=outside, mode=mode,
                            soft_ir=soft_ir, ir_penalty=ir_penalty, price_lb=price_lb, price_ub=price_ub,
                            big_m_dual=big_m_dual, threads=threads, complementarity=complementarity,
                            risk_weight=risk_weight, cvar_alpha=cvar_alpha, epsilon=epsilon, cc_scope=cc_scope, delta=delta,
                            cc_targets=cc_targets, viol_penalty=viol_penalty)
        # risk management (see the module docstring): objective w, alpha; constraints mode, epsilon, cc_scope, delta
        self.risk_weight, self.cvar_alpha = float(risk_weight), float(cvar_alpha)
        self.epsilon, self.cc_scope, self.delta = float(epsilon), cc_scope, float(delta)
        self.cc_targets, self.viol_penalty = cc_targets, float(viol_penalty)
        self.full_start = full_start             # complete MIP start (all primal, dual and complementarity values), see _complete_start
        self.relax_requirements = relax_requirements   # internal: BB and IR as penalised soft constraints (phase 1 of the complete start)
        self.start_info = None
        self.com, self.scenarios = com, scenarios
        self.require_bb, self.bb_sense, self.require_ir, self.outside = require_bb, bb_sense, require_ir, outside
        self.mode, self.soft_ir, self.ir_penalty = mode, soft_ir, ir_penalty
        self.price_lb, self.price_ub, self.Md = price_lb, price_ub, big_m_dual
        self.time_limit, self.mip_gap, self.threads, self.verbose = time_limit, mip_gap, threads, verbose
        self.start_x = start_x     # optional warm start of the prices (e.g. DP's prices for SDP); Gurobi completes the rest
        self.complementarity = complementarity   # "bigM" (one binary per pair) or "sos1" (Gurobi SOS1 constraints, no M)
        self.norel_time = norel_time             # Gurobi NoRelHeurTime: heuristic search for feasible points (seconds)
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
        if self.norel_time:
            md.setParam("NoRelHeurTime", self.norel_time)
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
        self.scen_cost, self.scen_surplus, self.scen_ir_gap = [], [], []   # Z_s, surplus_s, {i: D_is - alone_is}
        in_expectation = self.mode in ("expectation", "chance", "cvar_ir", "penalty")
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
            self.scen_cost.append(dso + local)
            self.scen_surplus.append(surplus)
            if self.require_bb and self.mode == "every_scenario" and not self.relax_requirements:
                md.addConstr(surplus == 0 if self.bb_sense == "eq" else surplus >= 0, name=f"BB.s{s}")
            if self.require_ir and not (self.relax_requirements and self.mode == "every_scenario"):
                gaps = {}
                for i, v in ll.items():
                    gap = gaps[i] = v["cost"] - self.alone[s][i]
                    if self.mode == "every_scenario":
                        self._ir(gap, f"{i}.s{s}")
                    else:
                        ir_terms[i] += pi * gap
                self.scen_ir_gap.append(gaps)
            self.lower.append(ll)
            self.meter.append(dict(P_imp=Pi, P_exp=Pe, e=e, dso=dso, local=local, payments=payments))
        if self.require_bb and in_expectation and not self.relax_requirements:
            md.addConstr(exp_surplus == 0 if self.bb_sense == "eq" else exp_surplus >= 0, name="BB")
        self._exp_surplus, self._ir_terms = exp_surplus, ir_terms   # kept for the complete start (phase 1b)
        if self.require_ir and in_expectation and not self.relax_requirements:
            for i, gap in ir_terms.items():
                self._ir(gap, i)
        if not self.relax_requirements:
            if self.mode == "chance":
                self._add_chance_constraints()
            elif self.mode == "cvar_ir":
                self._add_violation_cvar()
        pen_viol = 0.0
        if self.mode == "penalty" and not self.relax_requirements and self.viol_penalty > 0:
            V = self._violation_terms()
            pen_viol = self.viol_penalty * gp.quicksum(float(sc["probability"]) * v for sc, v in zip(self.scenarios, V))
        self.ir_slacks = getattr(self, "ir_slacks", [])
        pen = self.ir_penalty * gp.quicksum(self.ir_slacks) if self.soft_ir else 0.0
        self._exp_obj = exp_obj
        obj = self._risk_objective(exp_obj) + pen_viol
        md.setObjective(obj + pen, GRB.MINIMIZE)
        self._obj_parts = (obj, pen)
        self.build_time = time.time() - t0
        return self

    # ------------------------------------------------------------------------------------------ risk management
    def _risk_objective(self, exp_obj):
        """(1 - w) E[Z] + w CVaR_alpha(Z): CVaR of the community cost Z_s, linearised (Rockafellar and Uryasev, 2000).
        One free variable zeta (the VaR at the optimum) and one u_s >= 0 per scenario; no binary. w = 0: E[Z] only."""
        self.cvar_zeta, self.cvar_u = None, []
        if self.risk_weight <= 0.0:
            return exp_obj
        md, w, a = self.md, self.risk_weight, self.cvar_alpha
        self.cvar_zeta = md.addVar(lb=-GRB.INFINITY, name="cvar.zeta")
        for s, (scen, Z) in enumerate(zip(self.scenarios, self.scen_cost)):
            u = md.addVar(lb=0.0, name=f"cvar.u.s{s}")
            md.addConstr(u >= Z - self.cvar_zeta, name=f"cvar.s{s}")
            self.cvar_u.append(u)
        cvar = self.cvar_zeta + gp.quicksum(float(sc["probability"]) * u for sc, u in zip(self.scenarios, self.cvar_u)) / (1 - a)
        self._cvar_expr = cvar
        return (1 - w) * exp_obj + w * cvar

    def _add_chance_constraints(self):
        """SDP^CC: no deficit and IR in at least a share 1 - epsilon of the scenarios (on top of the expectation).
        Indicator constraints (v = 0 => constraint holds): no big-M to tune on the money quantities."""
        if not (self.require_bb or self.require_ir):
            raise ValueError("mode 'chance' needs require_bb and/or require_ir")
        md, eps = self.md, self.epsilon
        pis = [float(sc["probability"]) for sc in self.scenarios]
        self.cc_binaries = []
        use_bb = self.require_bb and self.cc_targets in ("both", "bb")
        use_ir = self.require_ir and self.cc_targets in ("both", "ir")
        if self.cc_scope == "joint":           # one binary per scenario: the prices are 'good' in scenario s or not
            v = [md.addVar(vtype=GRB.BINARY, name=f"cc.v.s{s}") for s in range(len(self.scenarios))]
            for s, vs in enumerate(v):
                if use_bb:
                    md.addConstr((vs == 0) >> (self.scen_surplus[s] >= 0), name=f"cc.bb.s{s}")
                if use_ir:
                    for i, gap in self.scen_ir_gap[s].items():
                        md.addConstr((vs == 0) >> (gap <= 0), name=f"cc.ir.{i}.s{s}")
            md.addConstr(gp.quicksum(p * vs for p, vs in zip(pis, v)) <= eps, name="cc.budget")
            self.cc_binaries = v
        elif self.cc_scope == "individual":    # one budget epsilon per member for IR, one for BB
            if use_bb:
                vb = [md.addVar(vtype=GRB.BINARY, name=f"cc.vbb.s{s}") for s in range(len(self.scenarios))]
                for s, vs in enumerate(vb):
                    md.addConstr((vs == 0) >> (self.scen_surplus[s] >= 0), name=f"cc.bb.s{s}")
                md.addConstr(gp.quicksum(p * vs for p, vs in zip(pis, vb)) <= eps, name="cc.budget.bb")
                self.cc_binaries += vb
            if use_ir:
                for i in self.scen_ir_gap[0]:
                    vi = [md.addVar(vtype=GRB.BINARY, name=f"cc.vir.{i}.s{s}") for s in range(len(self.scenarios))]
                    for s, vs in enumerate(vi):
                        md.addConstr((vs == 0) >> (self.scen_ir_gap[s][i] <= 0), name=f"cc.ir.{i}.s{s}")
                    md.addConstr(gp.quicksum(p * vs for p, vs in zip(pis, vi)) <= eps, name=f"cc.budget.ir.{i}")
                    self.cc_binaries += vi
        else:
            raise ValueError(f"unknown cc_scope {self.cc_scope!r}")

    def _add_violation_cvar(self):
        """SDP^CVaR-c: CVaR_{1-epsilon} of the money missing in a scenario (IR shortfalls + deficit) <= delta.
        Continuous variables only: bounds the MAGNITUDE of the violations in the worst epsilon share of the scenarios."""
        if not (self.require_bb or self.require_ir):
            raise ValueError("mode 'cvar_ir' needs require_bb and/or require_ir")
        md, eps = self.md, self.epsilon
        zeta = md.addVar(lb=-GRB.INFINITY, name="vcvar.zeta")
        tail = 0.0
        for s, (sc, V) in enumerate(zip(self.scenarios, self._violation_terms())):
            u = md.addVar(lb=0.0, name=f"vcvar.u.s{s}")
            md.addConstr(u >= V - zeta, name=f"vcvar.s{s}")
            tail += float(sc["probability"]) * u
        md.addConstr(zeta + tail / eps <= self.delta, name="vcvar.bound")

    def _violation_terms(self):
        """V_s = sum_i max(D_is - alone_is, 0) + max(-surplus_s, 0): the DKK missing in scenario s (continuous)."""
        if not (self.require_bb or self.require_ir):
            raise ValueError("violation terms need require_bb and/or require_ir")
        md = self.md
        self.viol = []
        for s in range(len(self.scenarios)):
            parts = []
            if self.require_ir:
                for i, gap in self.scen_ir_gap[s].items():
                    sh = md.addVar(lb=0.0, name=f"viol.ir.{i}.s{s}")
                    md.addConstr(sh >= gap, name=f"viol.ir.{i}.s{s}")
                    parts.append(sh)
            if self.require_bb:
                de = md.addVar(lb=0.0, name=f"viol.bb.s{s}")
                md.addConstr(de >= -self.scen_surplus[s], name=f"viol.bb.s{s}")
                parts.append(de)
            self.viol.append(gp.quicksum(parts))
        return self.viol

    def _ir(self, gap, name):
        if not hasattr(self, "ir_slacks"):
            self.ir_slacks = []
        if self.soft_ir:
            sl = self.md.addVar(lb=0.0, name=f"ir_slack.{name}")
            self.ir_slacks.append(sl)
            self.md.addConstr(gap <= sl, name=f"IR.{name}")
        else:
            self.md.addConstr(gap <= 0, name=f"IR.{name}")

    def _complete_start(self):
        """Complete MIP start from the start prices, instead of the prices alone (Gurobi rarely completes 13,000+ binaries).
        Phase 1: fix x to start_x; (a) solve for the members' (optimistic) best responses in every scenario, with their
                 duals and complementarity binaries; (b) from there, with BB and IR as penalised soft constraints, pick
                 among indifferent responses the ones closest to meeting BB and IR.
        Phase 2: fix all binaries (the members' active sets) to their phase-1 values, restore BB and IR, and solve what is
                 left (an LP in the prices, primal and dual variables): the prices may move as long as no member changes
                 its active set. If feasible, this is a feasible incumbent of the full model.
        The phase-2 values (or else the phase-1 values, which Gurobi then tries to repair) are passed as the start."""
        t0, md = time.time(), self.md
        md.update()            # Gurobi's lazy updates: without this, getVars() does not yet list the variables just added
        kw = dict(self._kwargs, relax_requirements=True, soft_ir=False, time_limit=max(60.0, min(300.0, self.time_limit / 6)),
                  mip_gap=1e-4, verbose=False, full_start=False)
        aux = PricingModel(self.com, self.scenarios, **kw)
        aux.members_s, aux.alone = self.members_s, self.alone
        aux.build()
        aux.md.update()
        for v, x0 in zip(aux.x, self.start_x):
            v.LB = v.UB = float(min(max(x0, self.price_lb), self.price_ub))
        print("complete start, phase 1: members' responses at the start prices ...", flush=True)
        a = aux.md
        a.optimize()                                   # 1a: the members' optimistic best responses, requirements ignored
        info = dict(phase1_found=a.SolCount > 0, phase2_feasible=False)
        if a.SolCount and (self.require_bb or self.require_ir) and self.mode != "every_scenario":
            vals_a = {v.VarName: v.X for v in a.getVars()}   # 1b: among them, the ones closest to BB and IR
            sl = []
            if self.require_bb:
                sp, sn = a.addVar(lb=0.0, name="bb_slack_pos"), a.addVar(lb=0.0, name="bb_slack_neg")
                a.addConstr(aux._exp_surplus == sp - sn, name="BB_soft"); sl += [sp, sn]
            if self.require_ir:
                for i, gap in aux._ir_terms.items():
                    v = a.addVar(lb=0.0, name=f"ir_soft.{i}"); a.addConstr(gap <= v, name=f"IR_soft.{i}"); sl.append(v)
            a.setObjective(aux._obj_parts[0] + self.ir_penalty * gp.quicksum(sl), GRB.MINIMIZE)
            a.update()
            for v in a.getVars():
                if v.VarName in vals_a:
                    v.Start = vals_a[v.VarName]
            a.optimize()
            if a.SolCount:
                info["phase1_violation"] = float(sum(v.X for v in sl))
            else:
                a = None
            if a is None:                                # 1b failed: keep the plain best responses of 1a
                vals = vals_a
        if a is not None and a.SolCount:
            vals = {v.VarName: v.X for v in a.getVars()}
        if not info["phase1_found"]:
            self.start_info = dict(info, seconds=time.time() - t0)
            print("complete start: phase 1 found no member responses at the start prices; prices-only start kept")
            return
        aux.md.dispose() if hasattr(aux.md, "dispose") else None
        bins = [v for v in md.getVars() if v.VType == GRB.BINARY and v.VarName in vals]   # not the chance binaries
        if not bins:
            print("complete start: no binary variables found in the model; prices-only start kept")
            return
        print(f"complete start, phase 2: {len(bins)} binaries fixed, prices free, BB and IR imposed ...", flush=True)
        tl = md.Params.TimeLimit
        for v in bins:
            v.LB = v.UB = float(round(vals[v.VarName]))
        md.Params.TimeLimit = max(60.0, min(300.0, self.time_limit / 6))
        md.optimize()
        if md.SolCount > 0:
            vals = {v.VarName: v.X for v in md.getVars()}
            info["phase2_feasible"] = True
            info["phase2_objective"] = float(md.ObjVal)
        for v in bins:
            v.LB, v.UB = 0.0, 1.0
        md.Params.TimeLimit = max(1.0, tl - (time.time() - t0))
        if hasattr(md, "reset"):
            md.reset()
        for v in md.getVars():
            if v.VarName in vals:
                v.Start = vals[v.VarName]
        self.start_info = dict(info, seconds=time.time() - t0)
        print("complete start:", "feasible incumbent, objective %.3f" % info["phase2_objective"] if info["phase2_feasible"]
              else "phase 2 infeasible with the start's active sets; phase-1 values passed for Gurobi to repair",
              f"({self.start_info['seconds']:.0f} s)")

    # ------------------------------------------------------------------------------------------ solve and read
    def solve(self) -> PricingResult:
        if self.md is None:
            self.build()
        md = self.md
        if self.start_x is not None and self.full_start and (self.require_bb or self.require_ir):
            self._complete_start()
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
        runtime = float(md.Runtime) + (self.start_info["seconds"] if self.start_info else 0.0)   # start phases included
        size["chance_binaries"] = len(getattr(self, "cc_binaries", []))
        return PricingResult(status, x, float(md.ObjVal), float(gap), runtime, size, ant, self._risk_stats(ant))

    def _risk_stats(self, ant):
        """In-sample (anticipated) statistics of the solution: what the model TARGETS, to compare with what the
        out-of-sample evaluation ACHIEVES. Z_s = DSO cost + disutility + PV cost; violation = deficit or any IR loss."""
        pi = np.array([a["probability"] for a in ant])
        Z = np.array([a["dso_cost"] + a["local"] for a in ant])
        surplus = np.array([a["payments"] - a["dso_cost"] for a in ant])
        ir_short = np.array([sum(max(0.0, a["member_cost"][i] - a["alone"][i]) for i in a["member_cost"]) if a["alone"]
                             else 0.0 for a in ant])
        viol = (surplus < -1e-4) | (ir_short > 1e-4)
        out = dict(E_cost=float(pi @ Z), CVaR_cost=cvar(Z, pi, self.cvar_alpha), cvar_alpha=self.cvar_alpha,
                   P_violation=float(pi @ viol), E_shortfall=float(pi @ (ir_short + np.maximum(-surplus, 0.0))))
        if getattr(self, "cc_binaries", None):
            out["chance_binaries_at_1"] = int(sum(round(v.X) for v in self.cc_binaries))
        return out


def cvar(values, prob=None, alpha=0.9) -> float:
    """CVaR_alpha of a discrete distribution of COSTS: mean of the worst (1 - alpha) probability mass (upper tail).
    Same definition as the Rockafellar-Uryasev linearisation used in the model (exact for equiprobable scenarios)."""
    z = np.asarray(values, float)
    p = np.full(len(z), 1.0 / len(z)) if prob is None else np.asarray(prob, float) / np.sum(prob)
    order = np.argsort(z)[::-1]                       # worst first
    z, p = z[order], p[order]
    tail, acc, total = 1.0 - alpha, 0.0, 0.0
    for zi, pi in zip(z, p):
        take = min(pi, tail - acc)
        if take <= 0:
            break
        total += take * zi
        acc += take
    return float(total / tail)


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