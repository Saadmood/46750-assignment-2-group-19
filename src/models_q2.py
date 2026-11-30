"""
Question 2 Dynamic pricing (optimistic KKT / MILP)
Consistent with Q1 models (includes PV marginal cost).
 
FIXES vs the previous version (checked: DP^cap now reproduces the welfare of model C exactly on single members
C1, C4, C1_PV, C1_B, C4_PVB and on C1+C4; the previous version was off by +23 DKK on C1 alone):
  1. Load stationarity: +lam_bal (the load enters the member balance with coefficient -1), was -lam_bal.
  2. PV stationarity: c_pv - lam_bal - pi_pv_lo + pi_pv = 0, with a new dual pi_pv_lo for pv >= 0 and its complementarity
     (was lam_bal - pi_pv + c_pv = 0, which forced PV to its maximum whatever its cost).
  3. Battery: signs of lam_bal in the charge / discharge stationarity; NEW stationarity w.r.t. the SoC
     (-lam_soc_t + lam_soc_{t+1} - pi_soc_lo + pi_soc_up - nu_eod[t=23] = 0), new duals pi_soc_lo (soc >= 0, with
     complementarity) and nu_eod (end-of-day SoC, free). Without them the manager could dispatch the batteries freely.
  4. Meter: Gimp - Gexp == G (was two inequalities), export earns the day-ahead price and PAYS its discounted tariff
     (was a revenue -> Gexp pushed to its bound of 100), penalty (alpha - a) on the exceedance as in model C of Q1.
Budget balance and IR are unchanged (still bilinear x * q: not tested here, licence too small).
"""
 
from __future__ import annotations
 
import gurobipy as gp
from gurobipy import GRB
import numpy as np
from typing import Dict, Optional
from dataclasses import dataclass
 
from src.data_loader import load_community, CommunityData, InputData
 
 
@dataclass
class MemberResults:
    consumer_id: str
    load: np.ndarray
    imp: np.ndarray
    exp: np.ndarray
    pv: np.ndarray
    ch: np.ndarray
    dis: np.ndarray
    soc: np.ndarray
    dev_pos: np.ndarray
    dev_neg: np.ndarray
    payment: float
    disutility: float
    total_cost: float
 
 
@dataclass
class CommunityResults:
    status: str
    objective: float
    prices: np.ndarray
    gimp: np.ndarray
    gexp: np.ndarray
    exceed: np.ndarray
    external_cost: float
    total_disutility: float
    members: Dict[str, MemberResults]
    bb_residual: float = 0.0
 
 
class DynamicPricingModel:
    def __init__(
        self,
        community: CommunityData,
        alone_costs: Optional[Dict[str, float]] = None,
        require_bb: bool = False,
        require_ir: bool = False,
        soft_ir: bool = False,
        differentiated_prices: bool = False,
        price_lb: float = 0.0,
        price_ub: float = 15.0,
        big_m: float = 500.0,
        battery_eod: bool = True,
        time_limit: float = 300.0,
    ):
        self.com = community
        self.members = community.members
        self.T = list(range(24))
        self.alone_costs = alone_costs or {}
        self.require_bb = require_bb
        self.require_ir = require_ir
        self.soft_ir = soft_ir
        self.diff_prices = differentiated_prices
        self.price_lb = price_lb
        self.price_ub = price_ub
        self.M = big_m
        self.battery_eod = battery_eod
        self.time_limit = time_limit
 
        self.lambda_da = np.asarray(community.energy_price)
        self.tau_imp = community.import_tariff
        self.tau_exp = community.export_tariff
        self.beta = community.contract.tariff_discount_ratio
        self.alpha_dso = community.contract.penalty_DKK_per_kWh
        self.cap = np.asarray(community.contract.capacity_limit_kW)
 
        self.model = gp.Model("DP")
        self.model.Params.TimeLimit = time_limit
        self.model.Params.OutputFlag = 1
        self.model.Params.MIPGap = 0.005
        self.model.Params.DualReductions = 0
        self.model.Params.FeasibilityTol = 1e-6
        self.model.Params.InfUnbdInfo = 1
        self.model.Params.Presolve = 0
 
        self.vars: Dict = {}
 
    def print_unbounded_ray(self):
        if self.model.Status != GRB.UNBOUNDED:
            return
        print("\n=== Unbounded ray (non-zero components) ===")
        for v in self.model.getVars():
            ray = v.getAttr("UnbdRay")
            if abs(ray) > 1e-5:
                print(f"{v.VarName}: {ray:.4f}")
 
    def _add_member_variables(self, m: InputData):
        i = m.consumer_id
        T = self.T
        v = self.vars[i] = {}
 
        v["imp"] = self.model.addVars(T, lb=0, ub=20, name=f"imp_{i}")
        v["exp"] = self.model.addVars(T, lb=0, ub=20, name=f"exp_{i}")
        v["load"] = self.model.addVars(T, lb=0, name=f"load_{i}")
        v["dpos"] = self.model.addVars(T, lb=0, name=f"dpos_{i}")
        v["dneg"] = self.model.addVars(T, lb=0, name=f"dneg_{i}")
        v["pv"] = self.model.addVars(T, lb=0, name=f"pv_{i}")
 
        if m.has_battery:
            v["ch"] = self.model.addVars(T, lb=0, name=f"ch_{i}")
            v["dis"] = self.model.addVars(T, lb=0, name=f"dis_{i}")
            v["soc"] = self.model.addVars(T, lb=0, name=f"soc_{i}")
        else:
            v["ch"] = {t: 0.0 for t in T}
            v["dis"] = {t: 0.0 for t in T}
            v["soc"] = {t: 0.0 for t in T}
 
        v["lam_bal"] = self.model.addVars(T, lb=-self.M, ub=self.M, name=f"lam_bal_{i}")
        v["mu_dev"] = self.model.addVars(T, lb=-self.M, ub=self.M, name=f"mu_dev_{i}")
        v["nu_daily"] = self.model.addVar(lb=0, ub=self.M, name=f"nu_daily_{i}")
        v["pi_load_lo"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_llo_{i}")
        v["pi_load_up"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_lup_{i}")
        v["pi_pv"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_pv_{i}")          # PV upper bound
        v["pi_pv_lo"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_pvlo_{i}")    # PV lower bound (pv >= 0)
        v["pi_imp"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_imp_{i}")
        v["pi_exp"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_exp_{i}")
        v["pi_dpos"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_dpos_{i}")
        v["pi_dneg"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_dneg_{i}")
 
        if m.has_battery:
            v["pi_ch_lo"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_chlo_{i}")
            v["pi_ch_up"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_chup_{i}")
            v["pi_dis_lo"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_dislo_{i}")
            v["pi_dis_up"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_disup_{i}")
            v["pi_soc"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_soc_{i}")
            v["lam_soc"] = self.model.addVars(T, lb=-self.M, ub=self.M, name=f"lam_soc_{i}")
            v["pi_soc_lo"] = self.model.addVars(T, lb=0, ub=self.M, name=f"pi_soclo_{i}")  # soc >= 0
            v["nu_eod"] = self.model.addVar(lb=-self.M, ub=self.M, name=f"nu_eod_{i}")     # soc_23 == soc0 (free)
 
    def _add_community_variables(self):
        T = self.T
        if self.diff_prices:
            self.vars["price"] = {
                m.consumer_id: self.model.addVars(T, lb=self.price_lb, ub=self.price_ub, name=f"x_{m.consumer_id}")
                for m in self.members
            }
        else:
            self.vars["price"] = self.model.addVars(T, lb=self.price_lb, ub=self.price_ub, name="x")
 
        self.vars["G"] = self.model.addVars(T, lb=-100, ub=100, name="G")
        self.vars["Gimp"] = self.model.addVars(T, lb=0, ub=100, name="Gimp")
        self.vars["Gexp"] = self.model.addVars(T, lb=0, ub=100, name="Gexp")
        self.vars["exceed"] = self.model.addVars(T, lb=0, ub=100, name="exceed")
 
        if self.soft_ir:
            self.vars["ir_slack"] = {
                m.consumer_id: self.model.addVar(lb=0, name=f"ir_slack_{m.consumer_id}")
                for m in self.members
            }
 
    def _add_member_primal(self, m: InputData):
        i = m.consumer_id
        T = self.T
        v = self.vars[i]
 
        self.model.addConstrs(
            (v["imp"][t] - v["exp"][t] + v["pv"][t] - v["load"][t]
             - v["ch"][t] + v["dis"][t] == 0 for t in T),
            name=f"bal_{i}"
        )
        self.model.addConstrs(
            (v["load"][t] - m.reference_load[t] == v["dpos"][t] - v["dneg"][t] for t in T),
            name=f"dev_{i}"
        )
        self.model.addConstrs((v["load"][t] >= m.load_lower_kWh[t] for t in T), name=f"llo_{i}")
        self.model.addConstrs((v["load"][t] <= m.load_upper_kWh[t] for t in T), name=f"lup_{i}")
        self.model.addConstr(
            gp.quicksum(v["load"][t] for t in T) >= m.min_daily_energy_kWh,
            name=f"daily_{i}"
        )
 
        if m.has_pv:
            self.model.addConstrs((v["pv"][t] <= m.pv_available[t] for t in T), name=f"pv_{i}")
        else:
            self.model.addConstrs((v["pv"][t] == 0 for t in T), name=f"pv0_{i}")
 
        if m.has_battery:
            eta_ch = m.battery_charging_efficiency or 0.95
            eta_dis = m.battery_discharging_efficiency or 0.95
            cap = m.battery_capacity_kWh
            pmax_ch = m.battery_max_charge_kW or 0.75
            pmax_dis = m.battery_max_discharge_kW or 0.75
            soc0 = m.battery_initial_soc_kWh or (0.5 * cap)
 
            for t in T:
                prev = soc0 if t == 0 else v["soc"][t - 1]
                self.model.addConstr(
                    v["soc"][t] == prev + eta_ch * v["ch"][t] - (1.0 / eta_dis) * v["dis"][t],
                    name=f"socdyn_{i}_{t}"
                )
            self.model.addConstrs((v["soc"][t] <= cap for t in T), name=f"socup_{i}")
            self.model.addConstrs((v["ch"][t] <= pmax_ch for t in T), name=f"chup_{i}")
            self.model.addConstrs((v["dis"][t] <= pmax_dis for t in T), name=f"disup_{i}")
            if self.battery_eod:
                self.model.addConstr(v["soc"][23] == soc0, name=f"eod_{i}")
 
    def _add_stationarity(self, m: InputData):
        i = m.consumer_id
        T = self.T
        v = self.vars[i]
        cL = m.linear_disutility or 0.0
        pv_cost = m.pv_marginal_cost or 0.0
        x = self.vars["price"][i] if self.diff_prices else self.vars["price"]
 
        self.model.addConstrs((x[t] - v["lam_bal"][t] - v["pi_imp"][t] == 0 for t in T), name=f"stat_imp_{i}")
        self.model.addConstrs((-x[t] + v["lam_bal"][t] - v["pi_exp"][t] == 0 for t in T), name=f"stat_exp_{i}")
        self.model.addConstrs(
            (v["lam_bal"][t] + v["mu_dev"][t] - v["pi_load_lo"][t]
             + v["pi_load_up"][t] - v["nu_daily"] == 0 for t in T),
            name=f"stat_load_{i}"
        )
        self.model.addConstrs((cL - v["mu_dev"][t] - v["pi_dpos"][t] == 0 for t in T), name=f"stat_dpos_{i}")
        self.model.addConstrs((cL + v["mu_dev"][t] - v["pi_dneg"][t] == 0 for t in T), name=f"stat_dneg_{i}")
        # PV stationarity now includes marginal cost
        self.model.addConstrs(
            (pv_cost - v["lam_bal"][t] - v["pi_pv_lo"][t] + v["pi_pv"][t] == 0 for t in T),
            name=f"stat_pv_{i}"
        )
 
        if m.has_battery:
            eta_ch = m.battery_charging_efficiency or 0.95
            eta_dis = m.battery_discharging_efficiency or 0.95
            self.model.addConstrs(
                (v["lam_bal"][t] + eta_ch * v["lam_soc"][t]
                 - v["pi_ch_lo"][t] + v["pi_ch_up"][t] == 0 for t in T),
                name=f"stat_ch_{i}"
            )
            self.model.addConstrs(
                (-v["lam_bal"][t] - (1.0 / eta_dis) * v["lam_soc"][t]
                 - v["pi_dis_lo"][t] + v["pi_dis_up"][t] == 0 for t in T),
                name=f"stat_dis_{i}"
            )
            # SoC: dynamics soc_t - soc_{t-1} - eta ch_t + dis_t/eta = 0 with multiplier lam_soc_t
            for t in T:
                nxt = v["lam_soc"][t + 1] if t < 23 else 0.0
                eod = v["nu_eod"] if (t == 23 and self.battery_eod) else 0.0
                self.model.addConstr(-v["lam_soc"][t] + nxt - v["pi_soc_lo"][t] + v["pi_soc"][t] - eod == 0,
                                     name=f"stat_soc_{i}_{t}")
 
    def _add_complementarities(self, m: InputData):
        i = m.consumer_id
        T = self.T
        v = self.vars[i]
        M = self.M
 
        def add_comp(slack, dual, name):
            b = self.model.addVar(vtype=GRB.BINARY, name=f"bin_{name}")
            self.model.addConstr(slack <= M * (1 - b), name=f"cp_{name}")
            self.model.addConstr(dual <= M * b, name=f"cd_{name}")
 
        for t in T:
            add_comp(v["load"][t] - m.load_lower_kWh[t], v["pi_load_lo"][t], f"llo_{i}_{t}")
            add_comp(m.load_upper_kWh[t] - v["load"][t], v["pi_load_up"][t], f"lup_{i}_{t}")
            add_comp(v["imp"][t], v["pi_imp"][t], f"imp_{i}_{t}")
            add_comp(v["exp"][t], v["pi_exp"][t], f"exp_{i}_{t}")
            add_comp(v["dpos"][t], v["pi_dpos"][t], f"dpos_{i}_{t}")
            add_comp(v["dneg"][t], v["pi_dneg"][t], f"dneg_{i}_{t}")
            if m.has_pv:
                add_comp(m.pv_available[t] - v["pv"][t], v["pi_pv"][t], f"pv_{i}_{t}")
                add_comp(v["pv"][t], v["pi_pv_lo"][t], f"pvlo_{i}_{t}")
 
        daily_slack = gp.quicksum(v["load"][t] for t in T) - m.min_daily_energy_kWh
        add_comp(daily_slack, v["nu_daily"], f"daily_{i}")
 
        if m.has_battery:
            pmax_ch = m.battery_max_charge_kW or 0.75
            pmax_dis = m.battery_max_discharge_kW or 0.75
            cap = m.battery_capacity_kWh
            for t in T:
                add_comp(v["ch"][t], v["pi_ch_lo"][t], f"chlo_{i}_{t}")
                add_comp(pmax_ch - v["ch"][t], v["pi_ch_up"][t], f"chup_{i}_{t}")
                add_comp(v["dis"][t], v["pi_dis_lo"][t], f"dislo_{i}_{t}")
                add_comp(pmax_dis - v["dis"][t], v["pi_dis_up"][t], f"disup_{i}_{t}")
                add_comp(cap - v["soc"][t], v["pi_soc"][t], f"soc_{i}_{t}")
                add_comp(v["soc"][t], v["pi_soc_lo"][t], f"soclo_{i}_{t}")
 
    def build(self):
        self._add_community_variables()
 
        for m in self.members:
            self._add_member_variables(m)
            self._add_member_primal(m)
            self._add_stationarity(m)
            self._add_complementarities(m)
 
        T = self.T
        for t in T:
            self.model.addConstr(
                self.vars["G"][t] == gp.quicksum(
                    self.vars[m.consumer_id]["imp"][t] - self.vars[m.consumer_id]["exp"][t]
                    for m in self.members
                ),
                name=f"Gdef_{t}"
            )
            self.model.addConstr(self.vars["Gimp"][t] - self.vars["Gexp"][t] == self.vars["G"][t])
            self.model.addConstr(self.vars["exceed"][t] >= self.vars["Gimp"][t] - self.cap[t])
 
        external = gp.quicksum(
            self.lambda_da[t] * self.vars["Gimp"][t]
            + (1 - self.beta) * self.tau_imp * self.vars["Gimp"][t]
            - self.lambda_da[t] * self.vars["Gexp"][t]
            + (1 - self.beta) * self.tau_exp * self.vars["Gexp"][t]
            + (self.alpha_dso - (1 - self.beta) * self.tau_imp) * self.vars["exceed"][t]
            for t in T
        )
        disutility = gp.quicksum(
            (m.linear_disutility or 0.0) * gp.quicksum(
                self.vars[m.consumer_id]["dpos"][t] + self.vars[m.consumer_id]["dneg"][t]
                for t in T
            )
            for m in self.members
        )
        # PV costs added for consistency with Q1
        pv_cost_total = gp.quicksum(
            (m.pv_marginal_cost or 0.0) * gp.quicksum(self.vars[m.consumer_id]["pv"][t] for t in T)
            for m in self.members
        )
        obj = external + disutility + pv_cost_total
 
        if self.soft_ir:
            obj += 1000.0 * gp.quicksum(self.vars["ir_slack"][m.consumer_id] for m in self.members)
 
        self.model.setObjective(obj, GRB.MINIMIZE)
 
        if self.require_bb:
            payments = gp.quicksum(
                (self.vars["price"][t] if not self.diff_prices else self.vars["price"][m.consumer_id][t])
                * (self.vars[m.consumer_id]["imp"][t] - self.vars[m.consumer_id]["exp"][t])
                for m in self.members for t in T
            )
            self.model.addConstr(payments == external, name="budget_balance")
 
        if self.require_ir and self.alone_costs:
            for m in self.members:
                i = m.consumer_id
                if i not in self.alone_costs:
                    continue
                pay_i = gp.quicksum(
                    (self.vars["price"][t] if not self.diff_prices else self.vars["price"][i][t])
                    * (self.vars[i]["imp"][t] - self.vars[i]["exp"][t])
                    for t in T
                )
                dis_i = (m.linear_disutility or 0.0) * gp.quicksum(
                    self.vars[i]["dpos"][t] + self.vars[i]["dneg"][t] for t in T
                )
                pv_i = (m.pv_marginal_cost or 0.0) * gp.quicksum(self.vars[i]["pv"][t] for t in T)
                member_cost_i = pay_i + dis_i + pv_i
                rhs = self.alone_costs[i]
                if self.soft_ir:
                    self.model.addConstr(member_cost_i <= rhs + self.vars["ir_slack"][i], name=f"IR_{i}")
                else:
                    self.model.addConstr(member_cost_i <= rhs, name=f"IR_{i}")
 
        self.model.update()
 
    def solve(self) -> CommunityResults:
        self.model.optimize()
 
        if self.model.Status == GRB.UNBOUNDED:
            print("Model is unbounded")
            self.print_unbounded_ray()
            return CommunityResults("unbounded", float("nan"), np.zeros(24), np.zeros(24),
                            np.zeros(24), np.zeros(24), 0.0, 0.0, {})
 
        if self.model.Status == GRB.INFEASIBLE:
            print("Model is infeasible – computing IIS...")
            self.model.computeIIS()
            self.model.write("iis.ilp")
            print("IIS written to iis.ilp")
            return CommunityResults("infeasible", float("nan"), np.zeros(24), np.zeros(24),
                                    np.zeros(24), np.zeros(24), 0.0, 0.0, {})
 
        if self.model.SolCount == 0:
            print(f"No solution. Status = {self.model.Status}")
            return CommunityResults("other", float("nan"), np.zeros(24), np.zeros(24),
                                    np.zeros(24), np.zeros(24), 0.0, 0.0, {})
 
        prices = np.array([self.vars["price"][t].X for t in self.T]) if not self.diff_prices else np.zeros(24)
        gimp = np.array([self.vars["Gimp"][t].X for t in self.T])
        gexp = np.array([self.vars["Gexp"][t].X for t in self.T])
        exceed = np.array([self.vars["exceed"][t].X for t in self.T])
 
        members = {}
        total_dis = 0.0
        for m in self.members:
            i = m.consumer_id
            v = self.vars[i]
            dpos = np.array([v["dpos"][t].X for t in self.T])
            dneg = np.array([v["dneg"][t].X for t in self.T])
            disutil = (m.linear_disutility or 0.0) * np.sum(dpos + dneg)
            total_dis += disutil
            members[i] = MemberResults(
                consumer_id=i,
                load=np.array([v["load"][t].X for t in self.T]),
                imp=np.array([v["imp"][t].X for t in self.T]),
                exp=np.array([v["exp"][t].X for t in self.T]),
                pv=np.array([v["pv"][t].X for t in self.T]),
                ch=np.array([v["ch"][t].X for t in self.T]) if m.has_battery else np.zeros(24),
                dis=np.array([v["dis"][t].X for t in self.T]) if m.has_battery else np.zeros(24),
                soc=np.array([v["soc"][t].X for t in self.T]) if m.has_battery else np.zeros(24),
                dev_pos=dpos,
                dev_neg=dneg,
                payment=0.0,
                disutility=disutil,
                total_cost=0.0,
            )
 
        return CommunityResults(
            status="optimal",
            objective=self.model.ObjVal,
            prices=prices,
            gimp=gimp,
            gexp=gexp,
            exceed=exceed,
            external_cost=self.model.ObjVal - total_dis,
            total_disutility=total_dis,
            members=members,
        )
 
 
def compute_alone_costs(community: CommunityData, model_type: str = "I") -> Dict[str, float]:
    """
    Real individual costs from Q1 solvers.
    model_type = "I" or "R"
    """
    from q1_model import solve_individual
 
    costs = {}
    for member in community.members:
        i = member.consumer_id
        if model_type == "I":
            res = solve_individual(member, community.contract)
        elif model_type == "R":
            res = solve_individual(member)
        else:
            raise ValueError("model_type must be 'I' or 'R'")
        costs[i] = res["cost"]
    return costs
 
 
if __name__ == "__main__":
    com = load_community("base", day="d1")
    print(com.summary())
 
    alone = compute_alone_costs(com, "I")
 
    print("\n=== DP (cap only) ===")
    dp = DynamicPricingModel(com)
    dp.build()
    res = dp.solve()
    print("Status:", res.status, "Obj:", res.objective)
    if res.status == "optimal":
        print("Prices:", np.round(res.prices, 3))