import gurobipy as gp
from gurobipy import GRB
import numpy as np
from data_loader import load_community

def add_appliances(model, member, T):
    Load = model.addVars(T, lb={t: member.load_lower_kWh[t] for t in T}, ub={t: member.load_upper_kWh[t] for t in T}, 
                        vtype=GRB.CONTINUOUS, name="Load") # created a dictionary for the lower bound and upper bound
    model.addConstr(gp.quicksum(Load[t] for t in T) >= member.min_daily_energy_kWh, name="Daily_minimum") # The constraint for load needing to be above the min
    PV = model.addVars(T, lb=0, ub={t: member.pv_available[t] for t in T}, name='PV')
    Deviation = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name="Deviation") # The disutility
    
    if member.has_battery:
        Charge = model.addVars(T, lb=0, ub=member.battery_max_charge_kW, name='charge')
        Discharge = model.addVars(T, lb=0, ub=member.battery_max_discharge_kW, name='discharge')
        SOC = model.addVars(T, lb=0, ub=member.battery_capacity_kWh, name='SOC')
        model.addConstr(SOC[23] == member.battery_initial_soc_kWh, name='Terminal_SOC')
        for t in T:
            previous_SOC = member.battery_initial_soc_kWh if t == 0 else SOC[t-1]
            model.addConstr(SOC[t] == previous_SOC + member.battery_charging_efficiency * Charge[t]
                            - (Discharge[t] / member.battery_discharging_efficiency))
    else:
        Charge = model.addVars(T, lb=0, ub=0, name='charge')
        Discharge = model.addVars(T, lb=0, ub=0, name='discharge')
        SOC = model.addVars(T, lb=0, ub=0, name='SOC')
    
    for t in T: # The disutilities constraints
        model.addConstr(Deviation[t] >= Load[t] - member.reference_load[t])
        model.addConstr(Deviation[t] >= member.reference_load[t] - Load[t])
    return Load, PV, Deviation, Charge, Discharge, SOC

def solve_individual(member, contract=None): 
    T = range(24) # Range for the 24 hours
    model = gp.Model("Reference")
    model.Params.OutputFlag = 0

    Load, PV, Deviation, Charge, Discharge, SOC = (
        add_appliances(model, member, T)
    )
    # Import and exports and its constraints
    Import = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name='imports')
    Export = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name="export")

    for t in T:
        model.addConstr(Import[t] - Export[t] == Load[t] - PV[t] + Charge[t] - Discharge[t])
    if contract is None:
        a = member.import_tariff
        b = member.export_tariff
        alpha = 0
        Exceedance = model.addVars(T, lb=0, ub=0, name="Exceedance")
    else:
        beta = contract.tariff_discount_ratio
        alpha = contract.penalty_DKK_per_kWh
        a = (1 - beta) * member.import_tariff
        b = (1 - beta) * member.export_tariff
        cap = contract.individual_capacity_limit_kW[member.consumer_id]
        Exceedance = model.addVars(T, lb=0, name='Exceedence')
        for t in T:
            model.addConstr(Exceedance[t] >= Import[t] - cap[t])

    model.setObjective(gp.quicksum((member.energy_price[t] + a) * Import[t]
                                -(member.energy_price[t] - b) * Export[t] +
                                member.linear_disutility * Deviation[t] +
                                PV[t] * member.pv_marginal_cost +
                                (alpha - a) * Exceedance[t] for t in T), GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError("Optimization failed")
    return {
        "cost": model.ObjVal,
        "load": np.array([Load[t].X for t in T]),
        "import": np.array([Import[t].X for t in T]),
        "export": np.array([Export[t].X for t in T]),
        "pv": np.array([PV[t].X for t in T]),
        "charge": np.array([Charge[t].X for t in T]),
        "discharge": np.array([Discharge[t].X for t in T]),
        "soc": np.array([SOC[t].X for t in T]),
        "deviation": np.array([Deviation[t].X for t in T]),
        "exceedance": np.array([Exceedance[t].X for t in T])}

def solve_community(com):
    T = range(24)
    model = gp.Model("Community")
    model.Params.OutputFlag = 0

    contract = com.contract
    beta = contract.tariff_discount_ratio
    alpha = contract.penalty_DKK_per_kWh

    a = (1 - beta) * com.import_tariff
    b = (1 - beta) * com.export_tariff
    cap = contract.capacity_limit_kW
    Net = {}
    Local_cost = {}

    for member in com.members:
        i = member.consumer_id
        Load, PV, Deviation, Charge, Discharge, SOC = (
            add_appliances(model, member, T))

        Net[i] = {
            t: Load[t] - PV[t] + Charge[t] - Discharge[t]
            for t in T}
        Local_cost[i] = gp.quicksum(
            member.linear_disutility * Deviation[t]
            + member.pv_marginal_cost * PV[t]
            for t in T)
    Import = model.addVars(T, lb=0, name="Community_import")
    Export = model.addVars(T, lb=0, name="Community_export")
    Exceedance = model.addVars(T, lb=0, name="Exceedance")
    Balance = {}
    for t in T:
        Balance[t] = model.addConstr(
            Import[t] - Export[t]
            == gp.quicksum(Net[i][t] for i in Net),
            name=f"Balance_{t}")
        model.addConstr(
            Exceedance[t] >= Import[t] - cap[t])
    Meter_cost = gp.quicksum(
    (com.energy_price[t] + a) * Import[t]
    - (com.energy_price[t] - b) * Export[t]
    + (alpha - a) * Exceedance[t]
    for t in T)

    model.setObjective(
        gp.quicksum(Local_cost.values()) + Meter_cost, GRB.MINIMIZE)

    model.optimize()

    if model.Status != GRB.OPTIMAL:
        raise RuntimeError("Community optimization failed")
    return {
    "cost": model.ObjVal,
    "import": np.array([Import[t].X for t in T]),
    "export": np.array([Export[t].X for t in T]),
    "exceedance": np.array([Exceedance[t].X for t in T]),
    "dual_price": np.array([Balance[t].Pi for t in T]),
    "meter_cost": Meter_cost.getValue(),
    "local_cost": {i: Local_cost[i].getValue() for i in Local_cost},
    "net": {i: np.array([Net[i][t].getValue() for t in T]) for i in Net}}




if __name__ == "__main__":
    com = load_community("base", day="d1")
    results_R = {}
    results_I = {}
    for member in com.members:
        results_R[member.consumer_id] = solve_individual(member)

        results_I[member.consumer_id] = solve_individual(
            member, com.contract)
    results_C = solve_community(com)

    total_R = sum(r["cost"] for r in results_R.values())
    total_I = sum(r["cost"] for r in results_I.values())
    total_C = results_C["cost"]

    print("Total R:", total_R)
    print("Total I:", total_I)
    print("Total C:", total_C)
    print("\nIndividual consumer costs:")
    print(f"{'Consumer':<12} {'R':>12} {'I':>12}")

    for member in com.members:
        i = member.consumer_id

        print(
            f"{i:<12} "
            f"{results_R[i]['cost']:>12.6f} "
            f"{results_I[i]['cost']:>12.6f}"
        )
