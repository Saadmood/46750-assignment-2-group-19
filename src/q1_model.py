import gurobipy as gp
from gurobipy import GRB
import numpy as np
from data_loader import load_community

def add_appliances(model, member, T):
    Load = model.addVars(T, lb={t: member.load_lower_kWh[t] for t in T}, ub={t: member.load_upper_kWh[t] for t in T}, 
                        vtype=GRB.CONTINUOUS, name="Load") # created a dictionary for the lower bound and upper bound
    model.addConstr(gp.quicksum(Load[t] for t in T) >= member.min_daily_energy_kWh, name="Daily_minimum") # The constraint for load needing to be above the min
    PV = model.addVars(T, lb=0, ub={t: member.pv_available[t] for t in T}, name='PV')
    # Absolute deviation from the preferred hourly load and used for the disutility
    Deviation = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name="Deviation") 
    
    if member.has_battery: # If statement for people with batteries
        Charge = model.addVars(T, lb=0, ub=member.battery_max_charge_kW, name='charge')
        Discharge = model.addVars(T, lb=0, ub=member.battery_max_discharge_kW, name='discharge')
        SOC = model.addVars(T, lb=0, ub=member.battery_capacity_kWh, name='SOC')
        # The battery must finish the day with the same amount as it started with at the first hour
        model.addConstr(SOC[23] == member.battery_initial_soc_kWh, name='Terminal_SOC')
        for t in T: # Making sure that 0-1 doesnt result in an error and adjusting the incrementing SOC
            previous_SOC = member.battery_initial_soc_kWh if t == 0 else SOC[t-1]
            model.addConstr(SOC[t] == previous_SOC + member.battery_charging_efficiency * Charge[t]
                            - (Discharge[t] / member.battery_discharging_efficiency))
    else: # Setting all values to 0 if battery doesnt exist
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
    model.Params.OutputFlag = 0 # turns solver messages off
    Load, PV, Deviation, Charge, Discharge, SOC = (add_appliances(model, member, T))
    # Import and exports
    Import = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name='imports')
    Export = model.addVars(T, lb=0, vtype=GRB.CONTINUOUS, name="export")
    # constraints for the import and export
    for t in T:
        model.addConstr(Import[t] - Export[t] == Load[t] - PV[t] + Charge[t] - Discharge[t])
    if contract is None: # if there is no contract attatched, then we have the default tariffs
        a = member.import_tariff
        b = member.export_tariff
        alpha = 0
        Exceedance = model.addVars(T, lb=0, ub=0, name="Exceedance") # Exceedence is also just 0
    else: # Otherwise, each value is given its respective value based the data given
        beta = contract.tariff_discount_ratio
        alpha = contract.penalty_DKK_per_kWh
        a = (1 - beta) * member.import_tariff
        b = (1 - beta) * member.export_tariff
        cap = contract.individual_capacity_limit_kW[member.consumer_id]
        Exceedance = model.addVars(T, lb=0, name='Exceedence')
        for t in T: # Measures imports exceeding the individual capacity limit. Exceeding the cap will be penalized
            model.addConstr(Exceedance[t] >= Import[t] - cap[t])
# Combining it
    model.setObjective(gp.quicksum((member.energy_price[t] + a) * Import[t]
                                -(member.energy_price[t] - b) * Export[t] +
                                member.linear_disutility * Deviation[t] +
                                PV[t] * member.pv_marginal_cost +
                                (alpha - a) * Exceedance[t] for t in T), GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError("Optimization failed")
    # creating a dictionary that stores all the data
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
    # Create one shared model for all community members.
    model = gp.Model("Community")
    model.Params.OutputFlag = 0

    contract = com.contract
    beta = contract.tariff_discount_ratio
    alpha = contract.penalty_DKK_per_kWh

    a = (1 - beta) * com.import_tariff
    b = (1 - beta) * com.export_tariff
    cap = contract.capacity_limit_kW
    Net = {} # A dictionary to store the member id, hour and the net consumption by that member in that hour
    Local_cost = {} # The individual cost the member has like the cost of producing PV and the disutility

    for member in com.members: # member is iterated through each members available
        i = member.consumer_id
        Load, PV, Deviation, Charge, Discharge, SOC = (add_appliances(model, member, T))
        # Each id has the position of hour, with each out having the value of the net consumption
        Net[i] = {t: Load[t] - PV[t] + Charge[t] - Discharge[t] for t in T}
        Local_cost[i] = gp.quicksum(
            member.linear_disutility * Deviation[t]
            + member.pv_marginal_cost * PV[t]
            for t in T) # The disutility is added with the price of PV
    Import = model.addVars(T, lb=0, name="Community_import")
    Export = model.addVars(T, lb=0, name="Community_export")
    Exceedance = model.addVars(T, lb=0, name="Exceedance")
    Balance = {} # The balance constraint where import - export has to be equal to the net consumption 
    for t in T:
        Balance[t] = model.addConstr(
            Import[t] - Export[t]
            == gp.quicksum(Net[i][t] for i in Net),
            name=f"Balance_{t}") # Stores the balance constraint so its dual value can be obtained after optimization
        model.addConstr(
            Exceedance[t] >= Import[t] - cap[t])
    # Total external electricity cost at the shared meter, including tariffs, export and penalties
    Meter_cost = gp.quicksum(
    (com.energy_price[t] + a) * Import[t]
    - (com.energy_price[t] - b) * Export[t]
    + (alpha - a) * Exceedance[t]
    for t in T)

    model.setObjective(gp.quicksum(Local_cost.values()) + Meter_cost, GRB.MINIMIZE)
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
        results_I[member.consumer_id] = solve_individual(member, com.contract)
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

        print(f"{i:<12} "
            f"{results_R[i]['cost']:>12.6f} "
            f"{results_I[i]['cost']:>12.6f}")