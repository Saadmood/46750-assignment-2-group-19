import numpy as np
from data_loader import load_community
from q1_model import solve_community, solve_individual, add_appliances
import gurobipy as gp
from gurobipy import GRB
from copy import deepcopy


com = load_community('base', day="d1")
result_C = solve_community(com)

result_R = {}
result_I = {}
settlement_results = {}
for member in com.members:
    i = member.consumer_id
    result_R[i] = solve_individual(member)
    result_I[i] = solve_individual(member, com.contract)
    internal_prices = result_C["dual_price"]
    net_consumption = result_C['net'][i]
    electricity_payment = np.sum(internal_prices * net_consumption)
    local_cost = result_C["local_cost"][i]
    settlement_cost = electricity_payment + local_cost

    settlement_results[i] = {"electricity_payment": electricity_payment,
                            "local_cost": local_cost,
                            "settlement_cost": settlement_cost,
                            "cost_R": result_R[i]["cost"],
                            "cost_I": result_I[i]["cost"]}

# print("Internal energy price", np.round(internal_prices, 3))
# print(f"{'Consumer':<10} {'R':>10} {'I':>10} {'C settlement':>15}")

# for i, result in settlement_results.items():

#     print(f"{i:<10}"
#         f"{result['cost_R']:>10.2f}"
#         f"{result['cost_I']:>10.2f}"
#         f"{result['settlement_cost']:>15.2f}")


# i = "C1_PVB"
# print("Electricity payment:",settlement_results[i]["electricity_payment"])
# print("Local cost:", settlement_results[i]["local_cost"])
# print("Total settlement cost:", settlement_results[i]["settlement_cost"])

total_payments = sum(result["electricity_payment"]for result in settlement_results.values())
meter_cost = result_C["meter_cost"]
manager_surplus = total_payments - meter_cost

print(f"Total payments collected: {total_payments:.2f} DKK")
print(f"External meter cost: {meter_cost:.2f} DKK")
print(f"Manager surplus: {manager_surplus:.2f} DKK")

# =======================================================
# CHECKING TO SEE IF ITS WORTH CHOOSING C OVER R AND I 
# =======================================================
for result in settlement_results.values():
    result["benefit_R"] = result["cost_R"] - result["settlement_cost"]
    result["benefit_I"] = result["cost_I"] - result["settlement_cost"]
    result["IR_R"] = result["benefit_R"] >= -1e-6
    result["IR_I"] = result["benefit_I"] >= -1e-6

count_IR_R = sum(result["IR_R"]for result in settlement_results.values())
count_IR_I = sum(result["IR_I"]for result in settlement_results.values())
count_IR_both = sum(result["IR_R"] and result["IR_I"]for result in settlement_results.values())

print("IR against R:", count_IR_R)
print("IR against I:", count_IR_I)
print("IR against both:", count_IR_both)

# ====================================================================
# PHYSICAL BALANCE VALIDATION
# ====================================================================
for model_name, results in [("R", result_R), ("I", result_I)]:

    max_error = 0

    for result in results.values():
        LHS = result["import"] - result["export"]
        RHS = (result["load"] - result["pv"] + result["charge"] - result["discharge"])
        error = np.max(np.abs(LHS - RHS))
        max_error = max(max_error, error)
    print(f"Model {model_name} balance error: {max_error:.10f}")


# COMMUNITY BALANCE

LHS = result_C["import"] - result_C["export"]
RHS = sum(result_C["net"].values())
error_C = np.max(np.abs(LHS - RHS))
print(f"Model C balance error: {error_C:.10f}")

# ====================================================================
# SETTLEMENT ACCOUNTING VALIDATION
# ====================================================================
total_settlement = sum(result["settlement_cost"] for result in settlement_results.values())

reconstructed_C = total_settlement - manager_surplus
error = abs(reconstructed_C - result_C["cost"])

print(f"Reconstructed C cost: {reconstructed_C:.6f}")
print(f"Actual C cost: {result_C['cost']:.6f}")
print(f"Settlement accounting error: {error:.10f}")


# ====================================================================
# APPLIANCE CONSTRAINT VALIDATION
# ====================================================================
def validate_appliances(member, result):

    load = result["load"]
    pv = result["pv"]
    deviation = result["deviation"]
    charge = result["charge"]
    discharge = result["discharge"]
    soc = result["soc"]

    errors = {}

    # Load constraints
    errors["load_lower"] = np.max(
        np.maximum(member.load_lower_kWh - load, 0)
    )

    errors["load_upper"] = np.max(
        np.maximum(load - member.load_upper_kWh, 0)
    )

    errors["daily_minimum"] = max(
        member.min_daily_energy_kWh - np.sum(load), 0
    )

    # Load deviation
    errors["deviation"] = np.max(
        np.abs(deviation - np.abs(load - member.reference_load))
    )

    # PV constraints
    errors["pv_lower"] = np.max(np.maximum(-pv, 0))

    errors["pv_upper"] = np.max(
        np.maximum(pv - member.pv_available, 0)
    )

    # Battery constraints
    if member.has_battery:

        errors["charge_limit"] = np.max(
            np.maximum(charge - member.battery_max_charge_kW, 0)
        )

        errors["discharge_limit"] = np.max(
            np.maximum(discharge - member.battery_max_discharge_kW, 0)
        )

        errors["soc_upper"] = np.max(
            np.maximum(soc - member.battery_capacity_kWh, 0)
        )

        previous_soc = np.concatenate(
            ([member.battery_initial_soc_kWh], soc[:-1])
        )

        expected_soc = (
            previous_soc
            + member.battery_charging_efficiency * charge
            - discharge / member.battery_discharging_efficiency
        )

        errors["soc_dynamics"] = np.max(
            np.abs(soc - expected_soc)
        )

        errors["terminal_soc"] = abs(
            soc[-1] - member.battery_initial_soc_kWh
        )

        errors["battery_nonnegative"] = max(
            np.max(np.maximum(-charge, 0)),
            np.max(np.maximum(-discharge, 0)),
            np.max(np.maximum(-soc, 0))
        )

    else:

        errors["no_battery"] = max(
            np.max(np.abs(charge)),
            np.max(np.abs(discharge)),
            np.max(np.abs(soc))
        )

    return errors

# ====================================================================
# RUN APPLIANCE VALIDATION
# ====================================================================
models = {
    "R": result_R,
    "I": result_I,
    "C": result_C["members"]
}

tolerance = 1e-6

for model_name, results in models.items():

    max_error = 0

    for member in com.members:

        i = member.consumer_id

        errors = validate_appliances(member, results[i])

        max_error = max(max_error, max(errors.values()))

        for constraint, error in errors.items():

            if error > tolerance:

                print(
                    f"FAILED: {model_name}, {i}, "
                    f"{constraint}: {error}"
                )

    print(f"Model {model_name} appliance error: {max_error:.10f}")
    print(f"Validation passed: {max_error <= tolerance}")
# ====================================================================
    # CONTRACT VALIDATION
# ====================================================================
max_error_I = 0

for i, result in result_I.items():

    cap = com.contract.individual_capacity_limit_kW[i]

    expected_exceedance = np.maximum(
        result["import"] - cap, 0
    )

    error = np.max(
        np.abs(result["exceedance"] - expected_exceedance)
    )

    max_error_I = max(max_error_I, error)


expected_exceedance_C = np.maximum(
    result_C["import"] - com.contract.capacity_limit_kW, 0
)

error_C = np.max(
    np.abs(result_C["exceedance"] - expected_exceedance_C)
)

print(f"Model I exceedance error: {max_error_I:.10f}")
print(f"Model C exceedance error: {error_C:.10f}")
# ====================================================================
# SETTLEMENT VALIDATION
# ====================================================================
total_settlement = sum(
    result["settlement_cost"]
    for result in settlement_results.values()
)

reconstructed_C = total_settlement - manager_surplus

error = abs(reconstructed_C - result_C["cost"])

print(f"Reconstructed C cost: {reconstructed_C:.6f}")
print(f"Actual C cost: {result_C['cost']:.6f}")
print(f"Settlement accounting error: {error:.10f}")

# ====================================================================
# LIMIT CASE VALUDATION
# ====================================================================
model = gp.Model("Limit_case")
model.Params.OutputFlag = 0

T = range(24)
objective = 0

for member in com.members:

    Load, PV, Deviation, Charge, Discharge, SOC = (
        add_appliances(model, member, T)
    )

    Import = model.addVars(T, lb=0)
    Export = model.addVars(T, lb=0)

    for t in T:

        model.addConstr(
            Import[t] - Export[t]
            == Load[t] - PV[t] + Charge[t] - Discharge[t]
        )

        objective += (
            (member.energy_price[t] + member.import_tariff)
            * Import[t]

            - (member.energy_price[t] - member.export_tariff)
            * Export[t]

            + member.linear_disutility * Deviation[t]

            + member.pv_marginal_cost * PV[t]
        )

model.setObjective(objective, GRB.MINIMIZE)
model.optimize()

assert model.Status == GRB.OPTIMAL

reference_cost = sum(
    result["cost"] for result in result_R.values()
)

print(f"Limit-case cost: {model.ObjVal:.6f}")
print(f"Reference cost: {reference_cost:.6f}")
print(f"Limit-case error: {abs(model.ObjVal-reference_cost):.10f}")

# ====================================================================

# CONGESTION METRIC VERIFICATION
# ====================================================================
aggregate_R = sum(
    result["import"] for result in result_R.values()
)

aggregate_I = sum(
    result["import"] for result in result_I.values()
)

aggregate_C = result_C["import"]

cap = com.contract.capacity_limit_kW

for name, aggregate in [
    ("R", aggregate_R),
    ("I", aggregate_I),
    ("C", aggregate_C)
]:

    exceedance = np.maximum(aggregate - cap, 0)

    print(f"\nModel {name}")
    print("Peak import:", np.max(aggregate))
    print("Peak hour:", np.argmax(aggregate))
    print("Total exceedance:", np.sum(exceedance))
    print("Maximum exceedance:", np.max(exceedance))

    print("Congested hours (1e-6):",
          np.sum(exceedance > 1e-6))

    print("Congested hours (1e-4):",
          np.sum(exceedance > 1e-4))

# ====================================================================
# FLEXIBILITY
# ====================================================================

def flexibility_by_class(com, schedules):

    shifted = {
        "C1": 0.0,
        "C2": 0.0,
        "C3": 0.0,
        "C4": 0.0
    }

    for member in com.members:

        i = member.consumer_id
        consumer_class = i.split("_")[0]

        difference = (
            schedules[i]["load"] - member.reference_load
        )

        increase = np.sum(np.maximum(difference, 0))
        decrease = np.sum(np.maximum(-difference, 0))

        shifted[consumer_class] += min(increase, decrease)

    return shifted


capacity_factors = [0.5, 0.75, 1, 1.25, 1.5, 2]

for factor in capacity_factors:

    com_new = deepcopy(com)

    com_new.contract.capacity_limit_kW *= factor

    result = solve_community(com_new)

    flexibility = flexibility_by_class(
        com_new, result["members"]
    )

    print(f"\nCapacity: {9.39 * factor:.3f} kW")

    for consumer_class, shifted in flexibility.items():

        print(f"{consumer_class}: {shifted:.2f} kWh")

# ====================================================================
# CONGESTION COMPARISON
# ====================================================================

for factor in capacity_factors:

    cap = com.contract.capacity_limit_kW * factor

    exceedance = np.maximum(aggregate_R - cap, 0)

    print(f"Capacity: {cap[0]:.3f} kW | "
        f"R exceedance: {np.sum(exceedance):.2f} kWh | "
        f"Congested hours: {np.sum(exceedance > 1e-4)}")