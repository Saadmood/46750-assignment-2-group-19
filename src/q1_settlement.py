import numpy as np
from data_loader import load_community
from q1_model import (solve_community, solve_individual, add_appliances,
                      individual_cost_breakdown, community_cost_breakdown, save_output)
import gurobipy as gp
from gurobipy import GRB
from copy import deepcopy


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


def main():
    com = load_community('base', day="d1")
    result_C = solve_community(com)

    result_R = {}
    result_I = {}
    settlement_results = {}
    validation = {}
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
        validation[f"balance_{model_name}"] = max_error
        validation[f"no_simultaneous_meter_{model_name}"] = max(np.max(np.minimum(r["import"], r["export"])) for r in results.values())
        print(f"Model {model_name} balance error: {max_error:.10f}")


    # COMMUNITY BALANCE

    LHS = result_C["import"] - result_C["export"]
    RHS = sum(result_C["net"].values())
    error_C = np.max(np.abs(LHS - RHS))
    validation["balance_C"] = error_C
    validation["no_simultaneous_meter_C"] = np.max(np.minimum(result_C["import"], result_C["export"]))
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

        validation[f"appliance_{model_name}"] = max_error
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

    validation["exceedance_I"] = max_error_I
    validation["exceedance_C"] = error_C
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
    validation["centralized_limit_case"] = abs(model.ObjVal-reference_cost)
    print(f"Limit-case error: {abs(model.ObjVal-reference_cost):.10f}")
    model.dispose()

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

    capacity_factors = [0.5, 0.75, 1, 1.25, 1.5, 2]
    flexibility_rows = []

    for factor in capacity_factors:

        com_new = deepcopy(com)

        com_new.contract.capacity_limit_kW *= factor

        result = solve_community(com_new)

        flexibility = flexibility_by_class(
            com_new, result["members"]
        )

        flexibility_rows.append({"capacity_kW": com_new.contract.capacity_limit_kW[0], **flexibility})
        print(f"\nCapacity: {com_new.contract.capacity_limit_kW[0]:.3f} kW")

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

    save_output("flexibility_capacity.csv", flexibility_rows)
    save_output("settlement.csv", [
        {"member": i, "cost_R_DKK": r["cost_R"], "cost_I_DKK": r["cost_I"],
         "payment_DKK": r["electricity_payment"], "local_cost_DKK": r["local_cost"],
         "settlement_cost_DKK": r["settlement_cost"], "gain_vs_R_DKK": r["benefit_R"],
         "gain_vs_I_DKK": r["benefit_I"], "IR_R": r["IR_R"], "IR_I": r["IR_I"],
         "IR_both": r["IR_R"] and r["IR_I"],
         "rebate_both_DKK": max(0, -r["benefit_R"], -r["benefit_I"])}
        for i, r in settlement_results.items()
    ])

    asset_rows = []
    for label, suffix in [("Load only", ""), ("Battery only", "_B"),
                          ("PV only", "_PV"), ("PV and battery", "_PVB")]:
        group = [r for i, r in settlement_results.items() if i[2:] == suffix]
        asset_rows.append({
            "asset_type": label, "members": len(group),
            "mean_gain_R_DKK": np.mean([r["benefit_R"] for r in group]),
            "mean_gain_I_DKK": np.mean([r["benefit_I"] for r in group]),
            "losers_R": sum(not r["IR_R"] for r in group),
            "losers_I": sum(not r["IR_I"] for r in group)
        })
    save_output("settlement_by_asset.csv", asset_rows)

    rebate_R = sum(max(0, -r["benefit_R"]) for r in settlement_results.values())
    rebate_I = sum(max(0, -r["benefit_I"]) for r in settlement_results.values())
    rebate_both = sum(max(0, -r["benefit_R"], -r["benefit_I"]) for r in settlement_results.values())
    save_output("manager_budget.csv", [{
        "receipts_DKK": total_payments, "meter_cost_DKK": meter_cost,
        "surplus_DKK": manager_surplus, "total_settlement_DKK": total_settlement,
        "IR_R": count_IR_R, "IR_I": count_IR_I, "IR_both": count_IR_both,
        "min_rebate_R_DKK": rebate_R, "min_rebate_I_DKK": rebate_I,
        "min_rebate_both_DKK": rebate_both,
        "remaining_after_rebates_DKK": manager_surplus - rebate_both
    }])

    a = (1 - com.contract.tariff_discount_ratio) * com.import_tariff
    b = (1 - com.contract.tariff_discount_ratio) * com.export_tariff
    alpha = com.contract.penalty_DKK_per_kWh
    cap = com.contract.capacity_limit_kW
    hourly_payments = sum(internal_prices * q for q in result_C["net"].values())
    hourly_meter_cost = ((com.energy_price + a) * result_C["import"]
                         - (com.energy_price - b) * result_C["export"]
                         + (alpha - a) * result_C["exceedance"])
    mu = np.where(result_C["import"] > 1e-6, internal_prices - com.energy_price - a, 0)

    save_output("hourly_profiles.csv", [
        {"hour": t, "energy_price_DKK_per_kWh": com.energy_price[t],
         "import_price_DKK_per_kWh": com.energy_price[t] + a,
         "export_price_DKK_per_kWh": com.energy_price[t] - b,
         "internal_price_DKK_per_kWh": internal_prices[t],
         "cap_multiplier_DKK_per_kWh": mu[t], "cap_kW": cap[t],
         "R_import_kW": aggregate_R[t], "I_import_kW": aggregate_I[t],
         "C_import_kW": aggregate_C[t], "C_export_kW": result_C["export"][t],
         "C_exceedance_kWh": result_C["exceedance"][t],
         "net_receipts_DKK": hourly_payments[t], "external_cost_DKK": hourly_meter_cost[t],
         "manager_surplus_DKK": hourly_payments[t] - hourly_meter_cost[t]}
        for t in range(24)
    ])

    dispatch_rows = []
    hourly_flexibility = []
    for X, schedules in models.items():
        for member in com.members:
            i = member.consumer_id
            r = schedules[i]
            for t in range(24):
                dispatch_rows.append({
                    "model": X, "member": i, "hour": t,
                    "reference_load_kWh": member.reference_load[t],
                    "available_PV_kWh": member.pv_available[t],
                    **{k: r[k][t] for k in ["load", "pv", "charge", "discharge", "soc", "deviation"]},
                    "net_demand_kWh": r["load"][t] - r["pv"][t] + r["charge"][t] - r["discharge"][t],
                    "meter_import_kWh": r["import"][t] if X != "C" else None,
                    "meter_export_kWh": r["export"][t] if X != "C" else None,
                    "billed_exceedance_kWh": r["exceedance"][t] if X != "C" else None
                })
        for consumer_class in ["C1", "C2", "C3", "C4"]:
            difference = [
                schedules[m.consumer_id]["load"] - m.reference_load
                for m in com.members if m.consumer_id.split("_")[0] == consumer_class
            ]
            for t in range(24):
                hourly_flexibility.append({
                    "model": X, "class": consumer_class, "hour": t,
                    "net_deviation_kWh": sum(d[t] for d in difference),
                    "upward_deviation_kWh": sum(max(0, d[t]) for d in difference),
                    "downward_deviation_kWh": sum(max(0, -d[t]) for d in difference)
                })
    save_output("member_dispatch.csv", dispatch_rows)
    save_output("hourly_flexibility.csv", hourly_flexibility)

    breakdown_R = individual_cost_breakdown(com, result_R)
    breakdown_I = individual_cost_breakdown(com, result_I, com.contract)
    breakdown_C = community_cost_breakdown(com, result_C)
    validation["objective_reconstruction_R"] = abs(sum(breakdown_R.values()) - reference_cost)
    validation["objective_reconstruction_I"] = abs(sum(breakdown_I.values()) - sum(r["cost"] for r in result_I.values()))
    validation["objective_reconstruction_C"] = abs(sum(breakdown_C.values()) - result_C["cost"])
    validation["settlement_accounting"] = abs(total_settlement - manager_surplus - result_C["cost"])
    validation["meter_reconstruction"] = abs(np.sum(hourly_meter_cost) - meter_cost)
    validation["congestion_rent"] = abs(manager_surplus - np.sum(mu * cap))
    validation["price_dual_feasibility"] = max(
        np.max(np.maximum(com.energy_price - b - internal_prices, 0)),
        np.max(np.maximum(internal_prices - com.energy_price - a - mu, 0)),
        np.max(np.maximum(-mu, 0)),
        np.max(np.maximum(mu - (alpha - a), 0))
    )
    validation["meter_complementarity"] = max(
        np.max(np.abs(result_C["import"] * (com.energy_price + a - internal_prices + mu))),
        np.max(np.abs(result_C["export"] * (internal_prices - com.energy_price + b))),
        np.max(np.abs(result_C["exceedance"] * (alpha - a - mu))),
        np.max(np.abs(mu * (result_C["import"] - result_C["exceedance"] - cap)))
    )
    save_output("validation.csv", [
        {"test": key, "residual": value, "tolerance": tolerance,
         "passed": np.isfinite(value) and value <= tolerance}
        for key, value in validation.items()
    ])
    for key, value in validation.items():
        print(key, value)
    assert all(np.isfinite(value) and value <= tolerance for value in validation.values()), "Validation failed"


if __name__ == "__main__":
    main()
