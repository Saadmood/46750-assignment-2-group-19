import numpy as np
from copy import deepcopy
from data_loader import load_community

from q1_model import (solve_individual, solve_community, congestion_metrics, individual_cost_breakdown, community_cost_breakdown, flexibility_analysis)
from q1_model import save_output
import argparse

def evaluate_contract(com_new, tariff=None, factor=None, penalty=None):
    if tariff is not None:
        com_new.contract.tariff_discount_ratio = tariff
    if penalty is not None:
        com_new.contract.penalty_DKK_per_kWh = penalty
    if factor is not None:
        com_new.contract.capacity_limit_kW *= factor
        for i, individual_cap in (com_new.contract.individual_capacity_limit_kW.items()):
            com_new.contract.individual_capacity_limit_kW[i] = (individual_cap * factor)     
    return com_new.contract.capacity_limit_kW

def sensitivity_analysis(tariff=None, factor=None, penalty=None, com=None, result_R=None):
    if com is None:
        com = load_community('base', day='d1')
    if result_R is None:
        result_R = {member.consumer_id: solve_individual(member) for member in com.members}
    total_R = sum(r['cost'] for r in result_R.values())
    com_new = deepcopy(com)
    cap = evaluate_contract(com_new, tariff, factor, penalty)
    result_C = solve_community(com_new)
    total_C = result_C['cost']
    economic_benefit_C = total_R - total_C
    economic_benefit_percentage_C = economic_benefit_C / total_R * 100
    aggregate_C = result_C["import"]
    congestion_metric_C = congestion_metrics(aggregate_C, cap)

    result_I = {}
    for member in com_new.members:
        result_I[member.consumer_id] = solve_individual(member, com_new.contract)
    total_I = sum(r["cost"] for r in result_I.values())
    economic_benefit_I = total_R - total_I
    economic_benefit_percentage_I = economic_benefit_I / total_R * 100
    aggregate_I = np.zeros(24)
    for result in result_I.values():
        aggregate_I += result["import"]
    congestion_metric_I = congestion_metrics(aggregate_I, cap)
    
    return {"Economic_cost_R": total_R,
            "Congestion_metrics_R": congestion_metrics(sum(r["import"] for r in result_R.values()), cap),
            "cap_kW": cap[0],
            "billed_exceedance_I_kWh": sum(np.sum(r["exceedance"]) for r in result_I.values()),
            "members": result_C["members"],
            "Economic_cost_C": total_C,
            "Benefit_C": economic_benefit_C,
            "Benefit_percentage_C": economic_benefit_percentage_C,
            "Congestion_metrics_C": congestion_metric_C,
            "Economic_cost_I": total_I,
            "Benefit_I": economic_benefit_I,
            "Benefit_percentage_I": economic_benefit_percentage_I,
            "Congestion_metrics_I": congestion_metric_I}

def print_results(name, result):
    print(f"\n--- {name} ---")
    for model in ["I", "C"]:
        cost = result[f"Economic_cost_{model}"]
        benefit = result[f"Benefit_{model}"]
        congestion = result[f"Congestion_metrics_{model}"]
        print(f"\nModel {model}")
        print(f"Cost: {cost:.2f} DKK")
        print(f"Benefit: {benefit:.2f} DKK")
        print(f"Peak: {congestion['peak']:.2f} kW")
        print(f"Exceedance: {congestion['total_exceedance']:.2f} kWh")
        print(f"Congested hours: {congestion['congested_hours']}")

def find_break_even(results, model):
    previous_parameter = None
    previous_benefit = None

    for parameter, result in sorted(results.items()):
        benefit = result[f"Benefit_{model}"]

        if abs(benefit) < 1e-6:
            return parameter, parameter

        if previous_benefit is not None:
            if previous_benefit * benefit < 0:
                return previous_parameter, parameter

        previous_parameter = parameter
        previous_benefit = benefit

    return None

def discounts(discounts):
    discounted_tariffs = {}
    for i in discounts:
        discounted_tariffs[i] = sensitivity_analysis(i)
    discount_I = [discounted_tariffs[i]["Economic_cost_I"] for i in discounts]
    discount_C = [discounted_tariffs[i]["Economic_cost_C"] for i in discounts]
    return {"discount_I": discount_I, "discount_C": discount_C}

def run_sweep(com, parameter, values, result_R):
    rows = []
    for value in values:
        argument = {"discount": "tariff", "capacity": "factor", "penalty": "penalty"}[parameter]
        result = sensitivity_analysis(**{argument: value}, com=com, result_R=result_R)
        row = {"parameter": value, "cap_kW": result["cap_kW"],
               "billed_exceedance_I_kWh": result["billed_exceedance_I_kWh"],
               "members": result["members"]}
        for X in ["R", "I", "C"]:
            row[f"cost_{X}"] = result[f"Economic_cost_{X}"]
            row[f"benefit_{X}"] = row["cost_R"] - row[f"cost_{X}"]
            row[f"benefit_percent_{X}"] = row[f"benefit_{X}"] / row["cost_R"] * 100
            for key, metric in result[f"Congestion_metrics_{X}"].items():
                row[f"{key}_{X}"] = metric
            row[f"exceedance_{X}"] = result[f"Congestion_metrics_{X}"]["total_exceedance"]
        rows.append(row)
    return rows


def save_sweep(filename, rows):
    save_output(filename, [{k: v for k, v in row.items() if k != "members"} for row in rows])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["all", "discount", "capacity", "penalty"], default="all")
    args = parser.parse_args()
    com = load_community("base", day="d1")
    result_R = {member.consumer_id: solve_individual(member) for member in com.members}
    total_R = sum(r["cost"] for r in result_R.values())

    sweeps = {
        "discount": [0, 0.25, 0.5, 0.75, 0.9, 0.99],
        "capacity": [0.5, 0.75, 1, 1.25, 1.5, 2],
        "penalty": [0.25, 0.5, 1, 2, 5, 10, 15, 20]
    }
    for parameter, values in sweeps.items():
        if args.experiment not in ("all", parameter):
            continue
        rows = run_sweep(com, parameter, values, result_R)
        save_sweep(f"sweep_{parameter}.csv", rows)
        for row in rows:
            print({k: v for k, v in row.items() if k != "members"})
        if parameter == "capacity":
            save_output("flexibility_capacity.csv", [
                {"capacity_kW": row["cap_kW"], **flexibility_analysis(com, row["members"])}
                for row in rows
            ])

    refined = [
        ("discount", "C", [k / 1000000 for k in range(483800, 483811)]),
        ("capacity", "C", [k / 100 for k in range(75, 101)]),
        ("capacity", "I", [k / 100 for k in range(125, 151)]),
        ("penalty", "I", [k / 100 for k in range(100, 201, 5)])
    ]
    break_even_rows = []
    for parameter, X, values in refined:
        if args.experiment not in ("all", parameter):
            continue
        rows = run_sweep(com, parameter, values, result_R)
        save_sweep(f"sweep_refined_{parameter}_{X}.csv", rows)
        results = {row["parameter"]: {f"Benefit_{X}": row[f"benefit_{X}"]} for row in rows}
        bracket = find_break_even(results, X)
        scale = com.contract.capacity_limit_kW[0] if parameter == "capacity" else 1
        lower, upper = bracket if bracket is not None else (None, None)
        break_even_rows.append({
            "experiment": parameter,
            "model": X,
            "lower": lower * scale if lower is not None else None,
            "upper": upper * scale if upper is not None else None,
            "unit": {"discount": "fraction", "capacity": "kW", "penalty": "DKK/kWh"}[parameter],
            "cost_lower_DKK": next((row[f"cost_{X}"] for row in rows if row["parameter"] == lower), None),
            "cost_upper_DKK": next((row[f"cost_{X}"] for row in rows if row["parameter"] == upper), None)
        })
        print(break_even_rows[-1])

    filename = "break_even.csv" if args.experiment == "all" else f"break_even_{args.experiment}.csv"
    save_output(filename, break_even_rows)


if __name__ == "__main__":
    main()
