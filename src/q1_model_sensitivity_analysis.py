import numpy as np
from copy import deepcopy
from data_loader import load_community

from q1_model import (solve_individual, solve_community, congestion_metrics, individual_cost_breakdown, community_cost_breakdown, flexibility_analysis)
com = load_community("base", day="d1")
assert np.isclose(com.contract.tariff_discount_ratio, 0.75)

def compute_R():
    result_R = {}
    for member in com.members:
        result_R[member.consumer_id] = solve_individual(member)
    total_R = sum(r["cost"] for r in result_R.values())
    return total_R

total_R = compute_R()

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

def sensitivity_analysis(tariff=None, factor=None, penalty=None):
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
            "Economic_cost_C": total_C,
            "Benefit_C": economic_benefit_C,
            "Benefit_percentage_C": economic_benefit_percentage_C,
            "Congestion_metrics_C": congestion_metric_C,
            "Economic_cost_I": total_I,
            "Benefit_I": economic_benefit_I,
            "Benefit_percentage_I": economic_benefit_percentage_I,
            "Congestion_metrics_I": congestion_metric_I}


base_result = sensitivity_analysis()
tariff_result = sensitivity_analysis(tariff=0.9)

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





capacity_factors = [0.5, 0.75, 1, 1.25, 1.5, 2]
penalties = [0.25, 0.5, 1, 2, 5, 10, 15, 20]
penalty_result = {}
capacity_result = {}

for penalty in penalties:
    penalty_result[penalty] = sensitivity_analysis(penalty=penalty)

for factor in capacity_factors:
    capacity_result[factor] = sensitivity_analysis(factor=factor)

for penalty, result in penalty_result.items():
    print_results(f"Penalty result for {penalty}", result)

for factor, result in capacity_result.items():
    print_results(f"Capacity result for {factor}", result)
print_results("Base case", base_result)
print_results("Tariff sensitivity", tariff_result)

refined_capacity_C = np.arange(0.75, 1.001, 0.01)
refined_capacity_I = np.arange(1.25, 1.501, 0.01)
refined_penalty_I = np.arange(1, 2.001, 0.05)

results_refined_capacity_C = {}
results_refined_capacity_I = {}
results_refined_penalty_I = {}

for factor in refined_capacity_C:
    results_refined_capacity_C[factor] = sensitivity_analysis(factor=factor)
for factor in refined_capacity_I:
    results_refined_capacity_I[factor] = sensitivity_analysis(factor=factor)
for penalty in refined_penalty_I:
    results_refined_penalty_I[penalty] = sensitivity_analysis(penalty=penalty)
    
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

break_even_C = find_break_even(results_refined_capacity_C, "C")
break_even_I = find_break_even(results_refined_capacity_I, "I")
break_even_penalty = find_break_even(results_refined_penalty_I, "I")

if break_even_C is not None:
    print("C capacity break-even:", [round(x * 9.39, 3) for x in break_even_C], "kW")

if break_even_I is not None:
    print("I capacity break-even:", [round(x * 9.39, 3) for x in break_even_I], "kW")

if break_even_penalty is not None:
    print("I penalty break-even:", [round(x, 3) for x in break_even_penalty], "DKK/kWh")

def discounts(discounts):
    discounted_tariffs = {}
    for i in discounts:
        discounted_tariffs[i] = sensitivity_analysis(i)
    discount_I = [discounted_tariffs[i]["Economic_cost_I"] for i in discounts]
    discount_C = [discounted_tariffs[i]["Economic_cost_C"] for i in discounts]
    return {"discount_I": discount_I, "discount_C": discount_C}


# refined_discounts = np.arange(0.48380, 0.48381, 0.000001)
# discounted_tariffs = {}
# for j, i in enumerate(refined_discounts):
#     discounted_tariffs[i] = sensitivity_analysis_tariff(i)
#     previous_beta = None
#     for beta, result in discounted_tariffs.items():
#         if result["Benefit_C"] >= 0:
#             if previous_beta is not None:
#                 print(f"Break-even for C is between " f"{previous_beta} and {beta}")
#             else:
#                 print("Break-even is at or below the tested range.")
#             break
#         previous_beta = beta
#     else:
#         print("C is not beneficial within the tested range.")

