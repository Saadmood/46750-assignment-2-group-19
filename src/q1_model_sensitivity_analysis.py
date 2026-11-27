import numpy as np
from copy import deepcopy
from data_loader import load_community

from q1_model import (
    solve_individual,
    solve_community,
    congestion_metrics,
    individual_cost_breakdown,
    community_cost_breakdown,
    flexibility_analysis)
com = load_community("base", day="d1")
assert np.isclose(com.contract.tariff_discount_ratio, 0.75)

def compute_R():
    result_R = {}
    for member in com.members:
        result_R[member.consumer_id] = solve_individual(member)
    total_R = sum(r["cost"] for r in result_R.values())
    return total_R

total_R = compute_R()
def sensitivity_analysis_tariff(tarrif):
    
    com_new = deepcopy(com)
    com_new.contract.tariff_discount_ratio = tarrif
    cap = com_new.contract.capacity_limit_kW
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
    
    return {"Economic_cost_C": total_C,
            "Benefit_C": economic_benefit_C,
            "Benefit_percentage_C": economic_benefit_percentage_C,
            "Congestion_metrics_C": congestion_metric_C,
            "Economic_cost_I": total_I,
            "Benefit_I": economic_benefit_I,
            "Benefit_percentage_I": economic_benefit_percentage_I,
            "Congestion_metrics_I": congestion_metric_I}

discounts = [0, 0.25, 0.5, 0.75, 0.9, 0.99]

def discounts(discounts):
    discounted_tariffs = {}
    for i in discounts:
        discounted_tariffs[i] = sensitivity_analysis_tariff(i)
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




