"""Question 1: individual rationality, budget balance and validation."""
from copy import deepcopy
from pathlib import Path
from data_loader import load_community
from q1_model import (solve_base_case, solve_community, individual_cost_breakdown,
                      community_cost_breakdown, flexibility_analysis)
from q1_model_sensitivity_analysis import COARSE_SWEEPS, evaluate_contract
from q1_outputs import export_base, write_rows, validate_appliances

# Preserve the original function name for users importing it in notebooks.
flexibility_by_class = flexibility_analysis


def main():
    com = load_community("base",day="d1")
    result_R, result_I, result_C = solve_base_case(com)
    breakdown_R = individual_cost_breakdown(com,result_R)
    breakdown_I = individual_cost_breakdown(com,result_I,com.contract)
    breakdown_C = community_cost_breakdown(com,result_C)
    folder = Path(__file__).resolve().parent.parent / "results" / "q1" / "tables"

    # Settlement costs, budget, IR, hourly schedules, and all validation checks.
    export_base(folder,com,result_R,result_I,result_C,
                breakdown_R,breakdown_I,breakdown_C)

    # Flexibility allocated to each class as the shared cap tightens.
    rows = []
    for factor in COARSE_SWEEPS["capacity"]:
        new_com = deepcopy(com)
        cap = evaluate_contract(new_com,factor=factor)
        result = solve_community(new_com)
        row = {"capacity_kW":cap[0],**flexibility_by_class(new_com,result["members"])}
        rows.append(row)
        print(row)
    write_rows(folder,"flexibility_capacity.csv",rows)


if __name__ == "__main__":
    main()
