"""Question 1 contract sensitivity experiments.

Run this file to reproduce the three sensitivity studies and break-even
intervals. The same sweep functions are used in q1_figures.py.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import numpy as np
from data_loader import load_community
from q1_model import solve_individual, solve_community, congestion_metrics, flexibility_analysis
from q1_outputs import export_sweep, export_break_even, write_rows

COARSE_SWEEPS = {
    "discount": [0, 0.25, 0.5, 0.75, 0.9, 0.99],
    "capacity": [0.5, 0.75, 1, 1.25, 1.5, 2],
    "penalty": [0.25, 0.5, 1, 2, 5, 10, 15, 20],
}
REFINED_SWEEPS = [
    ("discount", "C", [k/1000000 for k in range(483800, 483811)]),
    ("capacity", "C", [k/100 for k in range(75, 101)]),
    ("capacity", "I", [k/100 for k in range(125, 151)]),
    ("penalty", "I", [k/100 for k in range(100, 201, 5)]),
]


def reference_results(com):
    """Compute R once; the contract does not affect its dispatch."""
    return {m.consumer_id: solve_individual(m) for m in com.members}


def compute_R():
    """Return the base reference cost (legacy convenience function)."""
    return sum(r["cost"] for r in reference_results(load_community("base",day="d1")).values())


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


def evaluate_case(com, results_R, tariff=None, factor=None, penalty=None):
    """Vary the contract on a copy of the input and solve models I and C."""
    new_com = deepcopy(com)
    cap = evaluate_contract(new_com, tariff, factor, penalty)
    new_I = {m.consumer_id: solve_individual(m,new_com.contract)
             for m in new_com.members}
    new_C = solve_community(new_com)

    costs = {"R": sum(r["cost"] for r in results_R.values()),
             "I": sum(r["cost"] for r in new_I.values()),
             "C": new_C["cost"]}
    aggregate = {"R": sum(r["import"] for r in results_R.values()),
                 "I": sum(r["import"] for r in new_I.values()),
                 "C": new_C["import"]}
    metrics = {X: congestion_metrics(profile,cap)
               for X,profile in aggregate.items()}
    row = {"cap_kW": float(cap[0]),
           "billed_exceedance_I_kWh": sum(np.sum(r["exceedance"]) for r in new_I.values()),
           "members": new_C["members"]}
    for X in ("R","I","C"):
        row[f"cost_{X}"] = costs[X]
        row[f"benefit_{X}"] = costs["R"] - costs[X]
        row[f"benefit_percent_{X}"] = 100*(costs["R"]-costs[X])/costs["R"]
        for key,value in metrics[X].items():
            row[f"{key}_{X}"] = value
        row[f"exceedance_{X}"] = metrics[X]["total_exceedance"]
    return row


def sensitivity_analysis(tariff=None, factor=None, penalty=None):
    """Return the original sensitivity result format for a single scenario."""
    com = load_community("base",day="d1")
    row = evaluate_case(com,reference_results(com),tariff,factor,penalty)
    result = {"Economic_cost_R":row["cost_R"]}
    for X in ("I","C"):
        result[f"Economic_cost_{X}"] = row[f"cost_{X}"]
        result[f"Benefit_{X}"] = row[f"benefit_{X}"]
        result[f"Benefit_percentage_{X}"] = row[f"benefit_percent_{X}"]
        result[f"Congestion_metrics_{X}"] = {
            k:row[f"{k}_{X}"] for k in
            ("peak","peak_hour","max_exceedance","total_exceedance","congested_hours")}
    return result


def run_sweep(com, parameter, values, results_R):
    """Run one contract sweep without changing the original input data."""
    argument = {"discount":"tariff","capacity":"factor","penalty":"penalty"}[parameter]
    rows = []
    for value in values:
        row = evaluate_case(com,results_R,**{argument:value})
        rows.append({"parameter":value,**row})
    return rows


def find_break_even(results, model):
    """Find a sign-changing bracket from the legacy result dictionary."""
    ordered = sorted(results.items())
    for parameter,result in ordered:
        if abs(result[f"Benefit_{model}"]) < 1e-9:
            return parameter,parameter
    for (lo,left),(hi,right) in zip(ordered[:-1],ordered[1:]):
        if left[f"Benefit_{model}"]*right[f"Benefit_{model}"] < 0:
            return lo,hi
    return None


def discounts(values):
    """Return the original individual and community cost sequences."""
    com = load_community("base",day="d1")
    rows = run_sweep(com,"discount",values,reference_results(com))
    return {"discount_I":[r["cost_I"] for r in rows],
            "discount_C":[r["cost_C"] for r in rows]}


def refined_sweeps(com, results_R, experiment="all"):
    """Run the finer intervals used to locate the report break-even points."""
    return [(name,X,run_sweep(com,name,values,results_R))
            for name,X,values in REFINED_SWEEPS
            if experiment=="all" or experiment==name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",choices=["all","discount","capacity","penalty"],
                        default="all")
    args = parser.parse_args()
    com = load_community("base",day="d1")
    results_R = reference_results(com)
    folder = Path(__file__).resolve().parent.parent / "results" / "q1" / "tables"
    for name,values in COARSE_SWEEPS.items():
        if args.experiment!="all" and args.experiment!=name:
            continue
        rows = run_sweep(com,name,values,results_R)
        export_sweep(folder,name,rows)
        for row in rows:
            print({k:v for k,v in row.items() if k!="members"})
        if name=="capacity":
            write_rows(folder,"flexibility_capacity.csv",[
                {"capacity_kW":row["cap_kW"],**flexibility_analysis(com,row["members"])}
                for row in rows])
    refined = refined_sweeps(com,results_R,args.experiment)
    for name,X,rows in refined:
        export_sweep(folder,f"refined_{name}_{X}",rows)
    total_R = sum(r["cost"] for r in results_R.values())
    filename = ("break_even.csv" if args.experiment=="all"
                else f"break_even_{args.experiment}.csv")
    export_break_even(folder,refined,total_R,com.contract.capacity_limit_kW[0],filename)


if __name__ == "__main__":
    main()
