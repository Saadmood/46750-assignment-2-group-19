"""Export and validate Q1 numerical results from the same solves as the figures."""
import csv
from pathlib import Path
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from q1_model import add_appliances, congestion_metrics, flexibility_analysis

TOL = 1e-6

def write_rows(folder, filename, rows):
    """Save a nonempty sequence of dictionaries as CSV."""
    rows = list(rows)
    path = Path(folder) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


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


def limit_case_cost(com):
    """Centralized R with separate meters, full tariffs and no cap."""
    model = gp.Model("Q1_limit_case")
    model.Params.OutputFlag = 0
    T = range(24)
    objective = gp.LinExpr()
    for m in com.members:
        load,pv,dev,ch,dis,soc = add_appliances(model,m,T)
        imp = model.addVars(T,lb=0)
        exp = model.addVars(T,lb=0)
        for t in T:
            model.addConstr(imp[t]-exp[t] == load[t]-pv[t]+ch[t]-dis[t])
            objective += ((m.energy_price[t]+m.import_tariff)*imp[t]
                          -(m.energy_price[t]-m.export_tariff)*exp[t]
                          +m.linear_disutility*dev[t]+m.pv_marginal_cost*pv[t])
    model.setObjective(objective,GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Limit case failed: {model.Status}")
    value = model.ObjVal
    model.dispose()
    return value


def export_base_summary(folder,com,R,I,C,breakdown_R,breakdown_I,breakdown_C):
    """Export base-case costs, congestion metrics and flexibility by class."""
    cap = com.contract.capacity_limit_kW
    aggregate = {"R":sum(r["import"] for r in R.values()),
                 "I":sum(r["import"] for r in I.values()),"C":C["import"]}
    costs = {"R":sum(r["cost"] for r in R.values()),
             "I":sum(r["cost"] for r in I.values()),"C":C["cost"]}
    breakdown = {"R":breakdown_R,"I":breakdown_I,"C":breakdown_C}
    schedules = {"R":R,"I":I,"C":C["members"]}
    summary = []
    for X in ("R","I","C"):
        metrics = congestion_metrics(aggregate[X],cap)
        summary.append({"model":X,"cost_DKK":costs[X],
                        "benefit_vs_R_DKK":costs["R"]-costs[X],
                        "benefit_vs_R_percent":100*(costs["R"]-costs[X])/costs["R"],
                        "peak_reduction_percent":100*(1-metrics["peak"]/max(aggregate["R"])),
                        "hours_at_or_below_cap":24-metrics["congested_hours"],
                        **metrics,**{f"{k}_DKK":v for k,v in breakdown[X].items()}})
    write_rows(folder,"base_case.csv",summary)
    for row in summary:
        print(row)

    write_rows(folder,"individual_costs.csv",[
        {"member":m.consumer_id,
         "cost_R_DKK":R[m.consumer_id]["cost"],
         "cost_I_DKK":I[m.consumer_id]["cost"],
         "local_cost_C_DKK":C["local_cost"][m.consumer_id]}
        for m in com.members])
    write_rows(folder,"flexibility_base.csv",[
        {"model":X,"class":k,"shifted_kWh":v}
        for X,dispatch in schedules.items() for k,v in flexibility_analysis(com,dispatch).items()])
    return aggregate, costs, breakdown, schedules


def export_base(folder,com,R,I,C,breakdown_R,breakdown_I,breakdown_C):
    """Export base-case tables, settlement, hourly schedules and residual checks."""
    cap = com.contract.capacity_limit_kW
    aggregate, costs, breakdown, schedules = export_base_summary(
        folder,com,R,I,C,breakdown_R,breakdown_I,breakdown_C)
    price = C["dual_price"]
    a = (1-com.contract.tariff_discount_ratio)*com.import_tariff
    b = (1-com.contract.tariff_discount_ratio)*com.export_tariff
    alpha = com.contract.penalty_DKK_per_kWh
    payments = sum(price*q for q in C["net"].values())
    meter = ((com.energy_price+a)*C["import"]-(com.energy_price-b)*C["export"]
             +(alpha-a)*C["exceedance"])
    surplus = float(np.sum(payments-meter))
    # For the positive base-case cap, positive imports identify the cap
    # multiplier; a slack cap has multiplier zero.
    mu = np.where(C["import"]>TOL,price-(com.energy_price+a),0.0)
    members = []
    dispatch_rows = []
    for m in com.members:
        i = m.consumer_id
        payment = float(np.sum(price*C["net"][i]))
        local = C["local_cost"][i]
        cost = payment+local
        gain_R = R[i]["cost"]-cost
        gain_I = I[i]["cost"]-cost
        members.append({"member":i,"cost_R_DKK":R[i]["cost"],
                        "cost_I_DKK":I[i]["cost"],"payment_DKK":payment,
                        "local_cost_DKK":local,"settlement_cost_DKK":cost,
                        "gain_vs_R_DKK":gain_R,"gain_vs_I_DKK":gain_I,
                        "IR_R":gain_R>=-TOL,"IR_I":gain_I>=-TOL,
                        "IR_both":gain_R>=-TOL and gain_I>=-TOL,
                        "rebate_both_DKK":max(0.0,-gain_R,-gain_I)})
        for X,dispatch in schedules.items():
            r = dispatch[i]
            for t in range(24):
                dispatch_rows.append({"model":X,"member":i,"hour":t,
                    "reference_load_kWh":m.reference_load[t],
                    "available_PV_kWh":m.pv_available[t],
                    **{k:r[k][t] for k in ("load","pv","charge","discharge","soc","deviation")},
                    "net_demand_kWh":r["load"][t]-r["pv"][t]+r["charge"][t]-r["discharge"][t],
                    "meter_import_kWh":r["import"][t] if X!="C" else "",
                    "meter_export_kWh":r["export"][t] if X!="C" else "",
                    "billed_exceedance_kWh":r["exceedance"][t] if X!="C" else ""})
    write_rows(folder,"member_dispatch.csv",dispatch_rows)
    write_rows(folder,"settlement.csv",members)
    types = []
    for label,suffix in (("Load only",""),("Battery only","_B"),("PV only","_PV"),("PV and battery","_PVB")):
        group = [r for r in members if r["member"][2:]==suffix]
        types.append({"asset_type":label,"members":len(group),
                      "mean_gain_R_DKK":np.mean([r["gain_vs_R_DKK"] for r in group]),
                      "mean_gain_I_DKK":np.mean([r["gain_vs_I_DKK"] for r in group]),
                      "losers_R":sum(not r["IR_R"] for r in group),
                      "losers_I":sum(not r["IR_I"] for r in group)})
    write_rows(folder,"settlement_by_asset.csv",types)
    budget = {"receipts_DKK":float(np.sum(payments)),"meter_cost_DKK":float(np.sum(meter)),
              "surplus_DKK":surplus,"total_settlement_DKK":sum(r["settlement_cost_DKK"] for r in members),
              "IR_R":sum(r["IR_R"] for r in members),"IR_I":sum(r["IR_I"] for r in members),
              "IR_both":sum(r["IR_both"] for r in members),
              "min_rebate_R_DKK":sum(max(0,-r["gain_vs_R_DKK"]) for r in members),
              "min_rebate_I_DKK":sum(max(0,-r["gain_vs_I_DKK"]) for r in members),
              "min_rebate_both_DKK":sum(r["rebate_both_DKK"] for r in members)}
    budget["remaining_after_rebates_DKK"] = surplus-budget["min_rebate_both_DKK"]
    write_rows(folder,"manager_budget.csv",[budget])
    print("Manager budget:",budget)
    write_rows(folder,"hourly_profiles.csv",[
        {"hour":t,"energy_price_DKK_per_kWh":com.energy_price[t],
         "import_price_DKK_per_kWh":com.energy_price[t]+a,
         "export_price_DKK_per_kWh":com.energy_price[t]-b,
         "internal_price_DKK_per_kWh":price[t],"cap_multiplier_DKK_per_kWh":mu[t],
         "cap_kW":cap[t],"R_import_kW":aggregate["R"][t],"I_import_kW":aggregate["I"][t],
         "C_import_kW":aggregate["C"][t],"C_export_kW":C["export"][t],
         "C_exceedance_kWh":C["exceedance"][t],"net_receipts_DKK":payments[t],
         "external_cost_DKK":meter[t],"manager_surplus_DKK":payments[t]-meter[t]}
        for t in range(24)])
    write_rows(folder,"hourly_flexibility.csv",[
        {"model":X,"class":cl,"hour":t,
         "net_deviation_kWh":sum(dispatch[m.consumer_id]["load"][t]-m.reference_load[t]
                                for m in com.members if m.consumer_id.split("_")[0]==cl),
         "upward_deviation_kWh":sum(max(0,dispatch[m.consumer_id]["load"][t]-m.reference_load[t])
                                  for m in com.members if m.consumer_id.split("_")[0]==cl),
         "downward_deviation_kWh":sum(max(0,m.reference_load[t]-dispatch[m.consumer_id]["load"][t])
                                    for m in com.members if m.consumer_id.split("_")[0]==cl)}
        for X,dispatch in schedules.items() for cl in ("C1","C2","C3","C4") for t in range(24)])
    def max_abs(x):
        return float(np.max(np.abs(x)))
    checks = {}
    for X,dispatch in schedules.items():
        checks[f"appliance_{X}"] = max(max(validate_appliances(m,dispatch[m.consumer_id]).values()) for m in com.members)
        if X!="C":
            checks[f"balance_{X}"] = max(max_abs(r["import"]-r["export"]-r["load"]+r["pv"]-r["charge"]+r["discharge"]) for r in dispatch.values())
            checks[f"no_simultaneous_meter_{X}"] = max(max_abs(np.minimum(r["import"],r["export"])) for r in dispatch.values())
        checks[f"objective_reconstruction_{X}"] = abs(sum(breakdown[X].values())-costs[X])
    checks["balance_C"] = max_abs(C["import"]-C["export"]-sum(C["net"].values()))
    checks["no_simultaneous_meter_C"] = max_abs(np.minimum(C["import"],C["export"]))
    checks["exceedance_I"] = max(max_abs(r["exceedance"]-np.maximum(r["import"]-com.contract.individual_capacity_limit_kW[i],0)) for i,r in I.items())
    checks["exceedance_C"] = max_abs(C["exceedance"]-np.maximum(C["import"]-cap,0))
    checks["settlement_accounting"] = abs(budget["total_settlement_DKK"]-surplus-costs["C"])
    checks["meter_reconstruction"] = abs(np.sum(meter)-C["meter_cost"])
    checks["congestion_rent"] = abs(surplus-np.sum(mu*cap))
    # A binding cap need not have a strictly positive multiplier.
    checks["price_dual_feasibility"] = float(max(
        np.max(np.maximum(com.energy_price-b-price,0)),
        np.max(np.maximum(price-com.energy_price-a-mu,0)),
        np.max(np.maximum(-mu,0)),
        np.max(np.maximum(mu-(alpha-a),0))))
    checks["meter_complementarity"] = float(max(
        max_abs(C["import"]*(com.energy_price+a-price+mu)),
        max_abs(C["export"]*(price-com.energy_price+b)),
        max_abs(C["exceedance"]*(alpha-a-mu)),
        max_abs(mu*(C["import"]-C["exceedance"]-cap))))

    limit = limit_case_cost(com)
    checks["centralized_limit_case"] = abs(limit-costs["R"])
    write_rows(folder,"validation.csv",[{"test":k,"residual":v,"tolerance":TOL,"passed":v<=TOL} for k,v in checks.items()])
    print(f"Centralized limit case: {limit:.9f}; R: {costs['R']:.9f}")
    for k,v in checks.items():
        print(f"{k}: {v:.10g} ({'PASS' if v<=TOL else 'FAIL'})")
    failed = [k for k,v in checks.items() if not np.isfinite(v) or v>TOL]
    if failed:
        raise RuntimeError("Q1 validation failed: "+", ".join(failed))


def export_sweep(folder,parameter,rows):
    """Write all sensitivity metrics, excluding nested schedules."""
    write_rows(folder,f"sweep_{parameter}.csv",[{k:v for k,v in r.items() if k!="members"} for r in rows])


def export_break_even(folder,experiments,reference_cost,base_cap,filename="break_even.csv"):
    """Identify sign-changing sampled brackets."""
    out = []
    for name,X,rows in experiments:
        ordered = sorted(rows,key=lambda r:r["parameter"])
        pair = next(((lo,hi) for lo,hi in zip(ordered[:-1],ordered[1:])
                    if (reference_cost-lo[f"cost_{X}"])*(reference_cost-hi[f"cost_{X}"])<=0),None)
        unit = {"capacity":"kW","discount":"fraction","penalty":"DKK/kWh"}[name]
        if pair is None:
            out.append({"experiment":name,"model":X,"lower":"","upper":"","unit":unit,
                        "cost_lower_DKK":"","cost_upper_DKK":""})
        else:
            lo,hi=pair
            scale=base_cap if name=="capacity" else 1.0
            out.append({"experiment":name,"model":X,"lower":scale*lo["parameter"],
                        "upper":scale*hi["parameter"],"unit":unit,
                        "cost_lower_DKK":lo[f"cost_{X}"],"cost_upper_DKK":hi[f"cost_{X}"]})
    write_rows(folder,filename,out)
    for row in out:
        print("Break-even:",row)
