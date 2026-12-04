import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from copy import deepcopy
from pathlib import Path
from q1_outputs import export_base, export_sweep, export_break_even, write_rows
from data_loader import load_community
from q1_model import (
    solve_individual,
    solve_community,
    individual_cost_breakdown,
    community_cost_breakdown, congestion_metrics, flexibility_analysis)

# Create a folder for report figures
folder = Path(__file__).resolve().parent.parent / "results" / "q1" / "figures"
folder.mkdir(parents=True, exist_ok=True)
tables_folder = folder.parent / "tables"

# Load and solve the base case
com = load_community("base", day="d1")

T = np.arange(24)

results_R = {}
results_I = {}

for member in com.members:

    i = member.consumer_id

    results_R[i] = solve_individual(member)

    results_I[i] = solve_individual(member, com.contract)

result_C = solve_community(com)

total_R = sum(r["cost"] for r in results_R.values())
total_I = sum(r["cost"] for r in results_I.values())
total_C = result_C["cost"]

aggregate_R = sum(r["import"] for r in results_R.values())
aggregate_I = sum(r["import"] for r in results_I.values())
aggregate_C = result_C["import"]

cap = com.contract.capacity_limit_kW

def save_figure(fig, filename, width, height):
    fig.update_layout(template="plotly_white", width=width, height=height)
    # fig.write_html(folder / Path(filename).with_suffix(".html"))
    fig.write_image(folder / filename, scale=3)


fig = go.Figure()
for label, values in [("Reference (R)", aggregate_R), ("Individual (I)", aggregate_I),
                      ("Community (C)", aggregate_C)]:
    fig.add_scatter(x=T, y=values, mode="lines", name=label)
fig.add_scatter(x=T, y=cap, mode="lines", line_dash="dash", name="Capacity limit")
fig.update_xaxes(title_text="Hour", dtick=2)
fig.update_yaxes(title_text="Aggregate import [kW]")
save_figure(fig, "q1_import_profiles.png", 900, 450)

breakdown_R = individual_cost_breakdown(
    com, results_R
)

breakdown_I = individual_cost_breakdown(
    com, results_I, com.contract
)

breakdown_C = community_cost_breakdown(
    com, result_C
)

components = [
    "energy",
    "tariff",
    "penalty",
    "disutility",
    "pv"
]

labels = [
    "Energy",
    "Grid tariffs",
    "Penalty",
    "Disutility",
    "PV generation"
]

fig = go.Figure()
for component, label in zip(components, labels):
    fig.add_bar(x=["R", "I", "C"], name=label,
                y=[breakdown_R[component], breakdown_I[component], breakdown_C[component]])
fig.update_layout(barmode="stack", yaxis_title="Daily economic cost [DKK]")
save_figure(fig, "q1_cost_breakdown.png", 700, 500)

consumer_ids = []
benefits_R = []
benefits_I = []

internal_prices = result_C["dual_price"]

for member in com.members:

    i = member.consumer_id

    payment = np.sum(
        internal_prices * result_C["net"][i]
    )

    settlement = payment + result_C["local_cost"][i]

    consumer_ids.append(i)

    benefits_R.append(
        results_R[i]["cost"] - settlement
    )

    benefits_I.append(
        results_I[i]["cost"] - settlement
    )

fig = go.Figure()
fig.add_bar(x=consumer_ids, y=benefits_R, name="Benefit against R")
fig.add_bar(x=consumer_ids, y=benefits_I, name="Benefit against I")
fig.add_hline(y=0, line_color="black", line_width=1)
fig.update_layout(barmode="group", yaxis_title="Individual economic benefit [DKK]")
fig.update_xaxes(tickangle=45)
save_figure(fig, "q1_individual_benefits.png", 1100, 500)

a = (
    (1 - com.contract.tariff_discount_ratio)
    * com.import_tariff
)

b = (
    (1 - com.contract.tariff_discount_ratio)
    * com.export_tariff
)

# Individual rationality and hourly manager budget in one figure.
# Internal payments are signed: net exporters receive money.
hourly_payments = sum(
    internal_prices * result_C["net"][i]
    for i in consumer_ids
)

alpha = com.contract.penalty_DKK_per_kWh

hourly_meter_cost = (
    (com.energy_price + a) * result_C["import"]
    - (com.energy_price - b) * result_C["export"]
    + (alpha - a) * result_C["exceedance"]
)

hourly_surplus = hourly_payments - hourly_meter_cost

total_payments = np.sum(hourly_payments)
meter_cost = np.sum(hourly_meter_cost)
manager_surplus = np.sum(hourly_surplus)

# Verify the hourly reconstruction against the optimized meter cost.
assert np.isclose(meter_cost, result_C["meter_cost"], atol=1e-6, rtol=0)
assert np.isclose(manager_surplus, total_payments - meter_cost,
                  atol=1e-6, rtol=0)

fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.6, 0.4],
    vertical_spacing=0.20,
    subplot_titles=(
        "Individual rationality under dual settlement",
        f"Manager budget: receipts {total_payments:.2f} DKK | "
        f"external cost {meter_cost:.2f} DKK | "
        f"surplus {manager_surplus:.2f} DKK"
    )
)

fig.add_bar(
    x=consumer_ids, y=benefits_R,
    name="Benefit against R", row=1, col=1
)
fig.add_bar(
    x=consumer_ids, y=benefits_I,
    name="Benefit against I", row=1, col=1
)
fig.add_hline(y=0, line_color="black", line_width=1, row=1, col=1)

fig.add_bar(
    x=T, y=hourly_surplus,
    name="Hourly manager surplus",
    marker_color=["#2ca02c" if value >= 0 else "#d62728"
                  for value in hourly_surplus],
    showlegend=False, row=2, col=1
)
fig.add_hline(y=0, line_color="black", line_width=1, row=2, col=1)

fig.update_layout(barmode="group")
fig.update_xaxes(tickangle=45, row=1, col=1)
fig.update_yaxes(title_text="Economic benefit [DKK/day]", row=1, col=1)
fig.update_xaxes(title_text="Hour", dtick=2, row=2, col=1)
fig.update_yaxes(title_text="Manager surplus [DKK]", row=2, col=1)

save_figure(fig, "03_individual_benefits_budget.png", 1100, 800)
save_figure(fig, "q1_individual_benefits_budget.png", 1100, 800)


fig = go.Figure()
fig.add_scatter(x=T, y=internal_prices, mode="lines+markers", name="Internal price")
fig.add_scatter(x=T, y=com.energy_price + a, mode="lines", line_dash="dash",
                name="Discounted import price")
fig.add_scatter(x=T, y=com.energy_price - b, mode="lines", line_dash="dot",
                name="Discounted export price")
fig.update_xaxes(title_text="Hour", dtick=2)
fig.update_yaxes(title_text="Electricity price [DKK/kWh]")
save_figure(fig, "q1_internal_prices.png", 900, 450)

def run_sweep(parameter, values):

    """Solve I and C with a single changed contract parameter."""
    rows = []

    for value in values:

        new_com = deepcopy(com)

        if parameter == "discount":

            new_com.contract.tariff_discount_ratio = value

        elif parameter == "penalty":

            new_com.contract.penalty_DKK_per_kWh = value

        elif parameter == "capacity":

            new_com.contract.capacity_limit_kW *= value

            for i in new_com.contract.individual_capacity_limit_kW:

                new_com.contract.individual_capacity_limit_kW[i] *= value

        new_I = {
            member.consumer_id: solve_individual(
                member, new_com.contract
            )
            for member in new_com.members
        }

        new_C = solve_community(new_com)

        import_I = sum(
            r["import"] for r in new_I.values()
        )

        new_cap = new_com.contract.capacity_limit_kW

        metrics = {X: congestion_metrics(profile, new_cap) for X, profile in
                   [("R", aggregate_R), ("I", import_I), ("C", new_C["import"])]}
        rows.append({
            "parameter": value,
            "cap_kW": new_cap[0],
            "cost_R": total_R,
            "billed_exceedance_I_kWh": sum(np.sum(r["exceedance"]) for r in new_I.values()),
            **{f"{key}_{X}": val for X, m in metrics.items() for key,val in m.items()},

            "cost_I": sum(r["cost"] for r in new_I.values()),

            "cost_C": new_C["cost"],

            "exceedance_R": np.sum(
                np.maximum(aggregate_R - new_cap, 0)
            ),

            "exceedance_I": np.sum(
                np.maximum(import_I - new_cap, 0)
            ),

            "exceedance_C": np.sum(
                np.maximum(new_C["import"] - new_cap, 0)
            ),

            "members": new_C["members"]
        })

    return rows

discount_rows = run_sweep(
    "discount",
    [0, 0.25, 0.5, 0.75, 0.9, 0.99]
)

capacity_rows = run_sweep(
    "capacity",
    [0.5, 0.75, 1, 1.25, 1.5, 2]
)

penalty_rows = run_sweep(
    "penalty",
    [0.25, 0.5, 1, 2, 5, 10, 15, 20]
)

def plot_sensitivity(rows, x, xlabel, cost_filename, exceedance_filename):
    cost_fig = go.Figure()
    exceedance_fig = go.Figure()
    for model, color in zip(["R", "I", "C"], ["#636EFA", "#EF553B", "#00A878"]):
        costs = [total_R] * len(x) if model == "R" else [r[f"cost_{model}"] for r in rows]
        cost_fig.add_scatter(
            x=x, y=costs, name=model, mode="lines" if model == "R" else "lines+markers",
            line=dict(color=color, dash="dash" if model == "R" else "solid"),
        )
        exceedance_fig.add_scatter(
            x=x, y=[r[f"exceedance_{model}"] for r in rows], name=model,
            mode="lines+markers", line_color=color,
        )
    cost_fig.update_layout(xaxis_title=xlabel, yaxis_title="Daily economic cost [DKK]")
    exceedance_fig.update_layout(xaxis_title=xlabel, yaxis_title="Daily capacity exceedance [kWh]")
    save_figure(cost_fig, cost_filename, 800, 450)
    save_figure(exceedance_fig, exceedance_filename, 800, 450)

plot_sensitivity(
    discount_rows,
    [100 * r["parameter"] for r in discount_rows],
    "Tariff discount [%]",
    "q1_discount_sensitivity_tariffs.png",
    "q1_discount_sensitivity_exceedance.png"
)

plot_sensitivity(
    capacity_rows,
    [cap[0] * r["parameter"] for r in capacity_rows],
    "Capacity limit [kW]",
    "q1_capacity_sensitivity.png",
    "q1_capacity_sensitivity_exceedance.png"
)

plot_sensitivity(
    penalty_rows,
    [r["parameter"] for r in penalty_rows],
    "Exceedance penalty [DKK/kWh]",
    "q1_penalty_sensitivity.png",
    "q1_penalty_sensitivity_exceedance.png"
)

classes = ["C1", "C2", "C3", "C4"]

flexibility = {c: [] for c in classes}

for row in capacity_rows:

    shifted = {c: 0.0 for c in classes}

    for member in com.members:

        i = member.consumer_id
        consumer_class = i.split("_")[0]

        difference = (
            row["members"][i]["load"]
            - member.reference_load
        )

        increase = np.sum(np.maximum(difference, 0))
        decrease = np.sum(np.maximum(-difference, 0))

        shifted[consumer_class] += min(increase, decrease)

    for c in classes:

        flexibility[c].append(shifted[c])


fig = go.Figure()

capacity_values = [
    cap[0] * r["parameter"]
    for r in capacity_rows
]

colors = dict(zip(classes, ["#636EFA", "#EF553B", "#00A878", "#AB63FA"]))
for c in classes:
    fig.add_scatter(x=capacity_values, y=flexibility[c], mode="lines+markers",
                    name=c, line_color=colors[c])
fig.update_xaxes(title_text="Capacity limit [kW]")
fig.update_yaxes(title_text="Daily energy shifted [kWh]")
save_figure(fig, "q1_flexibility.png", 800, 450)
save_figure(fig, "q1_energy_shifted.png", 800, 450)


# Hourly load redistribution by class
hourly_deviation = {
    c: np.zeros(24)
    for c in classes
}

for member in com.members:

    i = member.consumer_id
    consumer_class = i.split("_")[0]

    hourly_deviation[consumer_class] += (
        result_C["members"][i]["load"]
        - member.reference_load
    )

fig = go.Figure()
for c in classes:
    fig.add_scatter(x=T, y=hourly_deviation[c], mode="lines", name=c, line_color=colors[c])
fig.add_hline(y=0, line_color="black", line_width=1)
fig.update_xaxes(title_text="Hour")
fig.update_yaxes(title_text="Net load deviation [kW]")
save_figure(fig, "q1_hourly_load_deviation.png", 800, 450)

# Export report tables and run validation on the same base-case solves.
export_base(tables_folder,com,results_R,results_I,result_C,
            breakdown_R,breakdown_I,breakdown_C)
for name,rows in [("discount",discount_rows),("capacity",capacity_rows),("penalty",penalty_rows)]:
    export_sweep(tables_folder,name,rows)
write_rows(tables_folder,"flexibility_capacity.csv",[
    {"capacity_kW":k,**{c:flexibility[c][j] for c in classes}}
    for j,k in enumerate(capacity_values)])

fig = go.Figure()
for X,schedules in [("R",results_R),("I",results_I),("C",result_C["members"])]:
    by_class=flexibility_analysis(com,schedules)
    fig.add_bar(x=classes,y=[by_class[c] for c in classes],name=X)
fig.update_layout(barmode="group",xaxis_title="Consumer class",yaxis_title="Daily energy shifted [kWh]")
save_figure(fig,"q1_flexibility_base.png",800,450)

fig=make_subplots(rows=2,cols=1,shared_xaxes=True,
                   subplot_titles=("Hourly price and tariffs","Reference load and PV availability"))
fig.add_scatter(x=T,y=com.energy_price,name="Day-ahead price",row=1,col=1)
fig.add_scatter(x=T,y=com.energy_price+a,name="Discounted import price",row=1,col=1)
fig.add_scatter(x=T,y=com.energy_price-b,name="Discounted export price",row=1,col=1)
fig.add_scatter(x=T,y=com.members[0].reference_load,name="Reference load per member",row=2,col=1)
pv_member=next(m for m in com.members if m.has_pv)
fig.add_scatter(x=T,y=pv_member.pv_available,name="Available PV per system",row=2,col=1)
fig.update_yaxes(title_text="DKK/kWh",row=1,col=1)
fig.update_yaxes(title_text="kW",row=2,col=1)
fig.update_xaxes(title_text="Hour",dtick=2,row=2,col=1)
save_figure(fig,"q1_input_profiles.png",900,650)

# Refined break-even sweeps used in the report.
refined=[
    ("discount","C",run_sweep("discount",[k/1000000 for k in range(483800,483811)])),
    ("capacity","C",run_sweep("capacity",[k/100 for k in range(75,101)])),
    ("capacity","I",run_sweep("capacity",[k/100 for k in range(125,151)])),
    ("penalty","I",run_sweep("penalty",[k/100 for k in range(100,201,5)])),
]
for name,X,rows in refined:
    export_sweep(tables_folder,f"refined_{name}_{X}",rows)
export_break_even(tables_folder,refined,total_R,cap[0])
print(f"All Q1 figures saved to: {folder}")
print(f"All Q1 tables saved to: {tables_folder}")

