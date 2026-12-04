# 46750 - Assignment 2: An Energy Community as a Flexibility Provider


Starter package for **Group Assignment 2** of *46750 - Optimization in Modern Power Systems* (DTU).
It contains the input data of every question (in `data/`), the Assignment 1 data loader extended to a
community and the scenario-generation module of Question 3 (in `src/`), and the instructions below.
The assignment text (*Assignment 2 - Instructions* in DTU Learn) is the reference for the questions; this
README documents the data and the code conventions.

**Getting your own copy.** Download the package from DTU Learn (or use the template repository, if one is
announced, with **Use this template -> Create a new repository**). Using the Python code is recommended but
not required; the input data in `data/` must be used as provided, and the scenarios of Question 3
must be drawn with the rules of the uncertainty file (the module in `src/` implements them exactly).

**Submitting your code.** As in Assignment 1: attach your complete project code as a single `.zip` to your
submission in DTU Learn, or give the link to your group's repository on the front page of your report
(accessible to the graders, not modified after the deadline). The README must let the graders reproduce
every number and figure of the report with one command per experiment; the scenarios you generate and any
data you add are part of the code deliverable and must be documented here.

## 1. Setup

### 1.1 Python environment

Use one of the two options (both install the same packages).

**Option A - pip and venv**
```bash
python -m venv venv
source venv/bin/activate            # macOS / Linux
# venv\Scripts\activate.bat         # Windows cmd
# venv\Scripts\Activate.ps1         # Windows PowerShell
pip install -r requirements.txt
```

**Option B - conda**
```bash
conda env create -f environment.yaml
conda activate 46750-a2
```

### 1.2 Gurobi licence

The code uses [Gurobi](https://www.gurobi.com) through the `gurobipy` package. **The restricted licence
shipped with the package (2000 variables/constraints) is not large enough for Questions 2 and 3** - sixteen
members' KKT systems with binaries, replicated per scenario. Request the
free [academic licence](https://www.gurobi.com/academia/academic-program-and-licenses/) with your DTU
e-mail and activate it with `grbgetkey <your-key>` (on the DTU network or VPN) before you start. Every member's
problem is a linear program, so the single-level reformulations of Questions 2-3 are mixed-integer linear programs (KKT
conditions, big-M or SOS1 complementarity, strong-duality linearization of the payments); use a time limit and a MIP gap.

### 1.3 Check that everything works
```bash
python main.py                  # loads the base case (16 members, day d1) and prints a summary
python main.py --members        # ... plus the Assignment 1 summary of every member
python main.py --demo           # ... plus the scenario-generation demonstration (Question 3)
```

## 2. Repository structure

```
main.py                        Entry point: load a community -> summarize (extend with one function per experiment)
src/
  data_loader.py               load_community("base", day="d1") -> CommunityData:
                                 .members     one Assignment 1 InputData per member (same attribute names as in Assignment 1)
                                 .contract    ContractData: cap, penalty, discount, individual caps and shares of model I
  scenario_generation.py       Question 3: independent preference scenarios per member, merged into joint scenarios (numpy only)
data/
  appliance_params.json        SHARED catalogue (Assignment 1 format): the loads FL_L1-FL_L4 (linear disutility 0.25-2.0 DKK/kWh), PV_01_S, BAT_01_S
  bus_params.json              SHARED connection point: day-1 prices and the grid tariffs (unchanged from Assignment 1)
  weekly_profiles.json         Seven days d1-d7 of prices, PV availability ratios and reference load factors
  params_community_base.json   The base-case community (16 members: 4 slopes x 4 asset classes) - the Assignment 1 case-file format (the only community shipped)
  dso_contract_params.json     The capacity limitation contract and the individual contracts of the benchmark model I
  preference_uncertainty_params.json   Question 3: uncertainty about the members' preference parameters
  community_base_case.png/.svg, setup_R.png/.svg, setup_I.png/.svg   Figures 1-3 of the assignment (reference, individual contracts, community contract; schematic)
  fig_q3_scenarios.png/.svg    Figure 4 of the assignment (how the scenarios of Question 3 are generated)
results/                       Experiment outputs, including saved numerical results and figures
requirements.txt, environment.yaml, .gitignore
```

The original starter package did not ship model code. The implemented models and experiment commands are documented in Sections 6–9. The Assignment 1 code base - the `FlexibleConsumerModel` built on `InputData`,
your scenario helpers and your plotting - is the natural starting point: every member of the community
*is* an Assignment 1 consumer, loaded into the same `InputData` class (Section 4). Build the community
models of the assignment (R, I, C, DP, ...) as one parametrized class with switches rather than as copies,
and the variations of the base case (Section 4.3) as named configurations.

## 3. How to use the code

**From a notebook or your own script** (run from the repository root):
```python
from src.data_loader import load_community
from src import scenario_generation as sg

com = load_community("base")                       # day d1
print(com.summary())
for m in com.members:                              # Assignment 1 InputData objects
    print(m.consumer_id, m.archetype, m.linear_disutility, m.min_daily_energy_kWh, m.pv_max_kW, m.battery_capacity_kWh)

cap   = com.contract.capacity_limit_kW             # 24 values, kW, at the connection point
beta  = com.contract.tariff_discount_ratio         # 0.75 in the base case
alpha = com.contract.penalty_DKK_per_kWh           # 10 in the base case
cap_i = com.contract.individual_capacity_limit_kW  # {consumer_id: 24 values}  (benchmark model I)

com_d4 = load_community("base", day="d4")          # another day of the week (prices, PV, reference profiles and cap)
com_nb = load_community("base")                    # a member-mix variation, built in code (Section 4.3): no batteries
for m in com_nb.members:
    for k in [k for k in vars(m) if k.startswith("battery_")]:
        setattr(m, k, None)

# Question 3: five joint scenarios with the members' reference profiles uncertain (the daily minimum follows); cL at its base value
app, par = com.raw["appliance_params"], com.raw["params"]
rules3 = sg.load_json("preference_uncertainty_params.json")
scenarios = sg.draw_preference_scenarios(app, par, rules3, n=5, seed=1)                  # quantities=("profile",) by default
# ... or tune the hyper-parameters per quantity and per member, draw, and merge yourself:
spec = sg.rules_to_spec(rules3, [c["consumer_id"] for c in par["consumers"]])
sg.set_rule(spec, "profile", None, n_scenarios=10, lo=0.9, hi=1.1, mean=1.0, kappa=4.0)  # all members
sg.set_rule(spec, "cL", "C4", n_scenarios=10, lo=0.6, hi=1.4, mean=1.0, kappa=2.0)       # one member; cL uncertain as a variation
scaling = sg.draw_scaling_scenarios(spec, seed=1)                 # {quantity: {consumer_id: array of theta}}
joint = sg.merge_scenarios(app, par, scaling, mode="aligned")     # joint scenarios with .index, .theta, .members

```

**Conventions.** The hourly resolution makes kW and kWh/h numerically interchangeable, as in Assignment 1.
`InputData` carries the *full* tariffs of `bus_params.json`; the discount of the contract is in
`ContractData.tariff_discount_ratio` and applies to the metered flows of the community (model C) or of the
member (model I) as the assignment defines them. The notation of the assignment follows Assignment 1
(price p_t, tariffs tau_imp / tau_exp, member variables q_imp, q_exp, l, g, battery p_ch, p_dis, s) with a
member index; the community's import and export at the connection point are P_imp_t and P_exp_t, the cap
is P_DSO_t (`capacity_limit_kW`).

## 4. Input data

All input data lives in `data/`, in the conventions of Assignment 1: every field name carries its unit
(`_kW`, `_kWh`, `_KWh_per_hour`, `_DKK_per_kWh`, `_DKK_per_kWh2`), ratios and capacity factors are
dimensionless fractions of the corresponding maximum, every time series is a list of 24 hourly values (hour 0
to 23), `null` means "not applicable", and a community file composes its members from the shared catalogue by
appliance ID. Section 4.1 describes how the members are built; Section 4.2 gives the structure of every file; Section 4.3 says how to build variations of the base case.

### 4.1 The members and the base case

**The members.** Every member is one Assignment 1 consumer with **one load model and an asset mix**:

* *Load* - the structure of the Assignment 1 load (Question 2), with the same parameters for every member except the slope of
  the disutility: a preferred hourly profile `reference_load[t]` = `max_load_KWh_per_hour` x `reference_load_capacity_factor[t]`
  (`max_load_KWh_per_hour` = 3 kWh/h is the connection capacity; 16.2 kWh/day on `d1`); a **maximum hourly deviation**
  `max_hourly_deviation_kWh` = 1 kWh from the reference, so that the hourly bounds are `load_lower_kWh[t]` = max(0, reference - 1)
  and `load_upper_kWh[t]` = min(3, reference + 1) (the loader computes them); a **linear** disutility c_L (DKK/kWh) on the
  absolute hourly deviation from the reference; and a minimum daily
  energy **equal to the daily reference energy**, E_min = sum_t reference_load[t] (16.2 kWh on `d1`; `min_total_energy_rule`
  in the catalogue, and the loader sets the value from the profile of the day loaded). Four slopes exist in the catalogue
  and every member has one of them:

  | Load | c_L (DKK/kWh) | Behaviour against the day's price spread (0.85-2.50 DKK/kWh) |
  |---|---|---|
  | `FL_L1` | 0.25 | shifts on the day-ahead prices alone |
  | `FL_L2` | 0.5 | shifts on the larger price differences of the day |
  | `FL_L3` | 1.0 | shifts only when the cap rent adds to the price difference |
  | `FL_L4` | 2.0 | keeps its profile and pays |

  The daily minimum fixes how much a member uses over the day; the slope fixes when; the deviation limit fixes how much can
  move in one hour, so that the stiffer classes are called only in the most congested hours. With a linear disutility a member keeps
  its reference in an hour as long as the price differs from its internal value of a kWh of daily need (the multiplier of
  the daily minimum) by less than c_L, and otherwise moves the hour's load to a bound; at a price exactly c_L away it is
  indifferent (its problem is a linear program). `InputData.slope_class` returns 1-4 (1 = most flexible).
* *Assets* - with or without a PV system (`PV_01_S`: 3 kW, the day's availability profile, marginal cost 1.41 DKK/kWh;
  `has_pv`) and with or without a battery (`BAT_01_S`: 2 kWh, 0.75 kW charge/discharge, efficiencies 0.95, initial state of
  charge 50 %, end-of-day treatment your choice; `has_battery`). `InputData.archetype` combines slope class and assets:
  `"L1+PV+BAT"`, `"L3+PV"`, `"L4"` (no assets), ...

**Base case** (`params_community_base.json`, day `d1`): 16 small members, one per combination of a slope and an asset class;
the ID carries the slope index and the assets (`C3_PV` = `FL_L3` with a PV system and no battery):

| Load (slope) | no asset | PV | battery | PV and battery |
|---|---|---|---|---|
| `FL_L1` (0.25) | `C1` | `C1_PV` | `C1_B` | `C1_PVB` |
| `FL_L2` (0.5) | `C2` | `C2_PV` | `C2_B` | `C2_PVB` |
| `FL_L3` (1.0) | `C3` | `C3_PV` | `C3_B` | `C3_PVB` |
| `FL_L4` (2.0) | `C4` | `C4_PV` | `C4_B` | `C4_PVB` |

48 kW of connected load, 24 kW of PV (8 systems), 8 batteries. The eight members without PV import their whole daily energy
(16.2 kWh on `d1`) and are what makes the exchange inside the community non-trivial; the low-slope members and the batteries
are where the community's flexibility comes from. `load_community("base")` returns the members in the order of the table, row by row.

Only this community is shipped. Variations of the member mix are built in code, or as your own community file (Section 4.3).

### 4.2 File structures

#### `appliance_params.json` - the shared catalogue (Assignment 1 format)

| Key | Type | Content |
|---|---|---|
| `description` | str | what the catalogue holds |
| `DERs[]` | list | `DER_id` (`PV_01_S`), `DER_type` (`"PV"`), `max_power_kW` (3.0), `marginal_cost_DKK_per_kWh` (1.41), `hourly_profile_ratio[24]` (day `d1`), `hourly_profile_ratio_next_day[24]` (day `d2`) |
| `loads[]` | list | `load_id` (`FL_L1`-`FL_L4`), `load_type`, `consumption_utility_DKK_per_kWh` (`null`), `linear_disutility_DKK_per_kWh` (0.25 / 0.5 / 1.0 / 2.0), `quadratic_disutility_DKK_per_kWh2` (`null`), `min_total_energy_per_day_kWh` (16.17 = the daily reference energy of `d1`), `min_total_energy_rule` (the daily minimum equals the daily reference energy; the loader sets it per day), `max_load_KWh_per_hour` (3.0), `min_load_KWh_per_hour` (0.0), `max_hourly_deviation_kWh` (1.0), `hourly_bounds_rule` (text), `reference_load_capacity_factor[24]` (day `d1`), `reference_hourly_profile_ratio_next_day[24]` (day `d2`) |
| `storages[]` | list | `storage_id` (`BAT_01_S`), `storage_type`, `storage_capacity_kWh` (2.0), `max_charging_power_kW` / `max_discharging_power_kW` (0.75), `charging_efficiency` / `discharging_efficiency` (0.95), `initial_state_of_charge_ratio` (0.5) |

The profiles in the catalogue are those of day `d1`; the loader replaces them by the profiles of the day you ask for.

#### `bus_params.json` - the connection point (unchanged from Assignment 1)

A list with one bus: `bus_id` (`"Bus1"`), `import_tariff_DKK_per_kWh` (0.5), `export_tariff_DKK_per_kWh` (0.4),
`max_import_kW` / `max_export_kW` (`null`: the cap of the contract, not a physical limit, bounds the import),
`energy_price_DKK_per_kWh[24]` (day `d1`), `energy_price_next_day_DKK_per_kWh[24]` (day `d2`).

#### `weekly_profiles.json` - one week of daily profiles

| Key | Type | Content |
|---|---|---|
| `description`, `base_day` | str | `base_day` is `"d1"` |
| `days.<d>` for `d1` ... `d7` | dict | `name` (the day's story), `energy_price_DKK_per_kWh[24]`, `pv_hourly_profile_ratio[24]` (common to every PV system), `reference_load_capacity_factor[24]` (common to the four loads; the reference load is this factor x `max_load_KWh_per_hour`) |

`d1` and `d2` are the two days of Assignment 1; `d3`-`d7` are constructed from them. `load_community(..., day="d3")`
writes a day's profiles into the Assignment 1 fields; `scenario_generation.day_data` does the same on the raw
dictionaries, for your own loader. The "next day" of `d7` is `d1`.

#### `params_community_<name>.json` - a community (Assignment 1 case-file format)

| Key | Type | Content |
|---|---|---|
| `community_id`, `description` | str | |
| `consumers[]` | list of 16 | `consumer_id` (`C<k>`, `C<k>_PV`, `C<k>_B`, `C<k>_PVB`, k = 1..4), `connection_bus` (`"Bus1"` for every member: they share the meter), `list_appliances` (IDs from the catalogue: optionally `PV_01_S`, exactly one load `FL_L<k>`, optionally `BAT_01_S`) |
| `hyperparameters` | `null` | |

One file is shipped (`base`, Section 4.1). You may add your own `params_community_<name>.json` in the same format and load it with `load_community("<name>")`.

#### `dso_contract_params.json` - the capacity limitation contract

| Key | Type | Content |
|---|---|---|
| `contract_id`, `description`, `connection_point_bus` | str | |
| `tariff_discount_ratio` | float | beta = 0.75: the contract holder pays (1 - beta) x the tariffs of `bus_params.json` on its metered import and export |
| `penalty_DKK_per_kWh` | float | alpha = 10: per kWh imported above the cap in an hour |
| `capacity_limit_kW[24]` | list | the base cap: day `d1`, constant over the hours (9.4 kW) |
| `capacity_limit_rule` | str | cap = f x E / 24 in every hour (a feeder capacity), E = daily import of the reference model R on the day, f the energy factor; scale the constant to vary the tightness |
| `capacity_limit_daily_energy_factor` | float | f = 1.3 |
| `capacity_limit_daily_energy_kWh` | float | f x E on `d1` |
| `export_capacity_limit_kW` | `null` | no export cap |
| `capacity_limits_by_day_kW.<d>` | list | the cap of every day `d1`-`d7` (24 equal values) |
| `reference_model_R_by_day.<d>` | dict | `daily_import_kWh`, `peak_import_kW`, `cost_DKK`, `exceedance_kWh` of the reference model R (members alone, no contract) - to check your model R |
| `individual_contracts.rule` | str | model I: cap_{i,t} = share_i x cap_t, share_i proportional to the member's net import in R on the day |
| `individual_contracts.net_import_in_R_kWh_d1` | dict | consumer_id -> kWh |
| `individual_contracts.share`, `.share_by_day.<d>` | dict | consumer_id -> share (day `d1`; every day) |
| `individual_contracts.individual_capacity_limit_kW_d1` | dict | consumer_id -> 24 values |
| `individual_contracts.alternative_split_rules` | dict | `capacity` (rule text, `max_import_capacity_kW` and `share` per member), `peak`, `energy_gross`, `hourly` (rule texts) |

The shares of the file are those of the base community; for a member-mix variant R changes, so the loader falls back on
the capacity rule (`ContractData.share_rule == "capacity"`) - recompute the net-import shares with your own model R if
you keep the base rule.

#### `preference_uncertainty_params.json` - Question 3

The reference profile of every load is uncertain (the base study), and its disutility slope can be made uncertain as a variation. Each
uncertain quantity is driven by **one scaling parameter theta** per member, drawn from a scaled Beta distribution:

    theta ~ lo + (hi - lo) x Beta(a, b),    a = kappa (mean - lo) / (hi - lo),    b = kappa - a

- `lo`, `hi`: hard bounds, never violated (no clipping);
- `mean`: where the scenarios are centred (1 = the base case; another value shifts them);
- `kappa`: concentration, i.e. how uncertain: Var theta = (hi - lo)^2 mu (1 - mu) / (kappa + 1) with mu = (mean - lo)/(hi - lo);
  kappa -> infinity is deterministic, kappa = 2 with the mean at the midpoint is Uniform(lo, hi), kappa < 2 is U-shaped.
  The code computes a and b (`BetaRule.ab`); check them when you tune - a or b below 1 piles density at a bound;
- `n_scenarios`: 1 means the quantity is not uncertain in the experiment (its single scenario is the base value, theta = 1).

| Key | Quantity | Rule | Defaults (base = Uniform) |
|---|---|---|---|
| `quantities.profile` | `reference_load_capacity_factor` rho_t | rho_t ^ theta, one theta per member for all hours (keeps 0 and 1 fixed, stays in [0, 1]); the daily minimum follows: `min_total_energy_per_day_kWh` = max_load x sum_t rho_t^theta in every scenario | 5 scenarios, [0.8, 1.2], mean 1, kappa 2 |
| `quantities.cL` | `linear_disutility_DKK_per_kWh` | value x theta (a variation: not uncertain in the base study) | 1 scenario; when uncertain [0.6, 1.4], mean 1, kappa 2 |
| `daily_minimum_rule` | the rule above, in words | | |
| `per_consumer` | overrides `{quantity: {consumer_id: {...}}}` of any hyper-parameter | | empty |
| `merging` | how independent draws become joint scenarios: joint scenario s takes scenario s of every uncertain (quantity, member) pair (`aligned`; the code also offers `random` and `product`) | | `aligned` |
| `scenarios` | in-sample sizes to study, out-of-sample size, seed policy | | 5 and 10, 100 |

Code (`src/scenario_generation.py`): `rules_to_spec(rules, consumer_ids)` -> `{quantity: {consumer_id: BetaRule}}`;
`set_rule(spec, quantity, consumer_id or None, **hyper-parameters)`; `draw_scaling_scenarios(spec, seed)` -> independent
scenarios of theta per quantity and per member (each pair has its own random stream, so changing one pair's `n_scenarios`
does not change the others' draws); `merge_scenarios(app, community, scaling, mode="aligned")` -> joint scenarios,
each with `index[(quantity, consumer_id)]` (which independent scenario it took), `theta[quantity][consumer_id]` and
`members[consumer_id] -> {appliance_id: scaled appliance dict}`; `draw_preference_scenarios(app, community, rules, n, seed,
quantities)` does the three steps in one call with the file's hyper-parameters; `expected_preference_scenario` is the
baseline (theta = 1 everywhere).

#### Figures

`community_base_case.png/.svg`, `setup_R.png/.svg`, `setup_I.png/.svg`: Figures 1-3 of the assignment (schematic); `fig_q3_scenarios` (.png/.svg): Figure 4, the scenario generation of Question 3.

### 4.3 Variations of the base case

Every sensitivity analysis is a variation of the base case, built *in code* from the loaded objects. The data files are
never edited, so that base-case results are on the data as provided and comparable across groups. Table 11 of the
assignment gives the same list with the rules that keep a variation consistent.

| Dimension | What to change | Rules |
|---|---|---|
| a) Member mix | After `load_community("base")`, edit `com.members`: drop or duplicate `InputData` objects (new `consumer_id` for a copy); change the load slope `linear_disutility` (0.25 to 2.0); remove a PV system (`pv_max_kW = 0`, `pv_available` zero) or a battery (`battery_*` = `None`), or add them with the catalogue values. Or write your own `params_community_<name>.json` (Section 4.2) and load it by name. | One connection point. Recompute the reference import `E^R`, the cap (`f x E^R`, same profile shape) and the shares `kappa_i` from your own model R for the new mix: the loader's shares for a non-base community (`share_rule = "capacity"`) are a placeholder. Name the mix and state what changed. Not required by any question. |
| b) Daily conditions | `load_community("base", day="d3")`, `d1`-`d7`: prices, PV availability, reference profiles and daily minimum, and the cap of that day, all together. | Never combine the prices of one day with the PV or the cap of another. `d1` and `d2` are the Assignment 1 days. |
| c) Contract | `com.contract.tariff_discount_ratio` (beta), `.penalty_DKK_per_kWh` (alpha), `.export_capacity_limit_kW`. Cap tightness: multiply `.capacity_limit_kW` by `f'/1.3`; a time-varying cap profile is a variation of your own. Split rule of the individual contracts: recompute `.share` from your model R with another rule of `dso_contract_params.json / individual_contracts / alternative_split_rules` (peak, gross energy, hourly, capacity) and `.individual_capacity_limit_kW = kappa_i x cap`. | Shares sum to one. Compare I and C under the same contract. Name the benchmark by its split rule. |
| d) Members' parameters | On each `InputData`: `linear_disutility` (one factor for all members keeps the ordering of the slopes); `max_hourly_deviation_kWh` (recompute `load_lower_kWh` / `load_upper_kWh`); `min_daily_energy_kWh` as a ratio of `reference_load.sum()`; `pv_max_kW` (rescale `pv_available`); `battery_capacity_kWh` (scale `battery_max_charge_kW` / `battery_max_discharge_kW` with it). | Keep `reference_load <= load_max_kWh`. A daily minimum above the reference energy forces consumption beyond the preferred profile: say so if intended. Change the same parameter for all members unless heterogeneity is the point. |
| e) Model variations | Switches of your model class (battery end-of-day; cap as hard constraint or penalty; Question 2 objective, requirements, hard or soft, price bound and regularization; Question 3 cap treatment, requirements per scenario or in expectation, risk measure). | One switch at a time, on the same data. Name the variant with a superscript. |
| f) Uncertainty, Question 3 | `sg.set_rule(spec, quantity, consumer_id, n_scenarios=..., lo=..., hi=..., mean=..., kappa=...)` for `"profile"` (the base study) or `"cL"` (the disutility slope uncertain instead, or as well); in-sample `N`, out-of-sample size, seeds. | Same out-of-sample set and common random numbers across the models compared. Seeds reported. |

Write each variation as a small function that returns a modified copy (`with_discount(com, 0.25)`, `without_batteries(com)`),
so that every variant is reproducible from a name and a value, and run your model class over the variants as named
configurations with outputs saved under `results/`. If you add appliances, communities or scenarios, follow the same
file structures and document them here (file, fields, units, seeds).

## 5. What is expected of your code

As in Assignment 1: keep data loading, model building, solving and plotting separate; document every function you add
(a short docstring with inputs, outputs and units); make each experiment of the report runnable with a single command
and save its outputs under `results/`; fix and report the seeds of every scenario set; and commit regularly with
meaningful messages - the git history is also a record of everyone's contribution. The graders should be able to open
the code, follow this README, and reproduce every number and figure of the report.

## 6. Question 3 - stochastic pricing (risk-neutral part)
 
### 6.1 Files
 
| File | What it does |
|---|---|
| `src/member_model.py` | One member's LP at given import/export prices (`add_member` writes its feasible set into a Gurobi model). `solve_alone` = model R, `solve_individual_contract` = model I (outside options of the IR constraint), `solve_at_internal_price` = best response to posted prices. The battery ends the day at its initial charge, as in Q1. Same costs as `q1_model.py` for R and I, member by member. |
| `src/q3_scenarios.py` | Scenario sets drawn with the provided `scenario_generation.py` (rules of the uncertainty file, unchanged), saved with their seeds under `results/q3/scenarios/`; `first_n` gives the nested in-sample subsets; `expected_scenario` is the deterministic baseline (theta = 1); `members_for_scenario` rebuilds the members as a scenario sees them; `check_scenarios` runs the scenario checks. |
| `src/pricing.py` | `PricingModel`: the deterministic baseline DP **and** the stochastic models in one class. DP = the expected scenario; SDP^E = N in-sample scenarios with one price vector and scenario-indexed lower levels, meter variables and payments. Lower levels by KKT + big-M, payments linearised by strong duality, exact metering (binaries) when budget balance is imposed. Switches: `require_bb`, `require_ir`, `outside` (I or R), `mode` (`expectation` = SDP^E, or `every_scenario`), `soft_ir`, `start_x`. With `start_x`, a **complete MIP start** is built (members' responses, duals and binaries at the start prices, then the prices adjusted with the binaries fixed). `validate()` re-solves every member at the posted prices. |
| `src/q3_evaluation.py` | Evaluation protocol: prices fixed, every member re-optimised in every scenario, ties broken optimistically in two steps (each member's optimal cost V_i, then one community LP over the schedules within V_i + delta), community settled: DSO cost (energy, tariffs, penalty), payments, budget surplus, welfare, IR gain against I or R. |
| `src/q3_figures.py` | Figures and statistics from the saved results (no solver needed): convergence with N, out-of-sample cost and budget distributions, paired VSS test, IR by member, model size and solve time. |
| `q3_run.py` | One command per experiment (below). |
 
### 6.2 Scenarios and seeds
 
Day d1, uncertain quantity: the reference profile (rho_t^theta, one theta per member), theta ~ scaled Beta on [0.8, 1.2],
mean 1, kappa 2 (uniform), aligned merging; disutility slope not uncertain. In-sample: seed 1, 50 joint scenarios, the first N
used (nested sets, N = 1, 2, 3, 5, 10). Out-of-sample: seed 1001, 100 joint scenarios, common to every model.
Files: `results/q3/scenarios/base_d1_in_sample.json`, `base_d1_out_of_sample.json`; checks in `checks.json`.
 
### 6.3 Reproducing the results
 
Settings of the reported runs: variant `bb_ir` (budget balance and IR against I, both in expectation), MIP gap 0.5 %.
`results/` is git-ignored, but `results/q3/` is committed (`git add -f`) since the scenarios are part of the deliverable.
 
```bash
python q3_run.py scenarios                      # draw and save the scenario sets (seeds 1 and 1001)
python q3_run.py check                          # scenario checks: theta bounds and mean, daily minimum, indices
python q3_run.py dp --variant cap --mip-gap 1e-4    # validation: 372.162 = model C (Q1) = DP^cap (Q2)
python q3_run.py dp --variant bb  --mip-gap 1e-4    # validation: 372.199 = DP^BB (Q2)
python q3_run.py dp --variant bb_ir                 # deterministic baseline used in the comparison: 373.80 (gap 0.4 %; Q2 model: 373.782 at gap 0.01 %)
python q3_run.py sdp --variant bb_ir --n 5  --time-limit 1800    # SDP^E(5)   (~15 min)
python q3_run.py sdp --variant bb_ir --n 10 --time-limit 3600    # SDP^E(10)  (time limit, gap 0.6 %)
python q3_run.py nstudy  --variant bb_ir --ns 1,2,3,5,10 --time-limit 900 --reuse   # study over N
python q3_run.py compare --variant bb_ir --ns 5,10 --reuse                          # DP vs SDP^E, in/out of sample
python -m src.q3_figures                        # figures and tables -> results/q3/figures/
```
 
Outputs: `results/q3/prices/*.json` (prices, objective, best bound, gap, solve time, size, validation),
`results/q3/compare/bb_ir/` (comparison table, out-of-sample distributions, IR by member),
`results/q3/nstudy/bb_ir/nstudy.csv`, `results/q3/figures/`. `--reuse` loads saved prices instead of re-solving;
`python q3_run.py evaluate --prices <file.json>` evaluates any price vector `{"x": [24 values]}` with the same protocol.
## 7. Question 3 - risk management (risk-aware stochastic pricing)

### 7.1 Models

The risk-aware models are switches of the same `PricingModel` (`src/pricing.py`), solved on the same scenario sets as
section 6 and warm-started from SDP^E(N) (each value of a sweep starts from the previous, less protective, solution).
Z_s = community cost in scenario s (DSO cost + disutility + PV cost); V_s = DKK missing in scenario s (members' losses
against their outside option + the manager's deficit); a scenario is *violated* when V_s > 0.

| Model | Family (`--family`) | Switch | What it protects against | Parameter |
|---|---|---|---|---|
| SDP^E (base) | - | `mode="expectation"` | - (budget balance and IR in expectation) | - |
| SDP^CVaR | `cvar` | `risk_weight=w` | the tail of the cost: (1-w) E[Z] + w CVaR_0.9[Z] | w |
| SDP^pen | `pen` | `mode="penalty"` | E[Z] + rho E[V]: soft protection, always feasible | rho |
| SDP^CC | `cc` | `mode="chance"` | no deficit and IR in >= 1-eps of the scenarios (joint, indicator constraints) | eps |
| SDP^CC,IR | `cc_ir` | `mode="chance", cc_targets="ir"` | IR only in >= 1-eps of the scenarios | eps |
| SDP^CVaR-c | `cvar_ir` | `mode="cvar_ir"` | CVaR_{1-eps}(V) <= delta: magnitude of the violations | delta (eps = tail share) |
| SDP^ES | `es` | `mode="every_scenario"` | budget balance and IR in every scenario (feasibility test) | - |

Limit cases (validated on a 2-member community): w = 0, eps = 1, rho = 0 and a large delta give SDP^E; eps = 0, delta = 0
and a large rho give SDP^ES; with the expected scenario only, every variant gives DP.

### 7.2 Reproducing the results

**Fast reproduction (minutes, no solver run).** The prices of every solved model are saved in `results/q3/prices/`.
Running the commands below with `--reuse` loads these prices and only re-evaluates them in and out of sample, which
reproduces every number and figure of the report exactly. Without `--reuse`, the models are re-solved: the runs stop at
their time limit, so the prices found (and the numbers) can differ slightly with the hardware. Runs that found no solution
are re-attempted even with `--reuse` (up to their time limit).

**Experiments of the report** (DTU HPC, LSF, 8 cores, Gurobi 13.0.0, in-sample seed 1, out-of-sample seed 1001):

```bash
# N = 5: one sweep per family (sensitivity study, Table and Figure q3r_sensitivity)
python q3_run.py risk --family cvar    --values 0.25,0.5,1      --n 5 --time-limit 1200 --reuse
python q3_run.py risk --family pen     --values 0.5,1,2,5,10    --n 5 --time-limit 1200 --reuse
python q3_run.py risk --family cc      --values 0.4,0.2,0       --n 5 --time-limit 1800 --mip-focus 1 --norel 300 --reuse
python q3_run.py risk --family cc_ir   --values 0.4,0.2,0       --n 5 --time-limit 2400 --mip-focus 1 --norel 600 --reuse
python q3_run.py risk --family cvar_ir --values 5,2,0 --epsilon 0.2 --n 5 --time-limit 1800 --mip-focus 1 --norel 300 --reuse
python q3_run.py risk --family es      --values 0               --n 5 --time-limit 3600 --mip-focus 1 --norel 600 --reuse
# N = 10 (rows N = 10 of the results table)
python q3_run.py risk --family pen     --values 1,2,5           --n 10 --time-limit 2400 --reuse
python q3_run.py risk --family cc_ir   --values 0.3,0.2,0.1,0   --n 10 --time-limit 3600 --mip-focus 1 --norel 600 --reuse
# recommendation: penalty alpha x uncertainty kappa (cross design around alpha = 10, kappa = 2), Table q3-grid
python q3_run.py recommend --alphas 5,10,20 --kappas 2,8,32 --n 5 --rec-models DP,SDPE,CVaR:0.5 --time-limit 900 --mip-focus 1 --norel 300 --reuse
python q3_run.py recommend --alphas 5,10,20 --kappas 2,8,32 --n 5 --rec-models DP,SDPE,CVaR:0.5,Pen:2 --time-limit 1800 --reuse
# figures and tables of the report -> results/q3/figures/q3r_*.pdf, risk_summary.csv, recommendation.csv
python -m src.q3_risk_figures --variant bb_ir --n 5 --rec-n 5
```

The second `recommend` command reuses DP, SDP^E and SDP^CVaR of the first one and solves SDP^pen only; it writes the final
`grid.csv`. `python -m src.q3_risk_figures --n 10` writes the N = 10 figures to `results/q3/figures/N10/` (not in the report).

**Outputs.** `results/q3/risk/<variant>_N<N>/sweep_<family>.csv` (one row per model: status, MIP gap, solve time, binaries,
in-sample targeted and out-of-sample achieved E[cost], CVaR90[cost], P(violation), P(deficit), P(any IR violated),
E[shortfall], penalty paid), `dist_<model>_<sample>.csv` (one row per scenario), `members_<model>.csv` (IR per member);
`results/q3/recommend/<variant>_N<N>/grid.csv`; scenario sets for kappa = 8 and 32 under
`results/q3/scenarios/kappa<k>_d1_*.json` (same seeds as the base sets). In the recommendation runs the price bound is raised
with alpha (x_t <= p_max + a + alpha + 1) so that it never cuts the useful prices.

**Running on the DTU HPC.** Each command above was submitted as one LSF job (`bsub < job.sh` with
`module load gurobipy/gurobi-13.0.0-python-3.12.16`, 8 cores, 4 GB, wall time 10 h); the job script is not needed to
reproduce the results with `--reuse`.

## 8. Question 2 - dynamic pricing

### 8.1 Files

| File | What it does |
|---|---|
| `src/models_q2.py` | `DynamicPricingModel`: optimistic single-level reformulation of the bilevel pricing problem. Member LPs are represented by KKT conditions (big-M complementarity); payments are linearised using strong duality. Switches: `require_bb`, `require_ir`, `soft_ir`, `differentiated_prices`. |
| `src/plots_q2.py` | Produces the numerical summaries and figures G1–G6 (posted prices versus duals, import versus cap, efficiency costs, member gains, heatmaps and contract sensitivity). |
| `run_q2.py` | Example script for the three mandatory steps (cap only, +BB, +BB+hard IR), followed by an illustrative soft-IR discount sweep and member cost output. |

### 8.2 Reproducing the results

Run from the repository root with a valid Gurobi licence. The base case uses day `d1`; IR is against model I.

```bash
# Core three-step protocol, illustrative discount sensitivity and member costs
python run_q2.py

# Base-case figures G1–G5 and CSV summaries (five pricing variants)
python src/plots_q2.py --day d1 --time-limit 300

# Reported cap-tightness experiment (G6): f = 1.3 is the base case
python src/plots_q2.py --day d1 --sweep f --values 1.0 1.3 1.6 2.0 --time-limit 300

# Additional discount experiment
python src/plots_q2.py --day d1 --sweep beta --values 0.0 0.2 0.4 0.6 0.8 --time-limit 300
```

Expected base-case welfare costs from the saved `results/q2/d1/summary_q2.csv`:

| Variant | Cost (DKK/day) | Achieved relative MIP gap |
|---|---:|---:|
| DP (cap only) | 372.162 | 0% |
| DP + budget balance | 372.184 | 0.00585% |
| DP + BB + hard IR | 373.782 | 0.4333% |

The target MIP gap is 1e-4 (0.01%). The saved hard-IR result is a feasible incumbent from a time-limited run, not a proof of global optimality at the target gap. Different solver versions, time limits and hardware may yield different incumbents, duals or prices. Check solver status, gap and ex-post budget and IR checks before interpreting results. The example script's soft-IR loop uses the base-case individual benchmarks; use the parameterised plotting sweep for comparisons with recomputed benchmarks at each contract setting.

Outputs from `plots_q2.py` are written to `results/q2/d1/`: G*.png/.pdf, `summary_q2.csv`, `members_q2.csv` and `sweep_<parameter>_q2.csv` for the chosen sensitivity.

## 9. Question 1 - Is the community worth forming?

### 9.1 Files and model mapping

| File | What it does |
|---|---|
| `run_q1.py` | Single entry point for all Q1 report experiments, figures, CSVs and validation. |
| `src/q1_outputs.py` | CSV exports, independent cost and constraint checks, limit case and break-even brackets. |
| `src/data_loader.py` | `load_community("base", day="d1")` loads the 16 members and the supplied contract. |
| `src/q1_model.py` | `add_appliances` implements common load, PV and battery constraints; `solve_individual(member)` solves R; `solve_individual(member, contract)` solves I; `solve_community(com)` solves C and extracts the hourly balance duals, external meter cost and individual schedules. Includes cost breakdown, flexibility and congestion metric functions. |
| `src/q1_model_sensitivity_analysis.py` | Re-evaluates I and C with one contract term varied at a time; uses a deep copy of the input data and scales aggregate and individual caps consistently. Reports cost, benefit, peak, exceedance, congested hours and refined discount/capacity/penalty break-even intervals. |
| `src/q1_settlement.py` | Calculates dual settlement payments, IR against R and I, manager surplus, balance and appliance residuals, exceedance and settlement consistency, centralized limit case, congestion metrics and flexibility by class. |
| `src/q1_figures.py` | Plotly figures for base-case costs, imports, individual benefits, hourly manager budget, internal prices, sensitivity sweeps and flexibility. |
| `src/plots_q1.py` | Supplementary Matplotlib analysis and figures F1–F8, including the member-by-member settlement CSV. Optional F9 joint discount-cap map. |

The same member appliance constraints are used by R, I and C. All Q1 models are continuous LPs solved with Gurobi; the solver must return an optimal status before extracting the primal and dual results. No input JSON files need to be modified.

### 9.2 Reproducing the base case and experiments

Run from the repository root, after completing Section 1:

```bash
python run_q1.py
```

This single command solves R/I/C, exports the base-case tables, hourly schedules, settlement, validation and three sensitivity experiments (including refined break-even brackets), and generates the report's Plotly figures. Base-case tables and figures use the same solutions. The validation checks fail explicitly if residuals exceed 1e-6. A valid academic Gurobi licence and a working Plotly/Kaleido static-image backend are required. If Kaleido requests Chrome, install a compatible browser or run `plotly_get_chrome`.

Each experiment can also be run independently. These numerical commands do not require Plotly or Kaleido:

| Command (from repository root) | Results |
|---|---|
| `python src/q1_model.py` | `base_case.csv`, `individual_costs.csv` and `flexibility_base.csv` |
| `python src/q1_model_sensitivity_analysis.py` | All three coarse sweeps, refined sweeps and `break_even.csv` |
| `python src/q1_model_sensitivity_analysis.py --experiment discount` | Discount study and refined discount bracket only |
| `python src/q1_model_sensitivity_analysis.py --experiment capacity` | Capacity study, refined brackets and capacity-flexibility table |
| `python src/q1_model_sensitivity_analysis.py --experiment penalty` | Penalty study and refined penalty bracket only |
| `python src/q1_settlement.py` | Individual settlement, budget, hourly dispatch, validation and flexibility CSVs |
| `python src/q1_figures.py` | All report figures and their source tables (equivalent to `python run_q1.py`) |

The plotting and sensitivity scripts call the same sweep functions. All numerical CSVs are written to `results/q1/tables/`. A failed validation raises an error, and the validation CSV records the individual residuals. The supplementary Matplotlib analysis by another group member can be run with `python src/plots_q1.py --day d1 --no-sweeps`; it is not required for the Plotly report figures. `q1_outputs.py` and `data_loader.py` are imported helper modules rather than separate report experiments.

### 9.3 Settings and expected results

The base case is day `d1`, with 24 one-hour periods, 16 members, discount 0.75, penalty 10 DKK/kWh and aggregate cap 9.39 kW. The terminal battery SOC equals its initial SOC (1 kWh for battery owners). The cap is soft; the exceedance penalty replaces the discounted import tariff above the cap.

| Model | Daily economic cost (DKK) | Peak import (kW) | Total aggregate exceedance (kWh) | Congested hours |
|---|---:|---:|---:|---:|
| R | 398.24 | 27.60 | 66.30 | 9 |
| I | 480.13 | 11.08 | 4.29 | 3 |
| C | 372.16 | 9.39 | 0 | 0 |

Congested hours use a tolerance of 1e-4 kW; appliance validation uses 1e-6. R is evaluated against the cap for comparison, not constrained by it. The individual billed exceedance and aggregate exceedance are distinct. LP degeneracy may produce alternative dispatch or dual solutions at the same optimal objective; compare figures and their corresponding numerical results from the same run.

| Experiment | Values varied (all other parameters at base case) |
|---|---|
| Discount | 0, 0.25, 0.5, 0.75, 0.9, 0.99 |
| Aggregate and individual cap multiplier relative to base | 0.5, 0.75, 1, 1.25, 1.5, 2 |
| Penalty (DKK/kWh) | 0.25, 0.5, 1, 2, 5, 10, 15, 20 |
| Refined break-even sweeps | Discount near 0.483803; C cap 0.75–1.00 and I cap 1.25–1.50 times the base cap, step 0.01; I penalty 1–2, step 0.05 |

Expected settlement: net receipts 342.77 DKK/day, external meter cost 179.00, manager surplus 163.77; IR against R: 3/16, I: 8/16, both: 3/16. The centralized limit case with no cap, full tariffs and separate member metering reproduces R at 398.241694 DKK/day.

### 9.4 Figure and table outputs

The Plotly script writes PNG files in `results/q1/figures/`:

| Result | Generated filename |
|---|---|
| Aggregate imports | `q1_import_profiles.png` |
| Cost composition | `q1_cost_breakdown.png` |
| Member economic benefits | `q1_individual_benefits.png` |
| Benefits and hourly manager budget | `03_individual_benefits_budget.png`, `q1_individual_benefits_budget.png` |
| Hourly internal prices | `q1_internal_prices.png` |
| Discount cost / exceedance | `q1_discount_sensitivity_tariffs.png`, `q1_discount_sensitivity_exceedance.png` |
| Capacity cost / exceedance | `q1_capacity_sensitivity.png`, `q1_capacity_sensitivity_exceedance.png` |
| Penalty cost / exceedance | `q1_penalty_sensitivity.png`, `q1_penalty_sensitivity_exceedance.png` |
| Flexibility by class and cap | `q1_flexibility.png`, `q1_energy_shifted.png` |
| Hourly signed class load deviations | `q1_hourly_load_deviation.png` |

The complete run additionally writes `q1_flexibility_base.png` and `q1_input_profiles.png`. Numerical tables are saved to `results/q1/tables/`: `base_case.csv`, `individual_costs.csv`, `member_dispatch.csv`, `settlement.csv`, `settlement_by_asset.csv`, `manager_budget.csv`, `hourly_profiles.csv`, `flexibility_base.csv`, `hourly_flexibility.csv`, `flexibility_capacity.csv`, `validation.csv`, three coarse sweeps, four refined sweeps and `break_even.csv`. The supplementary Matplotlib script writes `results/q1/d1/settlement_C.csv` and F1–F6. Compare the newly generated report numbers and figures before submission; alternative LP optima may give different schedules and duals at equal cost.
