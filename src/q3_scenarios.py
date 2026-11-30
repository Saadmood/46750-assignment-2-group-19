"""Question 3 - scenario sets: draw, save, reload, and turn a joint scenario into the members' InputData.

Wraps the provided ``scenario_generation`` module (used as is, so the rules of preference_uncertainty_params.json are
applied exactly) and adds what the assignment asks of the code deliverable:

* in-sample sets that are NESTED across N (the N study): draw N_max once and take the first N joint scenarios;
* an out-of-sample set drawn with ANOTHER seed (otherwise its first scenarios would repeat the in-sample ones, because
  every (quantity, member) pair has its own random stream spawned from the seed);
* every set saved as JSON under results/q3/scenarios/ with its seed and hyper-parameters (part of the deliverable);
* members_for_scenario: the 16 InputData of one joint scenario, built by the loader itself, so that the hourly bounds
  (reference +- 1 kWh within 0-3) and the daily minimum follow the scaled profile exactly as for the base case.

Usage
-----
>>> from src.data_loader import load_community
>>> from src import q3_scenarios as q3s
>>> com = load_community("base")
>>> sets = q3s.standard_sets(com)                 # {"in_sample": [...N_max...], "out_of_sample": [...100...]}
>>> ins10 = q3s.first_n(sets["in_sample"], 10)    # nested subset, probabilities renormalised to 1/10
>>> members = q3s.members_for_scenario(com, ins10[0])
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from src import data_loader as dl
from src import scenario_generation as sg

ROOT = Path(__file__).resolve().parents[1]
SCEN_DIR = ROOT / "results" / "q3" / "scenarios"

# Seeds of the base study (report them). Different seeds for in- and out-of-sample on purpose.
SEED_IN_SAMPLE = 1
SEED_OUT_OF_SAMPLE = 1001
N_MAX_IN_SAMPLE = 50
N_OUT_OF_SAMPLE = 100


# ------------------------------------------------------------------------------------------------ drawing
def day_catalogue(com: dl.CommunityData) -> tuple[dict, dict]:
    """Catalogue and bus dicts with the profiles of the community's day (so scenarios scale THAT day's profile)."""
    raw = com.raw
    return sg.day_data(raw["appliance_params"], raw["bus_params"], raw["weekly_profiles"], com.day)


def draw(com: dl.CommunityData, n: int, seed: int, quantities=("profile",), overrides: dict | None = None) -> list[dict]:
    """n joint scenarios (aligned merging, equiprobable) for the listed uncertain quantities.

    overrides : {quantity: {hyper-parameter: value}} applied to every member, e.g. {"profile": {"kappa": 8}}
                (the hyper-parameters of the uncertainty file are used otherwise).
    """
    app, _ = day_catalogue(com)
    par = com.raw["params"]
    rules = com.raw.get("preference_uncertainty_params") or sg.load_json("preference_uncertainty_params.json")
    spec = sg.rules_to_spec(rules, [c["consumer_id"] for c in par["consumers"]])
    for q, kw in (overrides or {}).items():
        sg.set_rule(spec, q, None, **kw)
    return sg.draw_preference_scenarios(app, par, rules, n=n, seed=seed, quantities=quantities, spec=spec)


def first_n(scenarios: list[dict], n: int) -> list[dict]:
    """The first n joint scenarios of a set, with equal probabilities 1/n (nested sets for the N study)."""
    if n > len(scenarios):
        raise ValueError(f"only {len(scenarios)} scenarios available, asked for {n}")
    out = copy.deepcopy(scenarios[:n])
    for s in out:
        s["probability"] = 1.0 / n
    return out


def expected_scenario(com: dl.CommunityData) -> dict:
    """The deterministic baseline as a 'scenario': theta = 1 for everybody (the catalogue parameters unchanged)."""
    app, _ = day_catalogue(com)
    par = com.raw["params"]
    return {"id": "expected", "probability": 1.0,
            "theta": {q: {c["consumer_id"]: 1.0 for c in par["consumers"]} for q in sg.QUANTITIES},
            "index": {}, "members": sg.expected_preference_scenario(app, par)}


# ------------------------------------------------------------------------------------------------ save / load
def _to_json(s: dict) -> dict:
    d = dict(s)
    d["index"] = {f"{q}|{cid}": k for (q, cid), k in s["index"].items()}
    return d


def _from_json(d: dict) -> dict:
    s = dict(d)
    s["index"] = {tuple(k.split("|", 1)): v for k, v in d["index"].items()}
    return s


def save(scenarios: list[dict], name: str, meta: dict) -> Path:
    """Write a scenario set to results/q3/scenarios/<name>.json with its metadata (seed, n, hyper-parameters)."""
    SCEN_DIR.mkdir(parents=True, exist_ok=True)
    path = SCEN_DIR / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "scenarios": [_to_json(s) for s in scenarios]}, f)
    return path


def load(name: str) -> tuple[list[dict], dict]:
    with open(SCEN_DIR / f"{name}.json", encoding="utf-8") as f:
        d = json.load(f)
    return [_from_json(s) for s in d["scenarios"]], d["meta"]


def standard_sets(com: dl.CommunityData, quantities=("profile",), overrides: dict | None = None,
                  tag: str = "base", refresh: bool = False) -> dict[str, list[dict]]:
    """The in-sample (N_MAX, nested) and out-of-sample (100) sets of one study, drawn once and cached on disk."""
    out = {}
    for kind, n, seed in (("in_sample", N_MAX_IN_SAMPLE, SEED_IN_SAMPLE), ("out_of_sample", N_OUT_OF_SAMPLE, SEED_OUT_OF_SAMPLE)):
        name = f"{tag}_{com.day}_{kind}"
        if not refresh and (SCEN_DIR / f"{name}.json").exists():
            out[kind], _ = load(name)
            continue
        scen = draw(com, n, seed, quantities, overrides)
        save(scen, name, dict(community=com.community, day=com.day, kind=kind, n=n, seed=seed,
                              quantities=list(quantities), overrides=overrides or {}, merging="aligned"))
        out[kind] = scen
    return out


# ------------------------------------------------------------------------------------------------ scenario -> members
def members_for_scenario(com: dl.CommunityData, scenario: dict) -> list[dl.InputData]:
    """The members' InputData as the scenario sees them (scaled reference profile, daily minimum and hourly bounds),
    built with the loader's own ``_member`` so that every rule is the same as for the base case."""
    _, bus = day_catalogue(com)
    week = com.raw["weekly_profiles"]
    nxt = dl.DAYS[(dl.DAYS.index(com.day) + 1) % len(dl.DAYS)]
    out = []
    for c in com.raw["params"]["consumers"]:
        apps = scenario["members"][c["consumer_id"]]
        cat = {"DERs": [a for a in apps.values() if "DER_id" in a],
               "loads": [a for a in apps.values() if "load_id" in a],
               "storages": [a for a in apps.values() if "storage_id" in a]}
        out.append(dl._member(c, cat, bus, week["days"][nxt], f"q3_{com.day}_s{scenario['id']}"))
    return out


def theta_table(scenarios: list[dict], quantity: str = "profile") -> np.ndarray:
    """(n_scenarios x n_members) array of the theta values of one quantity (for plots and checks)."""
    ids = list(scenarios[0]["theta"][quantity])
    return np.array([[s["theta"][quantity][cid] for cid in ids] for s in scenarios])


def check_scenarios(com: dl.CommunityData, scenarios: list[dict], lo=0.8, hi=1.2, tol=1e-9) -> dict:
    """The scenario checks of Table 12 (validation): every theta inside [lo, hi]; the sample mean of theta;
    every scenario's daily minimum equal to its daily reference energy; the reference equal to the base profile scaled
    by rho^theta; and the merging indices recovering the draws (aligned merging: scenario s takes draw s)."""
    base = {m.consumer_id: np.asarray(m.reference_load, float) for m in com.members}
    th = theta_table(scenarios)
    worst_min, worst_ref, bad_index = 0.0, 0.0, 0
    for k, sc in enumerate(scenarios):
        for m in members_for_scenario(com, sc):
            ref = np.asarray(m.reference_load, float)
            worst_min = max(worst_min, abs(m.min_daily_energy_kWh - ref.sum()))
            cap = m.load_max_kWh
            expected = cap * (base[m.consumer_id] / cap) ** sc["theta"]["profile"][m.consumer_id]
            worst_ref = max(worst_ref, float(np.max(np.abs(ref - expected))))
        bad_index += sum(1 for (q, _), v in sc["index"].items() if q == "profile" and v != k)
    return dict(n=len(scenarios), theta_min=float(th.min()), theta_max=float(th.max()),
                theta_inside_bounds=bool(th.min() >= lo - tol and th.max() <= hi + tol), theta_mean=float(th.mean()),
                worst_daily_min_minus_reference_energy=worst_min, worst_reference_vs_rho_power_theta=worst_ref,
                index_mismatches=bad_index)
