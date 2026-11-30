"""Question 3 experiments - one command each (outputs under results/q3/).

    python q3_run.py scenarios                                  # draw and save in-sample (50, seed 1) and out-of-sample (100, seed 1001)
    python q3_run.py dp  --variant bb_ir                        # deterministic baseline DP (theta = 1): prices -> results/q3/prices/
    python q3_run.py sdp --variant bb_ir --n 10                 # risk-neutral SDP^E on the first 10 in-sample scenarios
    python q3_run.py compare --variant bb_ir --ns 5,10          # DP and SDP^E(N) on the SAME in- and out-of-sample sets: VSS, optimism gap
    python q3_run.py nstudy  --variant bb_ir --ns 1,2,5,10,20   # accuracy against performance: in/out-of-sample vs N, solve time
    python q3_run.py evaluate --prices results/q3/prices/DP_bb_ir.json   # evaluate any price file (e.g. a teammate's model)

Long runs: solve each model once with `sdp` (e.g. --time-limit 3600 --mip-focus 1), then `compare --reuse` / `nstudy --reuse`
only evaluates the saved prices. A run stopped by the time limit keeps its best solution and reports its MIP gap.

Variants (the three steps of Question 2, kept in Question 3):
    cap    : cap only (welfare-maximising prices)
    bb     : + budget balance            (SDP^E: in expectation over the scenarios)
    bb_ir  : + individual rationality    (SDP^E: in expectation, member by member, against --outside I or R)
Add --soft-ir to penalise IR violations instead of forbidding them (if the hard version is infeasible).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_community
from src import q3_scenarios as q3s
from src import q3_evaluation as ev
from src import pricing as pr

OUT = Path(__file__).resolve().parent / "results" / "q3"
VARIANTS = {"cap": dict(), "bb": dict(require_bb=True), "bb_ir": dict(require_bb=True, require_ir=True),
            "bb_ir_ge": dict(require_bb=True, bb_sense="ge", require_ir=True)}   # no deficit in expectation instead of exact balance


# ---------------------------------------------------------------------------------------------- helpers
def model_kwargs(args):
    kw = dict(VARIANTS[args.variant])
    kw.update(outside=args.outside, soft_ir=args.soft_ir, time_limit=args.time_limit, mip_gap=args.mip_gap,
              mode=args.mode, verbose=args.verbose, complementarity="sos1" if args.sos else "bigM", mip_focus=args.mip_focus,
              norel_time=args.norel)
    return kw


def best_bound(md):
    """Gurobi's best bound (also reported when no incumbent was found: the run is then unresolved, not infeasible)."""
    try:
        return float(md.ObjBound)
    except Exception:
        return None


def solve_pricing(com, scenarios, name, args, start_x=None):
    """Build and solve DP / SDP on a scenario set, validate it, save the prices and the run statistics.
    With --reuse, a price file already saved under results/q3/prices/<name>.json (finite prices) is loaded instead."""
    path = OUT / "prices" / f"{name}.json"
    if getattr(args, "reuse", False) and path.exists():
        saved = json.loads(path.read_text())
        if np.all(np.isfinite(saved["x"])):
            print(f"{name}: reused {path.name} ({saved['status']}, objective {saved['objective']:.3f}, gap {saved['mip_gap']:.4f})")
            return saved
    if start_x is None and name.startswith("SDPE_"):
        start_x = warm_start(com, name, args)
    mdl = pr.PricingModel(com, scenarios, start_x=start_x, **model_kwargs(args)).build()
    res = mdl.solve()
    out = dict(model=name, variant=args.variant, outside=args.outside, mode=args.mode, soft_ir=args.soft_ir,
               n_scenarios=len(scenarios), status=res.status, objective=res.objective, mip_gap=res.mip_gap,
               runtime_s=res.runtime, size=res.size, x=res.x.tolist(), complete_start=mdl.start_info,
               best_bound=best_bound(mdl.md))
    if res.status in ("optimal", "time limit (feasible)"):
        val = pr.validate(com, mdl, res)
        out["validation"] = {k: v for k, v in val.items() if k != "dual_bigM_binding"}
        a = res.anticipated
        w = np.array([s["probability"] for s in a])
        out["in_sample_anticipated"] = dict(
            expected_welfare=-res.objective,
            expected_surplus=float(w @ [s["payments"] - s["dso_cost"] for s in a]),
            expected_exceedance=float(w @ [s["exceedance"].sum() for s in a]))
    (OUT / "prices").mkdir(parents=True, exist_ok=True)
    (OUT / "prices" / f"{name}.json").write_text(json.dumps(out, indent=1, default=float))
    print(f"{name}: {res.status}, objective {res.objective:.3f}, best bound {out['best_bound']}, gap {res.mip_gap:.4f}, {res.runtime:.1f} s, "
          f"{res.size['binaries']} binaries" + (f", validation {out['validation']}" if "validation" in out else ""))
    return out


def warm_start(com, name, args):
    """Starting prices for SDP^E(N): the saved SDP^E with the largest N' < N of the same variant, otherwise DP's prices
    (DP is solved first if it was never saved). Without a start Gurobi may not even find a feasible point in hours."""
    prefix, n = name.rsplit("_N", 1)
    best = None
    for f in (OUT / "prices").glob(f"{prefix}_N*.json"):
        try:
            k, d = int(f.stem.rsplit("_N", 1)[1]), json.loads(f.read_text())
        except (ValueError, json.JSONDecodeError):
            continue
        if k < int(n) and np.all(np.isfinite(d["x"])) and (best is None or k > best[0]):
            best = (k, d["x"])
    if best is not None:
        print(f"{name}: warm start from {prefix}_N{best[0]}")
        return best[1]
    dp = OUT / "prices" / f"DP_{args.variant}.json"
    d = json.loads(dp.read_text()) if dp.exists() else None
    if d is None or not np.all(np.isfinite(d["x"])):
        print(f"{name}: solving DP_{args.variant} first for the warm start")
        d = solve_pricing(com, [q3s.expected_scenario(com)], f"DP_{args.variant}", args)
    print(f"{name}: warm start from DP_{args.variant}")
    return d["x"]


def evaluate_prices(com, x, name, sets, args, n_in):
    """In-sample (the N scenarios the model saw) and out-of-sample (common set) evaluation of one price vector."""
    rows, per = {}, {}
    for label, scen in (("in-sample", q3s.first_n(sets["in_sample"], n_in)),
                        ("out-of-sample", q3s.first_n(sets["out_of_sample"], args.n_oos))):
        res = ev.evaluate(com, np.asarray(x), scen, tie_break=args.tie_break, outside=args.outside)
        rows[f"{name} | {label}"] = ev.summary(res, f"{name} | {label}")
        per[label] = ev.per_scenario_table(res)
        if label == "out-of-sample":
            per["members"] = ev.per_member_table(res)
    return rows, per


# ---------------------------------------------------------------------------------------------- commands
def cmd_scenarios(args):
    com = load_community(args.community, day=args.day)
    for k, v in q3s.standard_sets(com, refresh=True).items():
        th = q3s.theta_table(v)
        print(f"{k:14s} {len(v):4d} joint scenarios, theta in [{th.min():.3f}, {th.max():.3f}], mean {th.mean():.3f}")
    print("saved under", q3s.SCEN_DIR)


def cmd_check(args):
    """Scenario checks (Table 12, validation) on the saved sets, written to results/q3/scenarios/checks.json."""
    com = load_community(args.community, day=args.day)
    out = {k: q3s.check_scenarios(com, v) for k, v in q3s.standard_sets(com).items()}
    for k, r in out.items():
        print(k, r)
    (q3s.SCEN_DIR / "checks.json").write_text(json.dumps(out, indent=1))


def cmd_dp(args):
    com = load_community(args.community, day=args.day)
    solve_pricing(com, [q3s.expected_scenario(com)], f"DP_{args.variant}", args)


def cmd_sdp(args):
    com = load_community(args.community, day=args.day)
    sets = q3s.standard_sets(com)
    solve_pricing(com, q3s.first_n(sets["in_sample"], args.n), f"SDPE_{args.variant}_N{args.n}", args)


def cmd_compare(args):
    """DP against SDP^E(N) for the listed N, all evaluated on the same scenario sets. Writes the comparison table."""
    com = load_community(args.community, day=args.day)
    sets = q3s.standard_sets(com)
    ns = [int(n) for n in args.ns.split(",")]
    folder = OUT / "compare" / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    runs = [("DP", [q3s.expected_scenario(com)], max(ns))] + [(f"SDPE_N{n}", q3s.first_n(sets["in_sample"], n), n) for n in ns]
    table, dist, x_dp = {}, [], None
    for name, scen, n_eval in runs:
        sol = solve_pricing(com, scen, f"{name.split('_')[0]}_{args.variant}" + (f"_N{n_eval}" if name != "DP" else ""), args,
                            start_x=x_dp)
        if name == "DP" and np.all(np.isfinite(sol["x"])):
            x_dp = sol["x"]                       # warm start of every SDP^E with the deterministic prices
        if not np.all(np.isfinite(sol["x"])):
            continue
        rows, per = evaluate_prices(com, sol["x"], name, sets, args, n_eval)
        table.update(rows)
        per["out-of-sample"].assign(model=name).pipe(dist.append)
        per["members"].to_csv(folder / f"members_{name}.csv")
        table[f"{name} | in-sample"]["solve time (s)"] = sol["runtime_s"]
        table[f"{name} | in-sample"]["binaries"] = sol["size"]["binaries"]
    df = pd.DataFrame(table).T
    # value of the stochastic solution (welfare is a profit-like quantity: VSS = E_SDP - E_DP, out of sample)
    dp_w = df.loc["DP | out-of-sample", "E[welfare]"] if "DP | out-of-sample" in df.index else np.nan
    df["VSS vs DP (out-of-sample)"] = [r["E[welfare]"] - dp_w if k.endswith("out-of-sample") else np.nan for k, r in df.iterrows()]
    df.to_csv(folder / "comparison.csv")
    pd.concat(dist).to_csv(folder / "out_of_sample_distributions.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(df)
    print("written to", folder)


def cmd_nstudy(args):
    """SDP^E for growing N (nested in-sample sets, same out-of-sample set): convergence and cost of each scenario."""
    com = load_community(args.community, day=args.day)
    sets = q3s.standard_sets(com)
    folder = OUT / "nstudy" / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in [int(v) for v in args.ns.split(",")]:
        sol = solve_pricing(com, q3s.first_n(sets["in_sample"], n), f"SDPE_{args.variant}_N{n}", args)
        if not np.all(np.isfinite(sol["x"])):
            rows.append(dict(N=n, status=sol["status"], solve_time_s=sol["runtime_s"])); continue
        r, _ = evaluate_prices(com, sol["x"], f"N{n}", sets, args, n)
        ins, oos = r[f"N{n} | in-sample"], r[f"N{n} | out-of-sample"]
        rows.append(dict(N=n, status=sol["status"], solve_time_s=sol["runtime_s"], binaries=sol["size"]["binaries"],
                         in_E_welfare=ins["E[welfare]"], oos_E_welfare=oos["E[welfare]"],
                         optimism_gap=ins["E[welfare]"] - oos["E[welfare]"],
                         in_E_surplus=ins["E[budget surplus]"], oos_E_surplus=oos["E[budget surplus]"],
                         oos_P_budget_violated=oos["P(budget violated)"], oos_P_any_IR_violated=oos["P(any IR violated)"],
                         oos_E_exceedance=oos["E[exceedance kWh]"], oos_worst_IR_gain=oos["worst IR gain"]))
        pd.DataFrame(rows).to_csv(folder / "nstudy.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 3):
        print(pd.DataFrame(rows))
    print("written to", folder)


def cmd_evaluate(args):
    com = load_community(args.community, day=args.day)
    d = json.loads(Path(args.prices).read_text())
    sets = q3s.standard_sets(com)
    name = args.name or d.get("model", Path(args.prices).stem)
    rows, per = evaluate_prices(com, d["x"], name, sets, args, d.get("n_scenarios", 10) if d.get("n_scenarios", 1) > 1 else 10)
    folder = OUT / "eval" / name
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / "summary.csv")
    per["out-of-sample"].to_csv(folder / "per_scenario_out_of_sample.csv", index=False)
    per["members"].to_csv(folder / "per_member_out_of_sample.csv")
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["scenarios", "check", "dp", "sdp", "compare", "nstudy", "evaluate"])
    ap.add_argument("--community", default="base")
    ap.add_argument("--day", default="d1")
    ap.add_argument("--variant", default="bb_ir", choices=list(VARIANTS))
    ap.add_argument("--outside", default="I", choices=["I", "R"], help="outside option of IR (group's Q2 uses I)")
    ap.add_argument("--mode", default="expectation", choices=["expectation", "every_scenario"])
    ap.add_argument("--soft-ir", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ns", default="5,10")
    ap.add_argument("--n-oos", type=int, default=100)
    ap.add_argument("--tie-break", default="optimistic", choices=["optimistic", "independent"])
    ap.add_argument("--time-limit", type=float, default=1800.0)
    ap.add_argument("--mip-gap", type=float, default=0.005)
    ap.add_argument("--prices", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--reuse", action="store_true", help="compare/nstudy: load prices already saved instead of re-solving")
    ap.add_argument("--sos", action="store_true", help="SOS1 complementarity instead of big-M")
    ap.add_argument("--norel", type=float, default=0.0,
                    help="seconds of Gurobi's NoRel heuristic before branch-and-bound (finds feasible points when none is found)")
    ap.add_argument("--mip-focus", type=int, default=0, help="Gurobi MIPFocus (1 = good feasible solutions fast)")
    args = ap.parse_args()
    {"scenarios": cmd_scenarios, "check": cmd_check, "dp": cmd_dp, "sdp": cmd_sdp, "compare": cmd_compare, "nstudy": cmd_nstudy,
     "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
