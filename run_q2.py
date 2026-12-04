"""
Question 2 – Dynamic pricing experiments (cap only, +BB, +hard IR, soft-IR sensitivity).

How to run
----------
From the folder that contains both this file and the `src/` directory:

    python run_q2.py

Expected approximate objectives (MIPGap = 1e-4):
    DP (cap only)     ≈ 372.162
    DP + BB           ≈ 372.184
    DP + BB + hard IR ≈ 373.782

Requirements
------------
- Gurobi with a valid academic license
- The corrected models_q2.py, data_loader.py and q1_model.py inside src/
- The community data files in the expected location relative to src/

Notes
-----
- The sys.path manipulation is required because q1_model.py imports data_loader
  without the src. prefix.
- Soft-IR sensitivity uses a moderate penalty (defined inside DynamicPricingModel).
- Hard IR is feasible; pure DP recovers the centralised welfare of model C exactly.
"""

import numpy as np
import sys
from pathlib import Path

# Make src/ importable for q1_model's internal imports
src_dir = Path(__file__).resolve().parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from src.models_q2 import DynamicPricingModel, compute_alone_costs
from src.data_loader import load_community
from q1_model import solve_community

# Load base community (day d1) and pre-compute individual costs under model I
com = load_community("base", day="d1")
alone_I = compute_alone_costs(com, "I")

# ---------------------------------------------------------------------------
# 1. Capacity limit only (should recover model C)
# ---------------------------------------------------------------------------
dp = DynamicPricingModel(com)
dp.model.Params.MIPGap = 1e-4
dp.build()
res = dp.solve()
print("DP:", res.objective)

# Price comparison with the centralised model C
res_C = solve_community(com)
duals_C = res_C["dual_price"]
prices_dp = res.prices

print("\nHour | DP price | C dual | difference")
print("-" * 42)
for t in range(24):
    print(f"{t:4d} | {prices_dp[t]:9.4f} | {duals_C[t]:8.4f} | {prices_dp[t] - duals_C[t]:10.6f}")

print("\nMax absolute difference:", np.max(np.abs(prices_dp - duals_C)))
print("DP objective:", res.objective)
print("C  objective:", res_C["cost"])

# ---------------------------------------------------------------------------
# 2. + budget balance
# ---------------------------------------------------------------------------
dp_bb = DynamicPricingModel(com, require_bb=True, time_limit=1800)
dp_bb.model.Params.MIPGap = 1e-4
dp_bb.build()
res_bb = dp_bb.solve()
print("DP+BB:", res_bb.objective)

# ---------------------------------------------------------------------------
# 3. + budget balance + hard individual rationality
# ---------------------------------------------------------------------------
dp_bb_ir = DynamicPricingModel(
    com,
    alone_costs=alone_I,
    require_bb=True,
    require_ir=True,
    soft_ir=False,          # hard IR
    time_limit=1800
)
dp_bb_ir.model.Params.MIPGap = 1e-4
dp_bb_ir.build()
res_bb_ir = dp_bb_ir.solve()
print("DP+BB+IR (hard):", res_bb_ir.objective)

# ---------------------------------------------------------------------------
# Sensitivity to tariff discount ratio beta (soft IR)
# ---------------------------------------------------------------------------
betas = [0.0, 0.2, 0.4, 0.6, 0.8]
results = []

for beta in betas:
    com.contract.tariff_discount_ratio = beta
    dp = DynamicPricingModel(
        com,
        require_bb=True,
        require_ir=True,
        alone_costs=alone_I,
        soft_ir=True,
        time_limit=300,
    )
    dp.model.Params.OutputFlag = 0          # silence Gurobi for the loop
    dp.model.Params.MIPGap = 1e-4
    dp.build()
    res_beta = dp.solve()
    results.append((beta, res_beta.status, round(res_beta.objective, 2)))

print("\nbeta | status     | objective")
print("-" * 32)
for beta, status, obj in results:
    print(f"{beta:4.1f} | {status:10s} | {obj:8.2f}")

# ---------------------------------------------------------------------------
# Per-member cost breakdown (vs model I)
# ---------------------------------------------------------------------------
def print_member_costs(res, alone_I, label=""):
    print(f"\n=== Per-member costs ({label}) ===")
    print(f"{'Member':<10} {'Total cost':>12} {'Alone I':>10} {'Difference':>12}")
    for i, mres in res.members.items():
        net = mres.imp - mres.exp
        payment = np.sum(res.prices * net)
        total = payment + mres.total_cost
        alone = alone_I.get(i, float("nan"))
        print(f"{i:<10} {total:12.2f} {alone:10.2f} {total - alone:12.2f}")

print_member_costs(res, alone_I, "DP (cap only)")
print_member_costs(res_bb, alone_I, "DP+BB")
print_member_costs(res_bb_ir, alone_I, "DP+BB+IR (hard)")
