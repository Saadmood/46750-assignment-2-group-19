import numpy as np
from copy import deepcopy
from data_loader import load_community

from q1_model import (
    solve_individual,
    solve_community,
    congestion_metrics,
    individual_cost_breakdown,
    community_cost_breakdown,
    flexibility_analysis
)

com = load_community("base", day="d1")