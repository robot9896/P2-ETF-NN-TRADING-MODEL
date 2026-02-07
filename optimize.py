import numpy as np
from scipy.optimize import minimize
import pulp

def optimize_portfolio(pred_returns, prev_weights=None, cov_matrix=None, risk_aversion=2.0, turnover_cost=0.10):
    if prev_weights is None:
        prev_weights = np.zeros(5)
    if cov_matrix is None:
        cov_matrix = np.eye(5) * 0.01  # fallback

    n = len(pred_returns)

    # Use PuLP for cardinality constraint (max 3 holdings)
    prob = pulp.LpProblem("Portfolio", pulp.LpMaximize)
    w = [pulp.LpVariable(f"w{i}", lowBound=0) for i in range(n)]
    z = [pulp.LpVariable(f"z{i}", cat='Binary') for i in range(n)]  # indicator

    # Objective: expected return - risk - turnover cost
    turnover = pulp.lpSum([pulp.abs(w[i] - prev_weights[i]) for i in range(n)])
    prob += (
        pulp.lpSum([pred_returns[i] * w[i] for i in range(n)]) -
        risk_aversion * pulp.lpSum([w[i]*cov_matrix[i,j]*w[j] for i in range(n) for j in range(n)]) -
        turnover_cost * turnover
    )

    # Constraints
    prob += pulp.lpSum(w) == 1
    for i in range(n):
        prob += w[i] <= z[i]          # if w>0 then z=1
    prob += pulp.lpSum(z) <= 3        # max 3 holdings

    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    weights = np.array([pulp.value(wi) for wi in w])

    # Post-process: drop <10%
    weights[weights < 0.10] = 0
    if weights.sum() > 0:
        weights /= weights.sum()

    actions = []
    for i, (prev, new) in enumerate(zip(prev_weights, weights)):
        if new > prev + 0.05:
            actions.append("Buy")
        elif new < prev - 0.05:
            actions.append("Sell")
        else:
            actions.append("Hold")

    return weights, actions
