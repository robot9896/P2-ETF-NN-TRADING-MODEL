import numpy as np
import pulp

def optimize_portfolio(pred_returns, prev_weights=None, cov_matrix=None, risk_aversion=2.0, turnover_cost=0.10):
    if prev_weights is None:
        prev_weights = np.zeros(len(pred_returns))
    if cov_matrix is None:
        cov_matrix = np.eye(len(pred_returns)) * 0.01  # fallback diagonal

    n = len(pred_returns)

    prob = pulp.LpProblem("Portfolio_Optimization", pulp.LpMaximize)

    # Weights
    w = [pulp.LpVariable(f"w_{i}", lowBound=0) for i in range(n)]

    # Binary for cardinality (non-zero indicator)
    z = [pulp.LpVariable(f"z_{i}", cat='Binary') for i in range(n)]

    # Auxiliary variables for absolute deviation (turnover)
    pos_dev = [pulp.LpVariable(f"pos_{i}", lowBound=0) for i in range(n)]
    neg_dev = [pulp.LpVariable(f"neg_{i}", lowBound=0) for i in range(n)]

    # Objective: expected return - risk - turnover penalty
    expected_return = pulp.lpSum([pred_returns[i] * w[i] for i in range(n)])
    risk = pulp.lpSum([w[i] * cov_matrix[i,j] * w[j] for i in range(n) for j in range(n)])
    turnover = pulp.lpSum([pos_dev[i] + neg_dev[i] for i in range(n)])

    prob += expected_return - risk_aversion * risk - turnover_cost * turnover

    # Constraints
    prob += pulp.lpSum(w) == 1
    for i in range(n):
        prob += w[i] <= z[i]               # if w > 0 → z = 1
        prob += w[i] == pos_dev[i] - neg_dev[i]   # deviation decomposition
        prob += pos_dev[i] >= 0
        prob += neg_dev[i] >= 0
        prob += pos_dev[i] >= w[i] - prev_weights[i]
        prob += neg_dev[i] >= prev_weights[i] - w[i]

    prob += pulp.lpSum(z) <= 3             # max 3 holdings

    # Solve (use CBC solver, suppress output)
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob.status] != 'Optimal':
        print(f"Optimization status: {pulp.LpStatus[prob.status]}")
        return np.array([1.0 / len(pred_returns)] * len(pred_returns)), ["Hold"] * len(pred_returns)  # fallback equal weight

    weights = np.array([pulp.value(wi) for wi in w])

    # Post-process: drop <10%
    weights[weights < 0.10] = 0
    if weights.sum() > 0:
        weights /= weights.sum()

    # Signals
    actions = []
    for i, (prev, new) in enumerate(zip(prev_weights, weights)):
        diff = new - prev
        if diff > 0.05:
            actions.append("Buy")
        elif diff < -0.05:
            actions.append("Sell")
        else:
            actions.append("Hold")

    return weights, actions
