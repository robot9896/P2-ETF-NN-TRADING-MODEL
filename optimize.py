import numpy as np
import pulp

def optimize_portfolio(pred_returns, prev_weights=None, cov_matrix=None, risk_aversion=2.0, turnover_cost=0.10):
    if prev_weights is None:
        prev_weights = np.zeros(len(pred_returns))
    if cov_matrix is None:
        cov_matrix = np.eye(len(pred_returns)) * 0.01  # fallback

    n = len(pred_returns)

    prob = pulp.LpProblem("Portfolio", pulp.LpMaximize)

    w = [pulp.LpVariable(f"w_{i}", lowBound=0) for i in range(n)]
    z = [pulp.LpVariable(f"z_{i}", cat="Binary") for i in range(n)]

    # Auxiliary for turnover (absolute value)
    pos_dev = [pulp.LpVariable(f"pos_{i}", lowBound=0) for i in range(n)]
    neg_dev = [pulp.LpVariable(f"neg_{i}", lowBound=0) for i in range(n)]

    # Objective components
    expected_return = pulp.lpSum(pred_returns[i] * w[i] for i in range(n))

    # Risk term: w^T * Cov * w = sum_i sum_j w_i * cov_ij * w_j
    # Build as sum over upper triangle to avoid double-counting + diagonal
    risk = 0
    for i in range(n):
        for j in range(i, n):
            coef = cov_matrix[i, j]
            if i == j:
                risk += coef * w[i] * w[i]
            else:
                risk += 2 * coef * w[i] * w[j]  # off-diagonal symmetric

    turnover = pulp.lpSum(pos_dev[k] + neg_dev[k] for k in range(n))

    prob += expected_return - risk_aversion * risk - turnover_cost * turnover

    # Constraints
    prob += pulp.lpSum(w) == 1

    for i in range(n):
        prob += w[i] <= z[i]  # cardinality indicator
        # Turnover decomposition
        prob += w[i] - prev_weights[i] == pos_dev[i] - neg_dev[i]
        prob += pos_dev[i] >= 0
        prob += neg_dev[i] >= 0

    prob += pulp.lpSum(z) <= 3  # max 3 holdings

    # Solve silently
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    status = pulp.LpStatus[prob.status]
    if status != "Optimal":
        print(f"Optimization failed: {status}. Returning equal weights fallback.")
        eq_w = np.ones(n) / n
        return eq_w, ["Hold"] * n

    weights = np.array([pulp.value(wi) for wi in w])

    # Post-process: drop <10% allocations
    weights[weights < 0.10] = 0.0
    if weights.sum() > 0:
        weights /= weights.sum()

    # Generate signals
    actions = []
    for prev, new in zip(prev_weights, weights):
        delta = new - prev
        if delta > 0.05:
            actions.append("Buy")
        elif delta < -0.05:
            actions.append("Sell")
        else:
            actions.append("Hold")

    return weights, actions
