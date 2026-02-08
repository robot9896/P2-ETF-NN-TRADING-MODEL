import numpy as np
from scipy.optimize import minimize

def optimize_portfolio(pred_returns, prev_weights=None, cov_matrix=None, risk_aversion=2.0, turnover_cost=0.10):
    if prev_weights is None:
        prev_weights = np.zeros(len(pred_returns))
    if cov_matrix is None:
        cov_matrix = np.eye(len(pred_returns)) * 0.01

    n = len(pred_returns)

    # Approximate cardinality: select top-3 ETFs by predicted return
    top_indices = np.argsort(pred_returns)[-3:]  # top 3 highest expected returns
    mask = np.zeros(n, dtype=bool)
    mask[top_indices] = True

    # Objective: - (expected return - risk + turnover penalty)
    def objective(w):
        port_return = np.dot(w, pred_returns)
        port_risk = np.dot(w.T, np.dot(cov_matrix, w))
        turnover = np.sum(np.abs(w - prev_weights))
        return -(port_return - risk_aversion * port_risk - turnover_cost * turnover)

    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # sum to 1
    ]

    # Bounds: long-only
    bounds = [(0, 1) for _ in range(n)]

    # Initial guess: previous weights normalized or equal
    w0 = prev_weights.copy()
    w0 /= np.sum(w0) if np.sum(w0) > 0 else 1/n

    # Optimize
    res = minimize(
        objective,
        w0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'disp': False}
    )

    if not res.success:
        print(f"Optimization failed: {res.message}. Using equal weights fallback.")
        w_opt = np.ones(n) / n
    else:
        w_opt = res.x

    # Enforce cardinality approx + drop small weights
    w_opt[~mask] = 0.0  # zero out non-top-3
    w_opt[w_opt < 0.10] = 0.0
    if np.sum(w_opt) > 0:
        w_opt /= np.sum(w_opt)

    # Actions
    actions = []
    for prev, new in zip(prev_weights, w_opt):
        delta = new - prev
        if delta > 0.05:
            actions.append("Buy")
        elif delta < -0.05:
            actions.append("Sell")
        else:
            actions.append("Hold")

    return w_opt, actions
