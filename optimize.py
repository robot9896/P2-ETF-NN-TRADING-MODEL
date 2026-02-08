import numpy as np
from scipy.optimize import minimize

def optimize_portfolio(pred_returns, prev_weights=None, cov_matrix=None, risk_aversion=2.0, turnover_cost=0.10, target_daily_return=0.000476):
    if prev_weights is None:
        prev_weights = np.zeros(len(pred_returns))
    if cov_matrix is None:
        cov_matrix = np.eye(len(pred_returns)) * 0.01

    n = len(pred_returns)

    # Top-3 by predicted return for cardinality approx
    top_indices = np.argsort(pred_returns)[-3:]
    mask = np.zeros(n, dtype=bool)
    mask[top_indices] = True

    def objective(w):
        port_return = np.dot(w, pred_returns)
        port_risk = np.dot(w.T, np.dot(cov_matrix, w))
        turnover = np.sum(np.abs(w - prev_weights))
        return -(port_return - risk_aversion * port_risk - turnover_cost * turnover)

    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        {'type': 'ineq', 'fun': lambda w: np.dot(w, pred_returns) - target_daily_return}  # >= target
    ]

    bounds = [(0, 1) for _ in range(n)]

    w0 = prev_weights.copy()
    w0 /= np.sum(w0) if np.sum(w0) > 0 else 1/n

    res = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=constraints, options={'disp': False})

    if not res.success:
        print(f"Optimization failed: {res.message}. Using fallback.")
        w_opt = np.ones(n) / n
    else:
        w_opt = res.x

    w_opt[~mask] = 0.0
    w_opt[w_opt < 0.10] = 0.0
    if np.sum(w_opt) > 0:
        w_opt /= np.sum(w_opt)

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
