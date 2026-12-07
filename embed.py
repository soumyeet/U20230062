import numpy as np
from common import *

def svd_embed(X, k=K, center=True, power=0.5, seed=SEED):
    """X: investors x stocks. Returns (U_inv, V_stock), both n x k, in ONE space.
    center: subtract each stock's mean over investors, removing the 'popularity' direction.
    power: split singular values as U*S^p and V*S^p (0.5 = symmetric)."""
    Xc = X - X.mean(0, keepdims=True) if center else X
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)   # deterministic
    k = min(k, len(S))
    return U[:, :k] * S[:k] ** power, Vt[:k].T * S[:k] ** power

def backtest_test3(h, c, m, asof, truth_q, k=K, center=True, weight="log", power=0.5, n_groups=4):
    """Fit at `asof`; candidates = stocks held by anyone at asof, NOT held by the investor then;
    outcome = investor holds it in quarter `truth_q`. AUC within popularity groups, averaged."""
    S = c.stock_id.tolist(); M = m.manager_id.tolist()
    X = build_matrix(h, S, M, asof, weight=weight)
    Xtrue = build_matrix(h[h.quarter_end == truth_q], S, M, asof="2026-03-02", weight="binary") > 0
    held_now = X > 0
    pop = held_now.sum(0)                                  # popularity at asof
    tradable = pop > 0                                     # stock has holdings -> already trading
    U, V = svd_embed(X, k, center, power)
    cos = cosine_matrix(U, V)
    idx = np.where(tradable)[0]
    order = idx[np.argsort(pop[idx], kind="stable")]
    groups = np.array_split(order, n_groups)
    per_inv = []
    for i in range(len(M)):
        aucs = []
        for g in groups:
            cand = g[~held_now[i, g]]
            if len(cand) < 3: continue
            a = auc(cos[i, cand], Xtrue[i, cand])
            if not np.isnan(a): aucs.append(a)
        if aucs: per_inv.append(np.mean(aucs))
    return np.mean(per_inv), len(per_inv)

if __name__ == "__main__":
    h, c, m, f = load()
    asof, truth = "2025-08-31", "2025-12-31"
    print(f"Backtest: fit on filings public by {asof}, truth = {truth} holdings\n")
    print(f"{'config':<44}{'mean AUC':>9}{'n inv':>7}")
    for center in (False, True):
        for weight in ("binary", "log"):
            for k in (8, 16, 32):
                a, n = backtest_test3(h, c, m, asof, truth, k=k, center=center, weight=weight)
                print(f"center={center!s:<5} weight={weight:<7} k={k:<3}{'':<14}{a:9.4f}{n:7d}")