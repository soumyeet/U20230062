import os
import numpy as np, pandas as pd
from common import *
from embed import svd_embed

EXTERNAL = os.environ.get("EXTERNAL", "external.parquet")

# ---------------------------------------------------------------- features
def load_features(stocks, use=("bge", "sic"), sic_digits=2, sic_weight=0.3, path=None):
    ext = pd.read_parquet(path or EXTERNAL).set_index("stock_id").reindex(stocks)
    blocks = []
    if "bge" in use:
        B = np.vstack([np.asarray(v, float) if v is not None and np.ndim(v) else np.full(768, np.nan)
                       for v in ext["bge"]])
        has = ext["has_text"].fillna(False).to_numpy(bool)
        B[~has] = np.nan
        B[~has] = np.nanmean(B, axis=0)             # no text -> average stock (centres to 0 later)
        blocks.append(B)
    if "sic" in use:
        code = ext["sic"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4).str[:sic_digits]
        code = code.where(ext["sic"].notna(), "none")
        blocks.append(sic_weight * pd.get_dummies(code).to_numpy(float))
    return np.hstack(blocks)

# ---------------------------------------------------------------- ridge (dual form, numpy only)
def ridge_fit(F, Y, alpha_rel):
    fm, ym = F.mean(0), Y.mean(0)
    Fc, Yc = F - fm, Y - ym
    K = Fc @ Fc.T
    a = alpha_rel * np.trace(K) / len(K)
    A = np.linalg.solve(K + a * np.eye(len(K)), Yc)
    return dict(fm=fm, ym=ym, W=Fc.T @ A, K=K, a=a, Yc=Yc)

def ridge_predict(mod, F):
    return (F - mod["fm"]) @ mod["W"] + mod["ym"]

def pick_alpha(F, Y, grid=(1e-3, 1e-2, 1e-1, 1, 10, 100)):
    """Leave-one-out MSE via the hat matrix (cheap, no refitting)."""
    best = None
    for g in grid:
        mod = ridge_fit(F, Y, g)
        H = mod["K"] @ np.linalg.inv(mod["K"] + mod["a"] * np.eye(len(F)))
        loo = (mod["Yc"] - H @ mod["Yc"]) / (1 - np.diag(H))[:, None]
        mse = float((loo ** 2).mean())
        if best is None or mse < best[1]: best = (g, mse)
    return best

def knn_predict(Ftr, Ytr, Fte, k=5):
    n = lambda A: A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    sim = n(Fte - Ftr.mean(0)) @ n(Ftr - Ftr.mean(0)).T
    idx = np.argsort(-sim, axis=1)[:, :k]
    w = np.take_along_axis(sim, idx, 1).clip(1e-6)
    return (Ytr[idx] * w[..., None]).sum(1) / w.sum(1, keepdims=True)

def predict_vectors(F, V, train_mask, method, alpha=None):
    """Return stock-vector matrix: SVD vectors where holdings exist, predicted ones elsewhere."""
    Vout = V.copy(); tr = np.where(train_mask)[0]; te = np.where(~train_mask)[0]
    if len(te) == 0: return Vout, None
    if method.startswith("ridge"):
        g = alpha if alpha else pick_alpha(F[tr], V[tr])[0]
        Vout[te] = ridge_predict(ridge_fit(F[tr], V[tr], g), F[te]); used = g
    else:
        Vout[te] = knn_predict(F[tr], V[tr], F[te]); used = None
    return Vout, used

# ---------------------------------------------------------------- backtest (Test-1 style)
def cold_start_backtest(h, c, m, f, feat_use=("bge", "sic"), method="ridge", asof="2025-08-31",
                        k=K, min_holders=3, path=None):
    S, M = c.stock_id.tolist(), m.manager_id.tolist()
    X = build_matrix(h, S, M, asof)
    has_hold = (X > 0).sum(0) > 0                         # trading + held at asof -> training stocks
    U, V = svd_embed(X, k)
    F = load_features(S, feat_use, path=path)
    Vh, alpha = predict_vectors(F, V, has_hold, method)
    cos = cosine_matrix(U, Vh)
    breadth = (X > 0).sum(1).astype(float)                # baseline: just rank by how many stocks an investor held

    res, base = [], []
    for j in np.where(c.status.values == "ipo_2025H2")[0]:
        if has_hold[j]: continue                          # was already held at asof -> not 'new'
        ld = c.listing_date.iloc[j]
        q = "2025-09-30" if ld <= "2025-09-30" else "2025-12-31"          # first quarter-end on/after listing
        filers = f[f.quarter_end == q].manager_id.unique()
        mask = np.isin(M, filers)
        held = np.isin(M, h[(h.quarter_end == q) & (h.stock_id == S[j])].manager_id.unique())
        if held[mask].sum() < min_holders: continue
        res.append(auc(cos[mask, j], held[mask])); base.append(auc(breadth[mask], held[mask]))
    return dict(auc=float(np.nanmean(res)) if res else np.nan,
                breadth_baseline=float(np.nanmean(base)) if base else np.nan,
                n_ipos=len(res), alpha=alpha)

if __name__ == "__main__":
    h, c, m, f = load()
    print(f"EXTERNAL = {EXTERNAL}\n")
    print(f"{'features / method':<28}{'mean AUC':>9}{'breadth-only':>14}{'n IPOs':>8}{'alpha':>7}")
    for name, use, meth in [("SIC only, ridge", ("sic",), "ridge"), ("bge only, ridge", ("bge",), "ridge"),
                            ("bge + SIC, ridge", ("bge", "sic"), "ridge"), ("bge only, kNN(5)", ("bge",), "knn")]:
        r = cold_start_backtest(h, c, m, f, use, meth)
        print(f"{name:<28}{r['auc']:9.4f}{r['breadth_baseline']:14.4f}{r['n_ipos']:8d}{str(r['alpha']):>7}")