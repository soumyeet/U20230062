import os, itertools
import numpy as np, pandas as pd
from common import *
from embed import svd_embed
from cold_start import load_features, pick_alpha, ridge_fit, ridge_predict

IPO_STATUS = ("ipo_2025H2", "ipo_2026")

def make_vectors(h, c, m, asof, k=K, beta=1.0, feat_use=("bge", "sic"), center=True, weight="binary", path=None):
    S, M = c.stock_id.tolist(), m.manager_id.tolist()
    X = build_matrix(h, S, M, asof, weight=weight)
    has = (X > 0).sum(0) > 0
    U, V = svd_embed(X, k, center)
    is_ipo = c.status.isin(IPO_STATUS).to_numpy()
    tr_e, tr_i, te = has & ~is_ipo, has & is_ipo, ~has
    mu_e = V[tr_e].mean(0)
    mu_i = V[tr_i].mean(0) if tr_i.any() else V[has].mean(0)
    Vout = V.copy()
    Vout[te] = mu_i                                            # shared 'new listing' vector
    if beta > 0 and feat_use and te.any():
        F = load_features(S, feat_use, path=path)
        Y = V.copy(); Y[tr_e] -= mu_e; Y[tr_i] -= mu_i         # deviation from own group mean
        tr = tr_e | tr_i
        g, _ = pick_alpha(F[tr], Y[tr])
        dev = ridge_predict(ridge_fit(F[tr], Y[tr], g), F[te])
        Vout[te] = mu_i + beta * dev
    return U, Vout, te

def test1(cos, held, mask, test):
    return float(np.nanmean([auc(cos[mask, j], held[j][mask]) for j in test]))

def test2(cos, held, mask, test):
    """Handout Test 2: for listings A,B and investors i (held only A), j (held only B):
       correct if cos(i,A)+cos(j,B) > cos(i,B)+cos(j,A); ties count 0.5; mean over listing pairs."""
    out = []
    for a, b in itertools.combinations(test, 2):
        I = np.where(mask & held[a] & ~held[b])[0]; J = np.where(mask & held[b] & ~held[a])[0]
        if len(I) == 0 or len(J) == 0: continue
        lhs = cos[I, a][:, None] + cos[J, b][None, :]; rhs = cos[I, b][:, None] + cos[J, a][None, :]
        out.append(((lhs > rhs) + 0.5 * (lhs == rhs)).mean())
    return float(np.mean(out)) if out else np.nan, len(out)

def temporal_backtest(h, c, m, f, asof="2025-11-30", split="2025-09-30", truth_q="2025-12-31", **kw):
    S, M = c.stock_id.tolist(), m.manager_id.tolist()
    U, V, te = make_vectors(h, c, m, asof, **kw)
    cos = cosine_matrix(U, V)
    mask = np.isin(M, f[f.quarter_end == truth_q].manager_id.unique())
    Hd = build_matrix(h[h.quarter_end == truth_q], S, M, "2026-03-02", weight="binary") > 0
    held = {j: Hd[:, j] for j in range(len(S))}
    late = [j for j in range(len(S)) if c.status.iloc[j] == "ipo_2025H2" and c.listing_date.iloc[j] > split]
    test = [j for j in late if te[j] and held[j][mask].sum() >= 3]
    t1 = test1(cos, held, mask, test); t2, npairs = test2(cos, held, mask, test)
    return t1, t2, len(test), npairs

if __name__ == "__main__":
    # BETAS="0.05,0.1,0.2,0.3,0.5" FEATS="bge+sic;bge;sic" python3 design_search.py
    betas = [float(x) for x in os.environ.get("BETAS", "0.5,1.0,2.0").split(",")]
    feats = [tuple(x.split("+")) for x in os.environ.get("FEATS", "bge+sic;bge;sic").split(";")]
    h, c, m, f = load()
    print(f"EXTERNAL = {os.environ.get('EXTERNAL', 'external.parquet')}  (temporal backtest: fit to 2025-11-30, test Q4-2025 IPOs)\n")
    print(f"{'setting':<34}{'Test1':>8}{'Test2':>8}{'sum':>7}{'#IPOs':>7}{'#pairs':>8}")
    t1, t2, n, p = temporal_backtest(h, c, m, f, beta=0.0)
    print(f"{'beta=0 (same vector for all new)':<34}{t1:8.3f}{t2:8.3f}{t1+t2:7.3f}{n:7d}{p:8d}")
    for feat in feats:
        for beta in betas:
            t1, t2, n, p = temporal_backtest(h, c, m, f, beta=beta, feat_use=feat)
            print(f"{'+'.join(feat)+' beta='+str(beta):<34}{t1:8.3f}{t2:8.3f}{t1+t2:7.3f}{n:7d}{p:8d}")