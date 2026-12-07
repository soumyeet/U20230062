import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def _find_data():
    cands = [os.environ.get("DATA_DIR"), os.path.join(HERE, "data"), os.path.join(HERE, "hw4", "data"),
             os.path.join(os.getcwd(), "data"), os.path.join(os.getcwd(), "hw4", "data")]
    for p in cands:
        if p and os.path.exists(os.path.join(p, "holdings.csv")):
            return p
    raise FileNotFoundError("Cannot find data/holdings.csv. Put the supplied 'data' folder next to make_vectors.py "
                            "(or set DATA_DIR). Searched: " + ", ".join(p for p in cands if p))


DATA = _find_data()
EXTERNAL = os.path.join(HERE, "external.parquet")
CUTOFF = "2026-03-02"
K = 16
BETA = 0.1
SIC_DIGITS, SIC_WEIGHT = 2, 0.3
IPO_STATUS = ("ipo_2025H2", "ipo_2026")
ALPHA_GRID = (1e-3, 1e-2, 1e-1, 1, 10, 100)


# ------------------------------------------------------------------ data
def build_matrix(h, stocks, managers):
    qs = sorted(h.quarter_end.unique())
    w = {q: 0.5 ** (len(qs) - 1 - i) for i, q in enumerate(qs)}
    mi = {x: i for i, x in enumerate(managers)}
    si = {x: j for j, x in enumerate(stocks)}
    X = np.zeros((len(managers), len(stocks)))
    for r in h.itertuples(index=False):
        X[mi[r.manager_id], si[r.stock_id]] += w[r.quarter_end]
    return X


def svd_embed(X, k=K):
    Xc = X - X.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    U, S, Vt = U[:, :k], S[:k], Vt[:k]
    # deterministic sign: the largest-|entry| of each right singular vector is positive
    sign = np.sign(Vt[np.arange(k), np.abs(Vt).argmax(1)])
    sign[sign == 0] = 1
    U, Vt = U * sign, Vt * sign[:, None]
    return U * np.sqrt(S), Vt.T * np.sqrt(S)


# ------------------------------------------------------------------ text features + ridge
def features(stocks):
    ext = pd.read_parquet(EXTERNAL).set_index("stock_id").reindex(stocks)
    B = np.vstack([np.asarray(v, float) if v is not None and np.ndim(v) else np.full(768, np.nan)
                   for v in ext["bge"]])
    has = ext["has_text"].fillna(False).to_numpy(bool)
    B[~has] = np.nan
    B[~has] = np.nanmean(B, axis=0)                          # no text -> average stock
    code = ext["sic"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4).str[:SIC_DIGITS]
    code = code.where(ext["sic"].notna(), "none")
    S = SIC_WEIGHT * pd.get_dummies(code).to_numpy(float)
    return np.hstack([B, S])


def ridge_fit(F, Y, alpha_rel):
    fm, ym = F.mean(0), Y.mean(0)
    Fc, Yc = F - fm, Y - ym
    K_ = Fc @ Fc.T
    a = alpha_rel * np.trace(K_) / len(K_)
    W = Fc.T @ np.linalg.solve(K_ + a * np.eye(len(K_)), Yc)
    return dict(fm=fm, ym=ym, W=W, K=K_, a=a, Yc=Yc)


def pick_alpha(F, Y):
    best = None
    for g in ALPHA_GRID:
        mod = ridge_fit(F, Y, g)
        H = mod["K"] @ np.linalg.inv(mod["K"] + mod["a"] * np.eye(len(F)))
        loo = (mod["Yc"] - H @ mod["Yc"]) / (1 - np.diag(H))[:, None]
        mse = float((loo ** 2).mean())
        if best is None or mse < best[1]:
            best = (g, mse)
    return best[0]


# ------------------------------------------------------------------ main
def main():
    h = pd.read_csv(os.path.join(DATA, "holdings.csv"))
    c = pd.read_csv(os.path.join(DATA, "companies.csv"), keep_default_na=False)
    m = pd.read_csv(os.path.join(DATA, "manager_info.csv"))
    h = h[h.filing_date <= CUTOFF]
    S, M = c.stock_id.tolist(), m.manager_id.tolist()

    X = build_matrix(h, S, M)
    has = (X > 0).sum(0) > 0
    U, V = svd_embed(X)
    is_ipo = c.status.isin(IPO_STATUS).to_numpy()
    tr_e, tr_i, te = has & ~is_ipo, has & is_ipo, ~has
    mu_e = V[tr_e].mean(0)
    mu_i = V[tr_i].mean(0) if tr_i.any() else V[has].mean(0)

    Vout = V.copy()
    Vout[te] = mu_i
    F = features(S)
    Y = V.copy()
    Y[tr_e] -= mu_e
    Y[tr_i] -= mu_i
    tr = tr_e | tr_i
    g = pick_alpha(F[tr], Y[tr])
    mod = ridge_fit(F[tr], Y[tr], g)
    dev = (F[te] - mod["fm"]) @ mod["W"] + mod["ym"]
    Vout[te] = mu_i + BETA * dev

    cols = [f"d{j}" for j in range(1, K + 1)]
    sdf = pd.DataFrame(Vout, columns=cols)
    sdf.insert(0, "stock_id", S)
    mdf = pd.DataFrame(U, columns=cols)
    mdf.insert(0, "manager_id", M)
    sdf.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10g")
    mdf.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10g")

    print(f"stocks with holdings: {int(has.sum())} (established {int(tr_e.sum())}, IPO {int(tr_i.sum())}); "
          f"text-built vectors: {int(te.sum())}; ridge alpha_rel={g}")
    print(f"mean |BETA*dev| / |mu_IPO| = {np.linalg.norm(BETA * dev, axis=1).mean() / np.linalg.norm(mu_i):.3f}")
    print("wrote stocks.csv", sdf.shape, "managers.csv", mdf.shape)


if __name__ == "__main__":
    main()