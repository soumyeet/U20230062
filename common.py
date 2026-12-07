"""common.py - shared loaders. Put next to the hw4 'data/' folder (or set DATA_DIR)."""
import os
import numpy as np
import pandas as pd

def _find_data_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.environ.get("DATA_DIR"),
             os.path.join(here, "data"), os.path.join(here, "hw4", "data"),
             os.path.join(os.getcwd(), "data"), os.path.join(os.getcwd(), "hw4", "data")]
    for p in cands:
        if p and os.path.exists(os.path.join(p, "holdings.csv")):
            return p
    raise FileNotFoundError(
        "Can't find data/holdings.csv. Put the 'data' folder (from hw4.zip) next to common.py, "
        "or set DATA_DIR=/full/path/to/data. Searched: " + ", ".join(p for p in cands if p))

DATA_DIR = _find_data_dir()
CUTOFF = "2026-03-02"          # handout: only holdings public by this date
K = 16
SEED = 0

def load():
    h = pd.read_csv(f"{DATA_DIR}/holdings.csv")
    c = pd.read_csv(f"{DATA_DIR}/companies.csv", keep_default_na=False)   # blank ticker / "NA" stay strings
    m = pd.read_csv(f"{DATA_DIR}/manager_info.csv")
    f = pd.read_csv(f"{DATA_DIR}/filings.csv")
    h = h[h.filing_date <= CUTOFF].copy()          # hard cutoff, always applied
    return h, c, m, f

def build_matrix(h, stocks, managers, asof, quarters=None, weight="log"):
    """Investor x stock matrix using ONLY rows public by `asof` (filing_date <= asof).
    Later quarters count more (recency weighting). Returns dense ndarray (n_mgr, n_stock)."""
    d = h[h.filing_date <= asof]
    if quarters is not None:
        d = d[d.quarter_end.isin(quarters)]
    qs = sorted(d.quarter_end.unique())
    w = {q: 0.5 ** (len(qs) - 1 - i) for i, q in enumerate(qs)}   # newest=1, then 0.5, 0.25...
    mi = {x: i for i, x in enumerate(managers)}
    si = {x: j for j, x in enumerate(stocks)}
    X = np.zeros((len(managers), len(stocks)))
    for r in d.itertuples(index=False):
        v = 1.0 if weight == "binary" else np.log1p(r.value_usd)
        X[mi[r.manager_id], si[r.stock_id]] += w[r.quarter_end] * v
    return X

def auc(scores, labels):
    """Rank AUC, ties = 0.5. Returns nan if only one class."""
    from scipy.stats import rankdata
    labels = np.asarray(labels, bool); n1 = labels.sum(); n0 = (~labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(scores)
    return (r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def cosine_matrix(A, B):
    na = np.linalg.norm(A, axis=1, keepdims=True); nb = np.linalg.norm(B, axis=1, keepdims=True)
    A = A / np.where(na == 0, 1, na)      # zero vector -> cosine 0 (not NaN)
    B = B / np.where(nb == 0, 1, nb)
    return A @ B.T