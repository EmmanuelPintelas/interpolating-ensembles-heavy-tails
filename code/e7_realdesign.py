"""E7: theory-specific, per-query tests on real covariate designs, with a skewed finite-variance control.

For six regression benchmarks we keep the real covariates (duplicated rows removed), grow 1024 label-independent
trees (one uniformly drawn coordinate per split, max_features = 1, each on a bootstrap sample of fraction 0.2,
fully grown) and inject noise into the training labels. The weights of every tree at every query are read off its
leaf exactly, so the noise part of the T-tree mean forest at a query x is N_T(x) = sum_i W_{T,i}(x) xi_i with the
forest's own weights W_T(x). For every query and every T we compare,
over R independent noise draws,
  (1) spread:   IQR(N_T(x)) / IQR(xi)  against  Lambda_alpha(W_T(x))^{1/alpha}      (symmetric alpha = 0.7, 1.5),
  (2) location: med(N_T(x)) - med(xi)  against  theta * H(W_T(x)), theta = 2 sigma beta / pi   (alpha = 1, beta = 1),
  (3) control:  the same location statistic for the finite-variance skewed noise 0.5 (exp(1.5 Z) - 1), which is
                bounded by E xi - med xi instead of growing linearly in the entropy.
theta is also estimated from held-out residuals of the median forest (quantile matching of S_1(sigma, beta, m)).
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import rstable, entropy, liquid_mass
from sklearn.datasets import fetch_openml, fetch_california_housing
from sklearn.tree import ExtraTreeRegressor
import scipy.sparse as sp
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "openml")
rng = np.random.default_rng(23)
SIG = 0.5
Ts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
R = 300          # noise replicates
M = 400          # queries for the per-query tests
M_RES = 3000     # held-out points for the residual fit


def load(name):
    if name == "california":
        b = fetch_california_housing(data_home=DATA); return b.data, b.target
    ids = {"kin8nm": 189, "cpu_act": 197, "elevators": 216, "wine_quality": 287, "house_16H": 574}
    b = fetch_openml(data_id=ids[name], data_home=DATA, as_frame=True, parser="auto")
    Xf = b.data.copy()
    for c in Xf.columns:
        if str(Xf[c].dtype) in ("category", "object"):
            Xf[c] = Xf[c].astype("category").cat.codes
    return Xf.to_numpy(float), np.asarray(b.target, float)


def lognormal_noise(size, rng):
    return SIG * (np.exp(1.5 * rng.standard_normal(size)) - 1.0)          # median 0, all moments finite


def draw(kind, size, rng):
    if kind == "sym0.7":
        return rstable(0.7, 0.0, size, sigma=SIG, rng=rng)
    if kind == "sym1.5":
        return rstable(1.5, 0.0, size, sigma=SIG, rng=rng)
    if kind == "skew1":
        return rstable(1.0, 1.0, size, sigma=SIG, rng=rng)
    return lognormal_noise(size, rng)


# quantile table of S_1(1, beta, 0) for quantile matching of (sigma, beta, location)
qgrid = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
beta_grid = np.linspace(-1, 1, 81)
std_q = np.array([np.quantile(rstable(1.0, b, 400000, rng=np.random.default_rng(1)), qgrid) for b in beta_grid])


def fit_stable1(res):
    """Quantile matching of S_1(sigma, beta, m); uses S_1(s, b, m) = s Z_b + m + (2/pi) b s log s."""
    q = np.quantile(res, qgrid)
    best = None
    for k, b in enumerate(beta_grid):
        A = np.stack([std_q[k], np.ones_like(qgrid)], 1)
        coef, *_ = np.linalg.lstsq(A, q, rcond=None)
        s, c = coef
        if s <= 0:
            continue
        err = np.sum((A @ coef - q) ** 2)
        if best is None or err < best[0]:
            best = (err, s, b, c - (2 / np.pi) * b * s * np.log(s))
    return best[1], best[2], best[3]


def hill(res, frac=0.05):
    a = np.sort(np.abs(res))[::-1]
    k = max(int(frac * len(a)), 10)
    return float(1.0 / np.mean(np.log(a[:k] / a[k])))


def weighted_median(v, w):
    o = np.argsort(v); c = np.cumsum(w[o])
    return v[o][min(np.searchsorted(c, 0.5 * c[-1]), len(v) - 1)]


def iqr(a, axis=None):
    q = np.quantile(a, [0.25, 0.75], axis=axis)
    return q[1] - q[0]


res = {}
t0 = time.time()
ref = {k: draw(k, 2_000_000, np.random.default_rng(5)) for k in ["sym0.7", "sym1.5", "skew1", "lognormal"]}
for name in ["california", "kin8nm", "cpu_act", "elevators", "wine_quality", "house_16H"]:
    X, y = load(name)
    keep = np.isfinite(X).all(1) & np.isfinite(y); X, y = X[keep], y[keep]
    _, first = np.unique(X, axis=0, return_index=True); first = np.sort(first)
    n_dup = len(y) - len(first); X, y = X[first], y[first]
    if len(y) > 12000:
        sel = rng.choice(len(y), 12000, replace=False); X, y = X[sel], y[sel]
    X = (X - X.mean(0)) / (X.std(0) + 1e-12); y = (y - y.mean()) / y.std()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    n = len(ytr)
    # Totally randomized trees, one per bootstrap sample (fraction 0.2), grown with ExtraTreeRegressor(max_features=1).
    # The weights of each tree at a query are read off its leaf exactly: the bootstrap counts of the training points
    # in the leaf, normalized. Leaves almost always hold one distinct point (a copying learner); in the rare leaves
    # where scikit-learn stops early, the tree averages, which is still a label-independent nonnegative smoother.
    m_res = min(M_RES, len(yte))
    Xq = Xte[:m_res]
    nb = int(round(0.2 * n))
    rb = np.random.default_rng(1000)
    rows, cols, vals, tid = [], [], [], []
    n_multi = 0; n_leaves = 0
    for t in range(max(Ts)):
        idx = rb.integers(0, n, nb)
        tree = ExtraTreeRegressor(max_features=1, random_state=t).fit(Xtr[idx], idx.astype(float))
        lt = tree.apply(Xtr[idx]); lq = tree.apply(Xq)
        uk, cnt = np.unique(lt.astype(np.int64) * n + idx, return_counts=True)
        leaf_of, tr_of = uk // n, uk % n
        ul, inv = np.unique(leaf_of, return_inverse=True)
        tot = np.bincount(inv, weights=cnt)
        w = cnt / tot[inv]
        start = np.searchsorted(leaf_of, ul, "left"); stop = np.searchsorted(leaf_of, ul, "right")
        n_leaves += len(ul); n_multi += int(np.sum(stop - start > 1))
        pos = np.searchsorted(ul, lq)
        assert np.all(ul[pos] == lq)
        lens = stop[pos] - start[pos]
        q_rep = np.repeat(np.arange(m_res), lens)
        offs = np.repeat(start[pos], lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        rows.append(q_rep); cols.append(tr_of[offs]); vals.append(w[offs]); tid.append(np.full(len(offs), t))
    rows, cols, vals, tid = (np.concatenate(v) for v in (rows, cols, vals, tid))
    WT = {}
    for T in Ts:
        mk = tid < T
        WT[T] = sp.csr_matrix((vals[mk] / T, (rows[mk], cols[mk])), shape=(m_res, n))
    def rowsum(A):
        return np.asarray(A.sum(1)).ravel()
    lam07 = np.stack([rowsum(WT[T][:M].power(0.7)) ** (1 / 0.7) for T in Ts])
    lam15 = np.stack([rowsum(WT[T][:M].power(1.5)) ** (1 / 1.5) for T in Ts])
    Hm = []
    for T in Ts:
        A = WT[T][:M].copy(); A.data = -A.data * np.log(A.data); Hm.append(rowsum(A))
    Hm = np.stack(Hm)
    out = {"n_train": int(n), "d": int(X.shape[1]), "duplicates_removed": int(n_dup), "n_resid": int(m_res), "frac_multi_leaves": n_multi / n_leaves,
           "H_mean": [float(h) for h in Hm.mean(1)], "Ts": Ts}
    for kind in ["sym0.7", "sym1.5", "skew1", "lognormal"]:
        Xi = draw(kind, (R, n), rng)
        N = np.stack([(WT[T][:M] @ Xi.T).T for T in Ts], axis=1)          # (R, len(Ts), M)
        rec = {}
        if kind in ("sym0.7", "sym1.5"):
            pred = lam07 if kind == "sym0.7" else lam15
            emp = iqr(N, axis=0) / iqr(ref[kind])                  # (len(Ts), M)
            lr = np.log(emp / pred)
            rec["pred_ratio_median"] = [float(v) for v in np.median(pred, 1)]
            rec["emp_ratio_median"] = [float(v) for v in np.median(emp, 1)]
            rec["logratio_q10_q50_q90"] = [float(v) for v in np.quantile(lr[1:], [0.1, 0.5, 0.9])]
            # sampling spread of the same statistic when the prediction is exactly true (T = 1, ratio = 1)
            rec["logratio_T1_q10_q90"] = [float(v) for v in np.quantile(lr[0], [0.1, 0.9])]
            # scatter sample for the figure: 60 queries x all T
            rec["scatter_pred"] = pred[:, :60].tolist(); rec["scatter_emp"] = emp[:, :60].tolist()
        else:
            loc = np.median(N, axis=0) - np.median(ref[kind])          # (len(Ts), M)
            h = Hm.ravel(); l = loc.ravel()
            slope = float(h @ l / (h @ h))
            rec["loc_mean"] = [float(v) for v in loc.mean(1)]
            rec["slope_through_origin"] = slope
            rec["r2_linear"] = float(1 - np.sum((l - slope * h) ** 2) / np.sum((l - l.mean()) ** 2))
            rec["scatter_H"] = Hm[:, :60].tolist(); rec["scatter_loc"] = loc[:, :60].tolist()
            # residual-based estimate of theta: median forest on noisy labels, noisy held-out labels
            xi_tr = draw(kind, n, rng)
            Wf = WT[max(Ts)]; lab = ytr + xi_tr
            fmed = np.array([weighted_median(lab[Wf.indices[Wf.indptr[q]:Wf.indptr[q + 1]]],
                                             Wf.data[Wf.indptr[q]:Wf.indptr[q + 1]]) for q in range(m_res)])
            resid = yte[:m_res] + draw(kind, m_res, rng) - fmed
            s_hat, b_hat, _ = fit_stable1(resid)
            rec["sigma_hat"], rec["beta_hat"] = float(s_hat), float(b_hat)
            rec["theta_hat"] = float(2 * s_hat * b_hat / np.pi)
            rec["hill_alpha_resid"] = hill(resid)
            rec["mean_minus_median"] = float(np.mean(ref[kind]) - np.median(ref[kind])) if kind == "lognormal" else None
        out[kind] = rec
        show = {k: (np.round(v, 3).tolist() if isinstance(v, list) else (round(v, 3) if isinstance(v, float) else v))
                for k, v in rec.items() if k in ("logratio_q10_q50_q90", "logratio_T1_q10_q90", "slope_through_origin",
                                                 "r2_linear", "theta_hat", "hill_alpha_resid")}
        print(name, kind, show, f"t={time.time()-t0:.0f}s", flush=True)
    print(name, "fraction of leaves with more than one distinct point:", round(n_multi / n_leaves, 6), flush=True)
    res[name] = out
    with open(os.path.join(OUT, "e7_realdesign.json"), "w") as fh:
        json.dump(res, fh, indent=1)
print("done", time.time() - t0)
