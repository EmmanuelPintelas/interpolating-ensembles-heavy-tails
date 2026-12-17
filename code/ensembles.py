"""Label-independent ensembles of copying learners: copy-index matrices J (T x m).

J[t, k] = index of the training point whose label member t copies at query k.
"""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def forest_copy_indices(X, Q, T, subsample=None, seed=0, n_jobs=-1):
    """Totally randomised fully grown trees (one random feature, uniform threshold per split).
    Labels are the indices themselves, so each tree predicts the copied index exactly."""
    n = X.shape[0]
    et = ExtraTreesRegressor(n_estimators=T, max_features=1, min_samples_leaf=1, min_samples_split=2,
                             bootstrap=subsample is not None, max_samples=subsample,
                             n_jobs=n_jobs, random_state=seed)
    et.fit(X, np.arange(n, dtype=float))
    J = np.stack([e.predict(Q) for e in et.estimators_])
    return np.rint(J).astype(np.int64)


def neighbour_ranks(X, Q, K):
    """Indices of the K nearest training points of each query, sorted by distance; and distances."""
    D = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    K = min(K, X.shape[0])
    part = np.argpartition(D, K - 1, axis=1)[:, :K]
    dpart = np.take_along_axis(D, part, 1)
    o = np.argsort(dpart, axis=1)
    return np.take_along_axis(part, o, 1), np.take_along_axis(dpart, o, 1)


def bagged_nn_copy_indices(ranks, n, T, r, rng):
    """Members: 1-NN on a Bernoulli(r) subsample (resampled until non-empty within the K ranks)."""
    m, K = ranks.shape
    J = np.empty((T, m), np.int64)
    for t in range(T):
        mask = rng.random(n) < r
        inc = mask[ranks]                       # (m, K)
        first = inc.argmax(axis=1)
        none = ~inc.any(axis=1)
        first[none] = K - 1                     # negligible-probability fallback
        J[t] = ranks[np.arange(m), first]
    return J


def shepard_copy_indices(ranks, dists, T, kappa, rng):
    """Members: random-metric 1-NN, argmin_i E_i d_i^kappa (exponential race) restricted to K ranks."""
    m, K = ranks.shape
    logd = np.log(np.maximum(dists, 1e-300))
    J = np.empty((T, m), np.int64)
    for t in range(T):
        E = rng.exponential(size=(m, K))
        J[t] = ranks[np.arange(m), np.argmin(np.log(E) + kappa * logd, axis=1)]
    return J


def weights_from_J(J, n):
    """Empirical interpolation measures W_T(x) for every prefix length is costly; this returns the
    full-T weights (m x n) as a dense array for moderate sizes."""
    T, m = J.shape
    W = np.zeros((m, n))
    np.add.at(W, (np.repeat(np.arange(m), T), J.T.ravel()), 1.0 / T)
    return W


def prefix_profiles(J, alpha_list, Ts):
    """For each prefix length T in Ts and each query: liquid masses sum W^a (a in alpha_list) and entropy."""
    out = {T: {"H": [], **{a: [] for a in alpha_list}} for T in Ts}
    m = J.shape[1]
    for k in range(m):
        col = J[:, k]
        for T in Ts:
            _, c = np.unique(col[:T], return_counts=True)
            w = c / T
            out[T]["H"].append(float(-(w * np.log(w)).sum()))
            for a in alpha_list:
                out[T][a].append(float((w ** a).sum()))
    return out
