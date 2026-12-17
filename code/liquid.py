"""Core utilities for the liquid-ensembles experiments.

Stable laws use the Samorodnitsky--Taqqu parametrisation S_alpha(sigma, beta, mu)
(Nolan's S1), simulated by the Chambers--Mallows--Stuck method (Weron 1996).
"""
import numpy as np
from scipy.special import gamma as Gamma, digamma


# ---------------------------------------------------------------- stable laws
def rstable(alpha, beta=0.0, size=1, sigma=1.0, rng=None):
    """Draw S_alpha(sigma, beta, 0) variables (ST / S1 parametrisation)."""
    rng = np.random.default_rng() if rng is None else rng
    V = rng.uniform(-np.pi / 2, np.pi / 2, size)
    W = rng.exponential(1.0, size)
    if abs(alpha - 1.0) > 1e-12:
        t = beta * np.tan(np.pi * alpha / 2)
        B = np.arctan(t) / alpha
        S = (1 + t * t) ** (1 / (2 * alpha))
        X = S * np.sin(alpha * (V + B)) / np.cos(V) ** (1 / alpha) * \
            (np.cos(V - alpha * (V + B)) / W) ** ((1 - alpha) / alpha)
        return sigma * X
    X = (2 / np.pi) * ((np.pi / 2 + beta * V) * np.tan(V) -
                       beta * np.log((np.pi / 2) * W * np.cos(V) / (np.pi / 2 + beta * V)))
    return sigma * X + (2 / np.pi) * beta * sigma * np.log(sigma)


def rnoise(kind, size, rng, **kw):
    """Noise families used in the experiments (all have median ~ location 0 when symmetric)."""
    if kind == "stable":
        return rstable(kw["alpha"], kw.get("beta", 0.0), size, kw.get("sigma", 1.0), rng)
    if kind == "gauss":
        return kw.get("sigma", 1.0) * rng.standard_normal(size)
    if kind == "student":
        return kw.get("sigma", 1.0) * rng.standard_t(kw["df"], size)
    if kind == "pareto_sym":  # symmetric Pareto with tail index a: P(|X|>t) = t^-a, t>=1
        a = kw["alpha"]
        return rng.choice([-1.0, 1.0], size) * (rng.pareto(a, size) + 1.0) * kw.get("sigma", 1.0)
    raise ValueError(kind)


# ------------------------------------------------------------ liquid profile
def liquid_mass(W, p, axis=-1):
    """sum_i W_i^p (zeros ignored)."""
    W = np.asarray(W, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where(W > 0, np.abs(W) ** p, 0.0)
    return V.sum(axis=axis)


def entropy(W, axis=-1):
    W = np.asarray(W, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        V = np.where(W > 0, -W * np.log(W), 0.0)
    return V.sum(axis=axis)


def ribe(a):
    """Ribe's quasi-linear function F(a) = sum a log|a| - (sum a) log|sum a|."""
    a = np.asarray(a, float)
    s = a.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(a != 0, a * np.log(np.abs(a)), 0.0).sum()
    return t - (s * np.log(abs(s)) if s != 0 else 0.0)


# ------------------------------------------------ Poisson--Dirichlet constants
def pd_moment(p, a):
    """E sum_j W_j^p for W ~ PD(a, 0), p > a."""
    return Gamma(p - a) / (Gamma(p) * Gamma(1 - a))


def pd_entropy(a):
    """E H(W) for W ~ PD(a, 0)."""
    return digamma(1.0) - digamma(1.0 - a)


# ------------------------------------------------------------- aggregation
def weighted_quantile(values, weights, tau=0.5):
    """Row-wise weighted tau-quantile: inf{m : sum_i w_i 1[v_i <= m] >= tau}."""
    values = np.atleast_2d(values)
    weights = np.atleast_2d(weights)
    idx = np.argsort(values, axis=1)
    v = np.take_along_axis(values, idx, 1)
    w = np.take_along_axis(weights, idx, 1)
    c = np.cumsum(w, axis=1) / w.sum(axis=1, keepdims=True)
    k = (c < tau - 1e-12).sum(axis=1)
    k = np.minimum(k, v.shape[1] - 1)
    return v[np.arange(v.shape[0]), k]


# ------------------------------------------------ canonical ensemble weights
def bagged_nn_rank_weights(n, r):
    """Infinite Bernoulli(r)-subsampled 1-NN ensemble: weight of the j-th nearest neighbour,
    conditioned on a non-empty subsample."""
    j = np.arange(1, n + 1)
    w = r * (1 - r) ** (j - 1)
    return w / w.sum()


def shepard_weights(D, kappa):
    """Infinite random-metric 1-NN ensemble (Gumbel-max) = Shepard weights D^-kappa (row-normalised).
    D: (m, n) distances. Uses log-sum-exp for stability."""
    L = -kappa * np.log(np.maximum(D, 1e-300))
    L -= L.max(axis=1, keepdims=True)
    W = np.exp(L)
    return W / W.sum(axis=1, keepdims=True)
