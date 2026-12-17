"""E9: the Poisson-Dirichlet limit law of Shepard interpolation under general (non-stable) noise.

Theorem (general-noise limit): if E|xi|^p < infinity for some p > a = d/kappa, then the noise part of Shepard's
interpolant at x converges in law to sum_j P_j xi_j with P ~ PD(a, 0) independent of i.i.d. xi_j.
We compare, at the centre of [0,1]^2, the law of sum_i W_i xi_i over R independent designs (n points) with
the law of sum_j P_j xi_j (Poisson representation of PD(a,0), J terms, expected tail added to the normaliser
and the tail's noise replaced by its mean), for three noise laws with very different shapes:
  lognormal 0.5(exp(1.5 Z) - 1) (skewed, finite variance), Student t_1.5 (symmetric, infinite variance),
  and Exp(1) - log 2 (skewed, light tail), all with median 0.
As a reference we also report the distance to the law of a single noise variable (the 1-NN limit).
"""
import json, os, sys, time
import numpy as np
from scipy.stats import ks_2samp

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(41)
d = 2
x0 = 0.5 * np.ones(d)
R = 4000
NLIM = 40000
J = 5000
QQ = [0.05, 0.25, 0.5, 0.75, 0.95]


def draw(kind, size):
    if kind == "lognormal":
        return 0.5 * (np.exp(1.5 * rng.standard_normal(size)) - 1.0)
    if kind == "t1.5":
        return rng.standard_t(1.5, size)
    return rng.exponential(1.0, size) - np.log(2.0)


MEAN = {"lognormal": 0.5 * (np.exp(1.125) - 1.0), "t1.5": 0.0, "exp": 1.0 - np.log(2.0)}
kinds = ["lognormal", "t1.5", "exp"]


def pd_limit(a, kind, size, batch=2000):
    out = []
    for b0 in range(0, size, batch):
        m = min(batch, size - b0)
        G = np.cumsum(rng.exponential(1.0, (m, J)), axis=1)
        V = G ** (-1.0 / a)
        tail = G[:, -1] ** (1 - 1.0 / a) / (1.0 / a - 1.0)          # E sum_{j>J} Gamma_j^{-1/a} given Gamma_J
        S = V.sum(1) + tail
        out.append((V * draw(kind, (m, J))).sum(1) / S + MEAN[kind] * tail / S)
    return np.concatenate(out)


res = {}
t0 = time.time()
for ratio in [1.5, 2.0, 3.0]:
    kappa = ratio * d
    a = d / kappa
    lim = {k: pd_limit(a, k, NLIM) for k in kinds}
    single = {k: draw(k, NLIM) for k in kinds}
    for n in [10 ** 4, 10 ** 5, 10 ** 6]:
        N = {k: np.empty(R) for k in kinds}
        lam2 = np.empty(R)
        for rep in range(R):
            X = rng.uniform(size=(n, d))
            w = ((X - x0) ** 2).sum(1) ** (-kappa / 2)
            w /= w.sum()
            lam2[rep] = (w ** 2).sum()
            for k in kinds:
                N[k][rep] = w @ draw(k, n)
        for k in kinds:
            key = f"ratio{ratio}_n{n}_{k}"
            ks = ks_2samp(N[k], lim[k])
            ks1 = ks_2samp(N[k], single[k])
            res[key] = dict(a=a, n=n, noise=k, ks_limit=float(ks.statistic), p_limit=float(ks.pvalue),
                            ks_single=float(ks1.statistic), q_emp=np.quantile(N[k], QQ).tolist(),
                            q_lim=np.quantile(lim[k], QQ).tolist(), q_single=np.quantile(single[k], QQ).tolist(),
                            mean_lam2=float(lam2.mean()))
            print(key, f"KS(limit)={ks.statistic:.4f} (p={ks.pvalue:.2f})  KS(single)={ks1.statistic:.3f}",
                  "q_emp", np.round(res[key]["q_emp"], 3), "q_lim", np.round(res[key]["q_lim"], 3),
                  f"t={time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(OUT, "e9_pd_general_noise.json"), "w") as fh:
            json.dump(res, fh, indent=1)
print("done", time.time() - t0)
