"""E1: exactness of the liquid transfer law, the Ribe realisation and the Poisson--Dirichlet law."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(2026)
res = {}

# (a) Ribe realisation: Z_N = (N log N)^-1 sum_{i<=N} xi_i  ->  2 sigma beta / pi  (sigma = 1)
ribe_rows = []
for beta in [0.5, 1.0]:
    for N in [10**k for k in range(1, 7)]:
        reps = 400 if N <= 10**5 else 60
        Z = np.array([rstable(1.0, beta, N, rng=rng).sum() for _ in range(reps)]) / (N * np.log(N))
        q = np.percentile(Z, [10, 25, 50, 75, 90])
        # exact law: Z = xi/log N + 2 beta/pi  =>  median = med(xi)/log N + 2 beta/pi
        medxi = np.median(rstable(1.0, beta, 10**6, rng=rng))
        ribe_rows.append(dict(beta=beta, N=N, q=q.tolist(), exact_median=medxi / np.log(N) + 2 * beta / np.pi))
res["ribe"] = ribe_rows

# (b) entropic drift for arbitrary weight vectors: location(sum W xi) - location(xi) = (2/pi) beta H(W)
drift_rows = []
for trial in range(60):
    n = int(rng.integers(2, 400))
    conc = 10 ** rng.uniform(-2, 1)
    W = rng.dirichlet(conc * np.ones(n))
    beta = 1.0
    S = rstable(1.0, beta, (20000, n), rng=rng) @ W
    xi = rstable(1.0, beta, 200000, rng=rng)
    drift_rows.append(dict(H=float(entropy(W)), shift=float(np.median(S) - np.median(xi)),
                           pred=float(2 / np.pi * beta * entropy(W))))
res["drift"] = drift_rows

# (c) liquid transfer for alpha != 1: quantiles of (sum W xi)/||W||_alpha equal quantiles of xi
transfer_rows = []
for alpha in [0.5, 0.8, 1.5]:
    for trial in range(10):
        n = int(rng.integers(2, 300))
        W = rng.dirichlet(10 ** rng.uniform(-2, 1) * np.ones(n))
        s = liquid_mass(W, alpha) ** (1 / alpha)
        S = rstable(alpha, 0.5, (20000, n), rng=rng) @ W / s
        xi = rstable(alpha, 0.5, 200000, rng=rng)
        qq = [0.1, 0.25, 0.5, 0.75, 0.9]
        transfer_rows.append(dict(alpha=alpha, scale=float(s), qS=np.quantile(S, qq).tolist(),
                                  qxi=np.quantile(xi, qq).tolist()))
res["transfer"] = transfer_rows

# (d) Poisson--Dirichlet law of Shepard (random-metric 1-NN ensemble) weights
pd_rows = []
for d in [1, 2, 5]:
    for n in [2000, 20000]:
        X = rng.uniform(size=(n, d))
        Q = rng.uniform(size=(300, d))          # whole cube, including boundary regions
        D = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        for ratio in [1.25, 1.5, 2.0, 3.0, 5.0]:
            kappa, a = ratio * d, 1 / ratio
            W = shepard_weights(D, kappa)
            row = dict(d=d, n=n, ratio=ratio)
            for p in [1.5, 2.0, 3.0]:
                row[f"m{p}"] = float(liquid_mass(W, p).mean()); row[f"pd{p}"] = float(pd_moment(p, a))
            row["H"] = float(entropy(W).mean()); row["pdH"] = float(pd_entropy(a))
            pd_rows.append(row)
res["pd"] = pd_rows

with open(os.path.join(OUT, "e1_exactness.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("ribe:", [(r["beta"], r["N"], round(r["q"][2], 3), round(r["exact_median"], 3)) for r in ribe_rows])
dr = np.array([[r["shift"], r["pred"]] for r in drift_rows])
print("drift: max|shift-pred| =", np.abs(dr[:, 0] - dr[:, 1]).max(), " corr =", np.corrcoef(dr.T)[0, 1])
tr = np.array([np.array(r["qS"]) - np.array(r["qxi"]) for r in transfer_rows])
print("transfer: max quantile gap =", np.abs(tr).max())
for r in pd_rows:
    print(r)
