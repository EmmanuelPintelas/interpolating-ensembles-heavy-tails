import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("pilots", 1)[0])
from liquid import *
from sklearn.ensemble import ExtraTreesRegressor

rng = np.random.default_rng(1)
n, m, d = 2000, 400, 2
f = lambda X: np.sin(2 * np.pi * X[:, 0]) + X[:, 1]
X = rng.uniform(size=(n, d)); Xt = rng.uniform(size=(m, d))
Ts = [1, 2, 5, 10, 20, 50, 100, 200, 500]
noises = [("a=0.7", dict(alpha=0.7, beta=0.0)), ("a=1,b=0", dict(alpha=1.0, beta=0.0)),
          ("a=1,b=1", dict(alpha=1.0, beta=1.0)), ("a=1.5", dict(alpha=1.5, beta=0.0)),
          ("a=2", dict(alpha=2.0, beta=0.0))]
sig = 0.3
reps = 3
for r in [0.2, 0.05]:
    print(f"=== ExtraTrees max_features=1, fully grown, subsample={r}")
    for name, kw in noises:
        res = {T: [] for T in Ts}
        for rep in range(reps):
            xi = rstable(kw["alpha"], kw["beta"], n, sigma=sig, rng=rng)
            # centre at the median so that the target is the conditional median
            med = np.median(rstable(kw["alpha"], kw["beta"], 200000, sigma=sig, rng=rng))
            y = f(X) + xi - med
            et = ExtraTreesRegressor(n_estimators=max(Ts), max_features=1, min_samples_leaf=1,
                                     bootstrap=(r is not None), max_samples=r, n_jobs=-1,
                                     random_state=rep).fit(X, y)
            P = np.stack([e.predict(Xt) for e in et.estimators_])  # (T, m)
            order = np.argsort(y); ys = y[order]
            pos = np.clip(np.searchsorted(ys, P), 1, n - 1)
            pos = np.where(np.abs(ys[pos - 1] - P) < np.abs(ys[pos] - P), pos - 1, pos)
            J = order[pos]
            for T in Ts:
                mean_err = P[:T].mean(0) - f(Xt)
                med_err = np.median(P[:T], axis=0) - f(Xt)
                # empirical interpolation measures W_T(x)
                Hs, La = [], []
                for k in range(m):
                    _, c = np.unique(J[:T, k], return_counts=True)
                    w = c / T
                    Hs.append(entropy(w)); La.append(liquid_mass(w, kw["alpha"]))
                res[T].append((np.median(np.abs(mean_err)), np.median(mean_err),
                               np.median(np.abs(med_err)), np.mean(Hs), np.mean(La)))
        print(f"-- noise {name}")
        for T in Ts:
            a = np.mean(res[T], axis=0)
            print(f"T={T:4d}  mean-agg MedAE={a[0]:.3f} loc={a[1]:+.3f} | median-agg MedAE={a[2]:.3f} | "
                  f"E H(W_T)={a[3]:.2f} E||W_T||_a^a={a[4]:.2f}  pred drift={(2/np.pi)*sig*kw['beta']*a[3]:+.3f}")
