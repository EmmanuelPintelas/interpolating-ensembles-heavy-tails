"""E3: minimax rates. Infinite bagged 1-NN ensembles (exact rank weights) aggregated by the mean
("liquid") and by the median ("solid"), at the worst-case Hoelder function f(x)=||x-x0||^s."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(11)
s = 1.0
alphas = [(0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.3, 0.0), (1.6, 0.0), (2.0, 0.0)]
ns = [1000, 3000, 10000, 30000, 100000, 300000]
R = 300
res = {}
t0 = time.time()
for d in [1, 2]:
    x0 = 0.5 * np.ones(d)
    for (a, b) in alphas:
        key = f"d{d}_a{a}_b{b}"
        medxi = np.median(rstable(a, b, 10**6, rng=rng))
        rows = []
        for n in ns:
            rgrid = np.unique(np.clip(np.geomspace(3.0 / n, 0.5, 28), 1.0 / n, 0.5))
            err_mean = np.zeros((R, len(rgrid))); err_med = np.zeros((R, len(rgrid)))
            for rep in range(R):
                X = rng.uniform(size=(n, d))
                Dst = np.sqrt(((X - x0) ** 2).sum(1))
                o = np.argsort(Dst)
                fx = Dst[o] ** s                                  # f(X_(j)) - f(x0), f(x0) = 0
                y = fx + rstable(a, b, n, rng=rng) - medxi      # median-centred noise
                j = np.arange(n)
                p = np.argsort(y); ys = y[p]
                for k, r in enumerate(rgrid):
                    w = np.exp(j * np.log1p(-r)); w /= w.sum()
                    err_mean[rep, k] = w @ y
                    c = np.cumsum(w[p])
                    err_med[rep, k] = ys[min(np.searchsorted(c, 0.5), n - 1)]
            mm = np.median(np.abs(err_mean), 0); md = np.median(np.abs(err_med), 0)
            q9m = np.quantile(np.abs(err_mean), 0.9, 0); q9d = np.quantile(np.abs(err_med), 0.9, 0)
            rows.append(dict(n=n, r=rgrid.tolist(), medabs_mean=mm.tolist(), medabs_median=md.tolist(),
                             q90_mean=q9m.tolist(), q90_median=q9d.tolist()))
            print(f"{key} n={n:6d} best mean={mm.min():.4f} (r={rgrid[mm.argmin()]:.2e})  "
                  f"best median={md.min():.4f} (r={rgrid[md.argmin()]:.2e})  t={time.time()-t0:.0f}s", flush=True)
        res[key] = rows
        with open(os.path.join(OUT, "e3_rates.json"), "w") as fh:
            json.dump(res, fh)
print("done", time.time() - t0)
