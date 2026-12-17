"""E8: rates at fixed theoretical schedules, noise in the normal domain of attraction (Student t), and the
data-driven choice of the subsampling rate for the median aggregate by intersecting weighted-quantile
confidence intervals (Theorem on adaptive median aggregation).

Worst-case Hoelder function f(x) = ||x - x0|| (s = 1) at the centre x0 of [0,1]^d; infinite subsampled 1-NN
ensemble with exact rank weights. Mean aggregate: r = n^{-s a/(s a + d(a-1))} for tail index a in (1, 2] (a = 2 for finite variance), and the
median schedule r = n^{-2s/(2s+d)} for a <= 1 (where the mean aggregate does not converge at all).
Median aggregate: r = n^{-2s/(2s+d)}. Adaptive rule: dyadic grid r_k = 2^{-k}, k = 1..K (r_K >= 1/n), intervals
I_k = [Q_k(1/2 - lam s_k), Q_k(1/2 + lam s_k)], s_k = ||W_k||_2, k_hat = last k with I_1 cap ... cap I_k nonempty,
output = midpoint of the final intersection (the weighted median at k_hat if it is unbounded). lam = sqrt(2 log(6 K n)) (theory) and lam = 1.
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import rstable

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(31)
s = 1.0
ns = [1000, 3000, 10000, 30000, 100000, 300000]
R = 300
laws = [("stable", 0.7, 0.0), ("stable", 1.0, 0.0), ("stable", 1.0, 1.0), ("stable", 1.3, 0.0), ("stable", 1.6, 0.0),
        ("stable", 2.0, 0.0), ("student", 0.8, None), ("student", 1.5, None), ("student", 3.0, None)]


def noise(kind, a, b, size, med):
    if kind == "stable":
        return rstable(a, b, size, rng=rng) - med
    return rng.standard_t(a, size)


def geo(n, r):
    w = np.exp(np.arange(n) * np.log1p(-r))
    return w / w.sum()


ONLY = [x.split('=', 1)[1] for x in sys.argv[1:] if x.startswith('only=')]
res = json.load(open(os.path.join(OUT, 'e8_rates_doa_lepski.json'))) if ONLY else {}
t0 = time.time()
for d in [1, 2]:
    x0 = 0.5 * np.ones(d)
    for kind, a, b in laws:
        key = f"d{d}_{kind}_a{a}" + (f"_b{b}" if kind == "stable" else "")
        if ONLY and key.split('_', 1)[1] not in ONLY:
            continue
        med = float(np.median(rstable(a, b, 10 ** 6, rng=np.random.default_rng(3)))) if kind == "stable" else 0.0
        rows = []
        for n in ns:
            r_med = n ** (-2 * s / (2 * s + d))
            ae = min(a, 2.0)                                         # finite variance: Gaussian schedule
            r_mean = n ** (-s * ae / (s * ae + d * (ae - 1))) if a > 1 else r_med
            wm, wd = geo(n, r_mean), geo(n, r_med)
            K = int(np.floor(np.log2(n)))
            grid = 2.0 ** (-np.arange(1, K + 1))                     # r_1 = 1/2 > ... > r_K >= 1/n
            Wk = np.stack([geo(n, r) for r in grid])
            sk = np.sqrt((Wk ** 2).sum(1))
            lams = {"theory": np.sqrt(2 * np.log(6 * K * n)), "one": 1.0}
            E = {k: [] for k in ["mean", "median", "ici_theory", "ici_one", "dyadic"]}
            rsel = {"theory": [], "one": []}
            for rep in range(R):
                X = rng.uniform(size=(n, d))
                D = np.sqrt(((X - x0) ** 2).sum(1)); o = np.argsort(D)
                y = D[o] ** s + noise(kind, a, b, n, med)
                p = np.argsort(y); ys = y[p]
                E["mean"].append(wm @ y)
                c = np.cumsum(wd[p]); E["median"].append(ys[min(np.searchsorted(c, 0.5), n - 1)])
                C = np.cumsum(Wk[:, p], axis=1)                       # (K, n) weighted CDFs at sorted labels

                def Q(k, tau):
                    if tau <= 0:
                        return -np.inf
                    if tau >= 1:
                        return np.inf
                    return ys[min(np.searchsorted(C[k], tau), n - 1)]
                Mk = np.array([Q(k, 0.5) for k in range(K)])
                E["dyadic"].append(Mk)
                for name, lam in lams.items():
                    lo, hi, kh, Lsel, Usel = -np.inf, np.inf, 0, -np.inf, np.inf
                    for k in range(K):
                        lo = max(lo, Q(k, 0.5 - lam * sk[k])); hi = min(hi, Q(k, 0.5 + lam * sk[k]))
                        if lo > hi:
                            break
                        kh, Lsel, Usel = k, lo, hi
                    bounded = np.isfinite(Lsel) and np.isfinite(Usel)
                    E["ici_" + name].append(0.5 * (Lsel + Usel) if bounded else Mk[kh])
                    rsel[name].append(grid[kh])
            row = dict(n=n, r_med=float(r_med), r_mean=float(r_mean), K=K, lam_theory=float(lams["theory"]))
            for k in ["mean", "median", "ici_theory", "ici_one"]:
                e = np.abs(np.array(E[k]))
                row["medabs_" + k] = float(np.median(e)); row["q90_" + k] = float(np.quantile(e, 0.9))
            dy = np.median(np.abs(np.array(E["dyadic"])), 0)
            row["medabs_dyadic_oracle"] = float(dy.min()); row["r_dyadic_oracle"] = float(grid[dy.argmin()])
            row["r_sel_theory_median"] = float(np.median(rsel["theory"])); row["r_sel_one_median"] = float(np.median(rsel["one"]))
            rows.append(row)
            print(f"{key} n={n:6d} mean={row['medabs_mean']:.4f} median={row['medabs_median']:.4f} "
                  f"ici(th)={row['medabs_ici_theory']:.4f} ici(1)={row['medabs_ici_one']:.4f} "
                  f"oracle={row['medabs_dyadic_oracle']:.4f} t={time.time()-t0:.0f}s", flush=True)
        res[key] = rows
        with open(os.path.join(OUT, "e8_rates_doa_lepski.json"), "w") as fh:
            json.dump(res, fh, indent=1)
print("done", time.time() - t0)
