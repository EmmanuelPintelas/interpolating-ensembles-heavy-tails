"""E2: ensemble-size laws. Noise of T-member mean ensembles vs T, exact entropic drift, and quantile
aggregation, for four label-independent ensembles of copying learners."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *
from ensembles import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rng = np.random.default_rng(7)
d, n, m, Tmax = 2, 4000, 400, 1024
Ts = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
f = lambda Z: np.sin(2 * np.pi * Z[:, 0]) + Z[:, 1] ** 2
X = rng.uniform(size=(n, d)); Q = rng.uniform(size=(m, d))
noises = [dict(alpha=0.5, beta=0.0), dict(alpha=0.7, beta=0.0), dict(alpha=1.0, beta=0.0),
          dict(alpha=1.0, beta=1.0), dict(alpha=1.5, beta=0.0), dict(alpha=2.0, beta=0.0)]
alist = sorted(set(nz["alpha"] for nz in noises))

t0 = time.time()
ranks, dists = neighbour_ranks(X, Q, 3000)
fams = {
    "forest": forest_copy_indices(X, Q, Tmax, None, seed=1),
    "forest_sub0.1": forest_copy_indices(X, Q, Tmax, 0.1, seed=2),
    "bagged_nn_r0.02": bagged_nn_copy_indices(ranks, n, Tmax, 0.02, rng),
    "shepard_k2d": shepard_copy_indices(ranks, dists, Tmax, 2.0 * d, rng),
    "shepard_k1.25d": shepard_copy_indices(ranks, dists, Tmax, 1.25 * d, rng),
}
print("copy indices built", time.time() - t0, flush=True)

R = 25
res = {}
for name, J in fams.items():
    prof = prefix_profiles(J, alist, Ts)
    fam = {"profile": {str(T): {"H": float(np.mean(prof[T]["H"])),
                               **{str(a): float(np.mean(prof[T][a])) for a in alist}} for T in Ts}}
    Hx = {T: np.array(prof[T]["H"]) for T in Ts}
    for nz in noises:
        key = f"a{nz['alpha']}_b{nz['beta']}"
        absN = {T: [] for T in Ts}; resid = {T: [] for T in Ts}
        mae_mean = {T: [] for T in Ts}; mae_med = {T: [] for T in Ts}
        xi_ref = rstable(nz["alpha"], nz["beta"], 400000, rng=rng)
        medxi = np.median(xi_ref)
        for rep in range(R):
            xi = rstable(nz["alpha"], nz["beta"], n, rng=rng)
            C = np.cumsum(xi[J], axis=0)                                  # (Tmax, m)
            y = f(X) + 0.25 * (xi - medxi)                               # median-centred, scale 0.25
            Y = y[J]
            for T in Ts:
                NT = C[T - 1] / T
                absN[T].append(np.abs(NT - medxi))
                if nz["alpha"] == 1.0:
                    resid[T].append(NT - (2 / np.pi) * nz["beta"] * Hx[T])
                mae_mean[T].append(np.abs(Y[:T].mean(0) - f(Q)))
                mae_med[T].append(np.abs(np.median(Y[:T], axis=0) - f(Q)))
        stats = {}
        for T in Ts:
            s = dict(med_abs_noise=float(np.median(np.concatenate(absN[T]))),
                     mae_mean=float(np.median(np.concatenate(mae_mean[T]))),
                     mae_median=float(np.median(np.concatenate(mae_med[T]))))
            if nz["alpha"] == 1.0:
                rr = np.concatenate(resid[T])
                qq = [0.1, 0.25, 0.5, 0.75, 0.9]
                s["resid_q"] = np.quantile(rr, qq).tolist()
                s["xi_q"] = np.quantile(xi_ref, qq).tolist()
                s["mean_H"] = float(Hx[T].mean())
            stats[str(T)] = s
        fam[key] = stats
        print(name, key, "T=1:", stats["1"]["med_abs_noise"], "T=1024:", stats["1024"]["med_abs_noise"],
              "| mae mean/median @1024:", round(stats["1024"]["mae_mean"], 3), round(stats["1024"]["mae_median"], 3),
              flush=True)
    res[name] = fam

with open(os.path.join(OUT, "e2_ensemble_size.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("done", time.time() - t0)
