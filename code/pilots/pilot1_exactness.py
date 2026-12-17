import sys, time
import numpy as np
sys.path.insert(0, __file__.rsplit("pilots", 1)[0])
from liquid import *
from scipy.stats import levy_stable

rng = np.random.default_rng(0)

# (a) sampler sanity against scipy (S1 parametrisation)
levy_stable.parameterization = "S1"
for (a, b) in [(0.7, 0.0), (1.0, 1.0), (1.5, 0.5), (1.0, 0.0)]:
    x = rstable(a, b, 200000, rng=rng)
    qs = np.quantile(x, [0.25, 0.5, 0.75])
    ref = levy_stable.ppf([0.25, 0.5, 0.75], a, b)
    print(f"alpha={a} beta={b}  CMS q={np.round(qs,3)}  scipy q={np.round(ref,3)}")

# (b) entropic drift / Ribe: median(mean of N iid S1(1,1,0)) - median(S1(1,1,0)) = (2/pi) log N
med0 = np.median(rstable(1.0, 1.0, 400000, rng=rng))
for N in [10, 100, 1000]:
    m = rstable(1.0, 1.0, (20000, N), rng=rng).mean(axis=1)
    print(f"N={N:5d} median shift={np.median(m)-med0:.3f}  predicted (2/pi)logN={2/np.pi*np.log(N):.3f}")
# constants in closure of noise span: (N log N)^-1 sum xi -> 2/pi
for N in [10**2, 10**4, 10**6]:
    reps = 200 if N < 10**6 else 40
    s = np.array([rstable(1.0, 1.0, N, rng=rng).sum() / (N * np.log(N)) for _ in range(reps)])
    print(f"N={N:8d}  median of (N log N)^-1 sum xi = {np.median(s):.4f}  IQR={np.subtract(*np.percentile(s,[75,25])):.4f}  target 2/pi={2/np.pi:.4f}")

# (c) Shepard weights vs Poisson--Dirichlet PD(d/kappa, 0)
for d in [1, 2, 5]:
    n = 20000
    X = rng.uniform(size=(n, d))
    Q = 0.25 + 0.5 * rng.uniform(size=(400, d))
    D = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    for kappa_over_d in [1.5, 2.0, 4.0]:
        kappa = kappa_over_d * d
        a = 1 / kappa_over_d
        W = shepard_weights(D, kappa)
        out = [f"d={d} kappa/d={kappa_over_d}"]
        for p in [0.75, 1.5, 2.0]:
            if p > a:
                out.append(f"E sum W^{p}: {liquid_mass(W, p).mean():.4f} (PD {pd_moment(p, a):.4f})")
        out.append(f"E H: {entropy(W).mean():.4f} (PD {pd_entropy(a):.4f})")
        print("  ".join(out))
