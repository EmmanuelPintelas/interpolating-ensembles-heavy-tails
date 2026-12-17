"""E4: random-metric 1-NN ensembles (= Shepard interpolation) and the Poisson--Dirichlet law PD(d/kappa,0).
(a) convergence of liquid masses / entropy to the PD constants (interior and boundary queries, n up to 1e6),
(b) adaptivity to intrinsic dimension, (c) heavy-tail thresholds alpha*kappa = d,
(d) exact tempered classification error under label flips."""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(5)
torch.manual_seed(5)


def shepard_stats(X, Q, kappa, ps, alphas=(), chunk=64):
    """Per-query liquid masses sum W^p, entropy and alpha-masses for Shepard weights (on GPU)."""
    Xt = torch.as_tensor(X, device=dev, dtype=torch.float64)
    out = {f"m{p}": [] for p in ps}; out["H"] = []
    for a in alphas:
        out[f"a{a}"] = []
    for s in range(0, Q.shape[0], chunk):
        Qt = torch.as_tensor(Q[s:s + chunk], device=dev, dtype=torch.float64)
        D2 = torch.cdist(Qt, Xt).clamp_min(1e-300)
        L = -kappa * torch.log(D2)
        L = L - L.max(dim=1, keepdim=True).values
        W = torch.exp(L); W = W / W.sum(1, keepdim=True)
        for p in ps:
            out[f"m{p}"].append((W ** p).sum(1).cpu().numpy())
        Wl = torch.where(W > 0, -W * torch.log(W.clamp_min(1e-300)), torch.zeros_like(W))
        out["H"].append(Wl.sum(1).cpu().numpy())
        for a in alphas:
            out[f"a{a}"].append(torch.where(W > 0, W ** a, torch.zeros_like(W)).sum(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


res = {"pd": [], "manifold": [], "threshold": [], "classif": []}
t0 = time.time()
# (a) PD convergence
for d in [1, 2, 3]:
    for n in [1000, 10000, 100000, 1000000]:
        X = rng.uniform(size=(n, d))
        Qint = 0.25 + 0.5 * rng.uniform(size=(256, d))
        Qbd = rng.uniform(size=(256, d)); Qbd[:, 0] = rng.uniform(0, 0.002, 256)  # near a face
        for ratio in [1.25, 1.5, 2.0, 3.0, 5.0]:
            kappa, a = ratio * d, 1 / ratio
            for qname, Q in [("interior", Qint), ("boundary", Qbd)]:
                st = shepard_stats(X, Q, kappa, ps=[1.5, 2.0, 3.0])
                row = dict(d=d, n=n, ratio=ratio, where=qname,
                           **{k: float(np.mean(v)) for k, v in st.items()},
                           pd2=float(pd_moment(2.0, a)), pd15=float(pd_moment(1.5, a)),
                           pd3=float(pd_moment(3.0, a)), pdH=float(pd_entropy(a)))
                res["pd"].append(row)
        print(f"pd d={d} n={n} done t={time.time()-t0:.0f}s", flush=True)

# (b) intrinsic dimension: a 2-d curved sheet embedded in R^5
for n in [10000, 100000, 1000000]:
    U = rng.uniform(size=(n, 2))
    emb = lambda U: np.stack([U[:, 0], U[:, 1], np.sin(3 * U[:, 0]), np.cos(2 * U[:, 1]), U[:, 0] * U[:, 1]], 1)
    X = emb(U); Q = emb(0.25 + 0.5 * rng.uniform(size=(256, 2)))
    for kappa in [2.5, 3.0, 4.0, 6.0, 10.0]:
        st = shepard_stats(X, Q, kappa, ps=[2.0])
        res["manifold"].append(dict(n=n, kappa=kappa, m2=float(st["m2.0"].mean()), H=float(st["H"].mean()),
                                    pd2_intrinsic=float(1 - 2 / kappa), pd2_ambient=float(max(0, 1 - 5 / kappa))))
    print(f"manifold n={n} t={time.time()-t0:.0f}s", flush=True)

# (c) thresholds: growth of the alpha-mass with n
d = 2
for ratio in [1.25, 2.0, 4.0]:
    kappa = ratio * d
    for n in [1000, 4000, 16000, 64000, 256000, 1024000]:
        X = rng.uniform(size=(n, d)); Q = 0.25 + 0.5 * rng.uniform(size=(256, d))
        alphas = [0.3, 0.5, 0.7, 0.8, 1.0, 1.5]
        st = shepard_stats(X, Q, kappa, ps=[2.0], alphas=alphas)
        for al in alphas:
            v = st[f"a{al}"]
            res["threshold"].append(dict(ratio=ratio, n=n, alpha=al, med=float(np.median(v)), mean=float(v.mean()),
                                         pred=float(pd_moment(al, 1 / ratio)) if al > 1 / ratio else None))
    print(f"threshold ratio={ratio} t={time.time()-t0:.0f}s", flush=True)

# (d) classification: labels sign(x1-0.5) flipped w.p. p; queries far from the decision boundary
def pd_sample(a, size, J=20000):
    G = np.cumsum(rng.exponential(size=(size, J)), axis=1)
    V = G ** (-1 / a)
    return V / V.sum(1, keepdims=True)

for ratio in [1.5, 2.0, 3.0]:
    a = 1 / ratio; kappa = ratio * 2
    Wpd = pd_sample(a, 4000)
    for p in [0.05, 0.1, 0.2, 0.3]:
        eps = np.where(rng.random(Wpd.shape) < p, -1.0, 1.0)
        exact = float(np.mean((Wpd * eps).sum(1) < 0))
        errs = []
        for rep in range(20):
            n = 100000
            X = rng.uniform(size=(n, 2)); y = np.sign(X[:, 0] - 0.5)
            y = np.where(rng.random(n) < p, -y, y)
            Q = rng.uniform(size=(256, 2)); Q[:, 0] = np.where(Q[:, 0] < 0.5, 0.1 + 0.3 * Q[:, 0], 0.6 + 0.3 * (Q[:, 0] - 0.5))
            Xt = torch.as_tensor(X, device=dev); Qt = torch.as_tensor(Q, device=dev)
            L = -kappa * torch.log(torch.cdist(Qt, Xt).clamp_min(1e-300))
            L = L - L.max(1, keepdim=True).values
            Wt = torch.exp(L); Wt = Wt / Wt.sum(1, keepdim=True)
            pred = torch.sign(Wt @ torch.as_tensor(y, device=dev)).cpu().numpy()
            errs.append(np.mean(pred != np.sign(Q[:, 0] - 0.5)))
        theta = float(np.mean(Wpd.max(1) > 0.5))
        res["classif"].append(dict(ratio=ratio, p=p, sim=float(np.mean(errs)), sim_se=float(np.std(errs) / np.sqrt(20)),
                                   exact=exact, slope_theta=theta))
        print(res["classif"][-1], flush=True)

with open(os.path.join(OUT, "e4_poisson_dirichlet.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("done", time.time() - t0)
