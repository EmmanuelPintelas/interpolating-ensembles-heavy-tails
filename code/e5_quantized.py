"""E5: quantized networks.
(A) binary-code networks (random sign layer + Hamming-nearest read-out): exact copying learners.
(B) trained low-bit MLPs (straight-through quantization), T networks trained in parallel to interpolate
    heavy-tailed labels; mean vs median aggregation as the ensemble grows."""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
dev = "cuda"
rng = np.random.default_rng(3)
torch.manual_seed(3)
noises = [dict(alpha=0.7, beta=0.0), dict(alpha=1.0, beta=0.0), dict(alpha=1.0, beta=1.0),
          dict(alpha=1.5, beta=0.0), dict(alpha=2.0, beta=0.0)]
res = {"hash": {}, "mlp": {}}
t0 = time.time()

# ---------------------------------------------------------------- (A) binary-code networks
d, n, m, Tmax, bits = 2, 2000, 400, 256, 64
f2 = lambda Z: np.sin(2 * np.pi * Z[:, 0]) + Z[:, 1] ** 2
X = rng.uniform(size=(n, d)); Q = rng.uniform(size=(m, d))
Xt = torch.as_tensor(X, device=dev, dtype=torch.float32); Qt = torch.as_tensor(Q, device=dev, dtype=torch.float32)
J = np.empty((Tmax, m), np.int64)
for t in range(Tmax):
    Th = torch.randn(d, bits, device=dev) * 3.0; b = torch.randn(bits, device=dev) * 1.5
    cx = (Xt @ Th + b > 0).float(); cq = (Qt @ Th + b > 0).float()
    ham = (cq[:, None, :] != cx[None, :, :]).sum(-1).float()          # (m, n)
    ham = ham + 0.5 * torch.rand_like(ham)                              # uniform tie-breaking
    J[t] = ham.argmin(1).cpu().numpy()
Ts = [1, 2, 4, 8, 16, 32, 64, 128, 256]
for nz in noises:
    key = f"a{nz['alpha']}_b{nz['beta']}"
    medxi = np.median(rstable(nz["alpha"], nz["beta"], 400000, rng=rng))
    st = {T: dict(noise=[], mean=[], med=[], H=[], La=[]) for T in Ts}
    for rep in range(20):
        xi = rstable(nz["alpha"], nz["beta"], n, rng=rng) - medxi
        Y = (f2(X) + 0.25 * xi)[J]
        C = np.cumsum(xi[J], 0)
        for T in Ts:
            st[T]["noise"].append(np.abs(C[T - 1] / T))
            st[T]["mean"].append(np.abs(Y[:T].mean(0) - f2(Q)))
            st[T]["med"].append(np.abs(np.median(Y[:T], 0) - f2(Q)))
    for T in Ts:
        Hs, La = [], []
        for k in range(m):
            _, c = np.unique(J[:T, k], return_counts=True); w = c / T
            Hs.append(entropy(w)); La.append(liquid_mass(w, nz["alpha"]))
        st[T]["H"] = float(np.mean(Hs)); st[T]["La"] = float(np.mean(La))
    res["hash"][key] = {str(T): dict(med_abs_noise=float(np.median(np.concatenate(st[T]["noise"]))),
                                     mae_mean=float(np.median(np.concatenate(st[T]["mean"]))),
                                     mae_median=float(np.median(np.concatenate(st[T]["med"]))),
                                     H=st[T]["H"], La=st[T]["La"]) for T in Ts}
    print("hash", key, {T: round(res["hash"][key][str(T)]["med_abs_noise"], 3) for T in [1, 16, 256]}, flush=True)


# ---------------------------------------------------------------- (B) trained quantized MLPs
def quant(w, nbits):
    if nbits >= 32:
        return w
    s = w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8)
    L = 2 ** (nbits - 1) - 1 if nbits > 1 else 1
    q = torch.round(w / s * L).clamp(-L, L) * s / L
    return w + (q - w).detach()                                        # straight-through estimator


def train_ensemble(x, y, T, H, nbits, steps=4000, lr=3e-3):
    """T one-hidden-layer ReLU nets trained in parallel (full batch) to interpolate (x, y)."""
    W1 = torch.randn(T, 1, H, device=dev) * 8.0
    b1 = (-W1 * torch.rand(T, 1, H, device=dev)).requires_grad_()     # kinks spread over [0, 1]
    W1 = W1.requires_grad_()
    W2 = (torch.randn(T, H, 1, device=dev) / np.sqrt(H)).requires_grad_()
    b2 = torch.zeros(T, 1, 1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr)
    xb = x[None, :, None].expand(T, -1, -1); yb = y[None, :, None].expand(T, -1, -1)
    sc = y.abs().median().clamp_min(1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        h = torch.relu(torch.bmm(xb, quant(W1, nbits)) + b1)
        out = torch.bmm(h, quant(W2, nbits)) + b2
        loss = (((out - yb) / sc) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    def predict(z):
        zb = z[None, :, None].expand(T, -1, -1)
        with torch.no_grad():
            h = torch.relu(torch.bmm(zb, quant(W1, nbits)) + b1)
            return (torch.bmm(h, quant(W2, nbits)) + b2)[:, :, 0]
    return predict


n1, Tn = 128, 64
f1 = lambda z: np.sin(2 * np.pi * z)
xg = np.linspace(0.005, 0.995, 400)
for nbits in [2, 4, 32]:
    for nz in noises:
        key = f"bits{nbits}_a{nz['alpha']}_b{nz['beta']}"
        medxi = np.median(rstable(nz["alpha"], nz["beta"], 400000, rng=rng))
        TT = [1, 2, 4, 8, 16, 32, 64]
        rec = {T: dict(mean=[], med=[]) for T in TT}; fit = []
        for rep in range(4):
            x = np.sort(rng.uniform(size=n1)); y = f1(x) + 0.1 * (rstable(nz["alpha"], nz["beta"], n1, rng=rng) - medxi)
            xt = torch.as_tensor(x, device=dev, dtype=torch.float32); yt = torch.as_tensor(y, device=dev, dtype=torch.float32)
            pred = train_ensemble(xt, yt, Tn, 512, nbits)
            P = pred(torch.as_tensor(xg, device=dev, dtype=torch.float32)).cpu().numpy()      # (T, grid)
            Ptr = pred(xt).cpu().numpy()
            fit.append(float(np.median(np.abs(Ptr - y[None, :]) / (np.abs(y[None, :]) + 1e-2))))
            for T in TT:
                rec[T]["mean"].append(np.abs(P[:T].mean(0) - f1(xg)))
                rec[T]["med"].append(np.abs(np.median(P[:T], 0) - f1(xg)))
        res["mlp"][key] = dict(fit_rel_err=float(np.median(fit)),
                               **{str(T): dict(mae_mean=float(np.median(np.concatenate(rec[T]["mean"]))),
                                               mae_median=float(np.median(np.concatenate(rec[T]["med"]))))
                                  for T in TT})
        print("mlp", key, "fit", round(np.median(fit), 4),
              {T: (round(res["mlp"][key][str(T)]["mae_mean"], 3), round(res["mlp"][key][str(T)]["mae_median"], 3)) for T in [1, 8, 64]},
              f"t={time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(OUT, "e5_quantized.json"), "w") as fh:
            json.dump(res, fh, indent=1)
print("done", time.time() - t0)
