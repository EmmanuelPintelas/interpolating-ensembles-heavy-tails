import sys, os, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *
dev = "cuda"; rng = np.random.default_rng(0); torch.manual_seed(0)


def quant(w, nbits):
    if nbits >= 32: return w
    s = w.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8)   # per-network, per-output-channel scale
    L = 2 ** (nbits - 1) - 1
    q = torch.round(w / s * L).clamp(-L, L) * s / L
    return w + (q - w).detach()


def train(xb, yb, mask, H, nbits, steps, lr):
    T, n = mask.shape
    W1 = torch.randn(T, 1, H, device=dev) * 10.0
    b1 = (-W1 * torch.rand(T, 1, H, device=dev)).requires_grad_(); W1 = W1.requires_grad_()
    W2 = (torch.randn(T, H, 1, device=dev) * 0.01).requires_grad_()
    b2 = torch.zeros(T, 1, 1, device=dev, requires_grad=True)
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=lr)
    X = xb[None, :, None].expand(T, -1, -1); Y = yb[None, :, None].expand(T, -1, -1); M = mask[:, :, None]
    for it in range(steps):
        if it == int(0.7 * steps):
            for g in opt.param_groups: g["lr"] = lr / 10
        h = torch.relu(torch.bmm(X, quant(W1.transpose(1, 2), nbits).transpose(1, 2)) + b1)
        out = torch.bmm(h, quant(W2.transpose(1, 2), nbits).transpose(1, 2)) + b2
        loss = (((out - Y) ** 2) * M).sum() / M.sum()
        opt.zero_grad(); loss.backward(); opt.step()
    def pred(z):
        Z = z[None, :, None].expand(T, -1, -1)
        with torch.no_grad():
            h = torch.relu(torch.bmm(Z, quant(W1.transpose(1, 2), nbits).transpose(1, 2)) + b1)
            return (torch.bmm(h, quant(W2.transpose(1, 2), nbits).transpose(1, 2)) + b2)[:, :, 0]
    return pred



import json
OUT = os.path.join(os.path.dirname(__file__), "..", "results")
n, T, R = 64, 64, 16
f = lambda z: np.sin(2 * np.pi * z)
xg = np.linspace(0.01, 0.99, 300)
TT = [1, 2, 4, 8, 16, 32, 64]
res = {}
t0 = time.time()
for nbits in [4, 8, 32]:
    for (a, b) in [(0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.0)]:
        key = f"bits{nbits}_a{a}_b{b}"
        medxi = np.median(rstable(a, b, 200000, rng=rng))
        rec = {t: dict(mean=[], med=[]) for t in TT}; fits = []
        for rep in range(R):
            x = np.sort(rng.uniform(size=n)); y = f(x) + 0.05 * (rstable(a, b, n, rng=rng) - medxi)
            mask = torch.as_tensor(rng.random((T, n)) < 0.5, device=dev, dtype=torch.float32)
            xt = torch.as_tensor(x, device=dev, dtype=torch.float32); yt = torch.as_tensor(y, device=dev, dtype=torch.float32)
            pred = train(xt, yt, mask, 256, nbits, 6000, 1e-2)
            Ptr = pred(xt).cpu().numpy(); mk = mask.cpu().numpy() > 0
            fits.append(float(np.median(np.abs(Ptr - y)[mk] / (np.abs(np.broadcast_to(y, Ptr.shape))[mk] + 0.05))))
            P = pred(torch.as_tensor(xg, device=dev, dtype=torch.float32)).cpu().numpy()
            for t in TT:
                rec[t]["mean"].append(np.abs(P[:t].mean(0) - f(xg)))
                rec[t]["med"].append(np.abs(np.median(P[:t], 0) - f(xg)))
        res[key] = dict(fit_rel=float(np.median(fits)),
                        **{str(t): dict(mae_mean=float(np.median(np.concatenate(rec[t]["mean"]))),
                                        mae_median=float(np.median(np.concatenate(rec[t]["med"]))),
                                        q90_mean=float(np.quantile(np.concatenate(rec[t]["mean"]), 0.9)),
                                        q90_median=float(np.quantile(np.concatenate(rec[t]["med"]), 0.9))) for t in TT})
        print(key, "fit", round(res[key]["fit_rel"], 3), {t: (round(res[key][str(t)]["mae_mean"], 3), round(res[key][str(t)]["mae_median"], 3)) for t in [1, 8, 64]}, f"t={time.time()-t0:.0f}s", flush=True)
        with open(os.path.join(OUT, "e5b_mlp.json"), "w") as fh:
            json.dump(res, fh, indent=1)
print("done")
