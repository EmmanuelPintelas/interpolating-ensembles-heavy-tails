import sys, os, time
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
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


n, T = 64, 64
f = lambda z: np.sin(2 * np.pi * z)
xg = np.linspace(0.01, 0.99, 300)
for nbits in [32, 8, 4]:
    for (a, b) in [(0.7, 0), (1.0, 1.0), (2.0, 0)]:
        t0 = time.time()
        medxi = np.median(rstable(a, b, 200000, rng=rng))
        x = np.sort(rng.uniform(size=n)); y = f(x) + 0.05 * (rstable(a, b, n, rng=rng) - medxi)
        mask = torch.as_tensor(rng.random((T, n)) < 0.5, device=dev, dtype=torch.float32)
        xt = torch.as_tensor(x, device=dev, dtype=torch.float32); yt = torch.as_tensor(y, device=dev, dtype=torch.float32)
        pred = train(xt, yt, mask, 256, nbits, 6000, 1e-2)
        Ptr = pred(xt).cpu().numpy(); mk = mask.cpu().numpy() > 0
        rel = np.median(np.abs(Ptr - y)[mk] / (np.abs(y)[None, :].repeat(T, 0)[mk] + 0.05))
        P = pred(torch.as_tensor(xg, device=dev, dtype=torch.float32)).cpu().numpy()
        out = []
        for TT in [1, 4, 16, 64]:
            out.append((TT, round(float(np.median(np.abs(P[:TT].mean(0) - f(xg)))), 3),
                        round(float(np.median(np.abs(np.median(P[:TT], 0) - f(xg)))), 3)))
        print(nbits, a, b, "fit rel", round(float(rel), 4), "diversity", round(float(np.median(P.std(0))), 3), out,
              f"{time.time()-t0:.1f}s", flush=True)
