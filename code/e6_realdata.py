"""E6: real data.
(a) semi-synthetic: real covariates and targets, stable noise injected into training labels, evaluation on
    clean test labels; label-independent forests, adaptive (CART) forests and subsampled 1-NN ensembles,
    mean vs median aggregation as the ensemble grows.
(b) a naturally heavy-tailed target (online news shares): Hill tail index, mean vs median forests,
    and the entropic-drift regression of the mean forest's location on E H(W_T)."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from liquid import *
from sklearn.datasets import fetch_openml, fetch_california_housing
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "openml")
os.makedirs(DATA, exist_ok=True)
rng = np.random.default_rng(17)
t0 = time.time()


def load(name):
    if name == "california":
        b = fetch_california_housing(data_home=DATA); return b.data, b.target
    ids = {"kin8nm": 189, "cpu_act": 197, "abalone": 183, "elevators": 216, "wine_quality": 287, "house_16H": 574}
    b = fetch_openml(data_id=ids[name], data_home=DATA, as_frame=True, parser="auto")
    Xf = b.data.copy()
    for c in Xf.columns:
        if not np.issubdtype(Xf[c].dtype, np.number):
            Xf[c] = Xf[c].astype("category").cat.codes
    return Xf.to_numpy(float), np.asarray(b.target, float)


def copy_index(pred, y):
    order = np.argsort(y); ys = y[order]
    pos = np.clip(np.searchsorted(ys, pred), 1, len(y) - 1)
    pos = np.where(np.abs(ys[pos - 1] - pred) < np.abs(ys[pos] - pred), pos - 1, pos)
    return order[pos]


Ts = [1, 4, 16, 64, 256]
noises = [dict(alpha=0.7, beta=0.0), dict(alpha=1.0, beta=0.0), dict(alpha=1.0, beta=1.0),
          dict(alpha=1.5, beta=0.0), dict(alpha=2.0, beta=0.0)]
res = {"semi": {}, "news": {}}
for name in ["california", "kin8nm", "cpu_act", "abalone", "elevators", "wine_quality", "house_16H"]:
    try:
        X, y = load(name)
    except Exception as e:
        print("skip", name, repr(e), flush=True); continue
    keep = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[keep], y[keep]
    if len(y) > 12000:
        sel = rng.choice(len(y), 12000, replace=False); X, y = X[sel], y[sel]
    X = (X - X.mean(0)) / (X.std(0) + 1e-12); y = (y - y.mean()) / y.std()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    res["semi"][name] = {"n": int(len(y)), "d": int(X.shape[1])}
    for nz in noises:
        key = f"a{nz['alpha']}_b{nz['beta']}"
        medxi = np.median(rstable(nz["alpha"], nz["beta"], 400000, rng=rng))
        out = {}
        for rep in range(3):
            ynoisy = ytr + 0.5 * (rstable(nz["alpha"], nz["beta"], len(ytr), rng=rng) - medxi)
            models = {
                "randforest": ExtraTreesRegressor(n_estimators=max(Ts), max_features=1, bootstrap=True,
                                                  max_samples=0.2, n_jobs=-1, random_state=rep),
                "cart_forest": RandomForestRegressor(n_estimators=max(Ts), max_features=1 / 3, bootstrap=True,
                                                     max_samples=0.2, n_jobs=-1, random_state=rep),
            }
            for mname, mdl in models.items():
                mdl.fit(Xtr, ynoisy)
                P = np.stack([e.predict(Xte) for e in mdl.estimators_])
                for T in Ts:
                    o = out.setdefault(mname, {}).setdefault(str(T), {"mean": [], "med": []})
                    o["mean"].append(float(np.median(np.abs(P[:T].mean(0) - yte))))
                    o["med"].append(float(np.median(np.abs(np.median(P[:T], 0) - yte))))
        res["semi"][name][key] = {m: {T: {k: float(np.mean(v)) for k, v in d.items()} for T, d in dd.items()}
                                  for m, dd in out.items()}
        r = res["semi"][name][key]["randforest"]
        print(f"{name:12s} {key:10s} randforest T=1 {r['1']['mean']:.3f}  T=256 mean {r['256']['mean']:.3f} "
              f"median {r['256']['med']:.3f} | cart T=256 mean {res['semi'][name][key]['cart_forest']['256']['mean']:.3f} "
              f"median {res['semi'][name][key]['cart_forest']['256']['med']:.3f}  t={time.time()-t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "e6_realdata.json"), "w") as fh:
        json.dump(res, fh, indent=1)

# ---------------------------------------------------------------- (b) online news popularity
try:
    b = fetch_openml(data_id=4545, data_home=DATA, as_frame=True, parser="auto")
    df = b.frame
    tcol = [c for c in df.columns if c.strip().lower() == "shares"][0]
    y = df[tcol].to_numpy(float)
    Xf = df.drop(columns=[c for c in df.columns if c.strip().lower() in ("shares", "url", "timedelta")])
    X = Xf.apply(lambda s: s.astype(float)).to_numpy()
    keep = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[keep], y[keep]
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    # Hill estimator on the upper tail of the target
    ys = np.sort(ytr)[::-1]
    hill = {k: float(1 / np.mean(np.log(ys[:k] / ys[k]))) for k in [100, 200, 400, 800, 1600]}
    news = {"n": int(len(y)), "d": int(X.shape[1]), "hill": hill}
    for mname, mdl in {"randforest": ExtraTreesRegressor(n_estimators=512, max_features=1, bootstrap=True, max_samples=0.2,
                                                         n_jobs=-1, random_state=0),
                       "cart_forest": RandomForestRegressor(n_estimators=512, max_features=1 / 3, bootstrap=True,
                                                            max_samples=0.2, n_jobs=-1, random_state=0)}.items():
        mdl.fit(Xtr, ytr)
        P = np.stack([e.predict(Xte) for e in mdl.estimators_])
        TT = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        rows = {}
        J = copy_index(P, ytr) if mname == "randforest" else None
        for T in TT:
            em = P[:T].mean(0) - yte; ed = np.median(P[:T], 0) - yte
            row = dict(mae_mean=float(np.mean(np.abs(em))), mae_median=float(np.mean(np.abs(ed))),
                       medae_mean=float(np.median(np.abs(em))), medae_median=float(np.median(np.abs(ed))),
                       loc_mean=float(np.median(P[:T].mean(0) - np.median(P, 0))))
            if J is not None:
                Hs = []
                for k in range(0, J.shape[1], 7):
                    _, c = np.unique(J[:T, k], return_counts=True); w = c / T
                    Hs.append(entropy(w))
                row["H"] = float(np.mean(Hs))
            rows[str(T)] = row
        news[mname] = rows
        print("news", mname, {T: (round(rows[str(T)]["mae_mean"]), round(rows[str(T)]["mae_median"])) for T in [1, 16, 512]},
              flush=True)
    res["news"] = news
except Exception as e:  # pragma: no cover
    res["news"] = {"error": repr(e)}
    print("news failed:", repr(e))

with open(os.path.join(OUT, "e6_realdata.json"), "w") as fh:
    json.dump(res, fh, indent=1)
print("done", time.time() - t0)
