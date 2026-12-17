"""Recompute every number quoted in the paper and in the supplement from the raw results.

Usage:  python check_paper_numbers.py [--tex PATH]     (from the code/ folder)
Each claim prints PASS or FAIL with the recomputed value. Bounds quoted in the text are checked
as bounds (with outward rounding), not by rounding the recomputed values. Table 3 is checked by
parsing a LaTeX source: the paper's main.tex if --tex PATH is given, otherwise code/table2.tex.
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PAP = os.path.join(HERE, "..", "paper")
sys.path.insert(0, HERE)
from liquid import pd_moment, pd_entropy, rstable  # noqa: E402
import make_table2  # noqa: E402

claims = []


def claim(where, text, ok, value):
    claims.append((where, text, bool(ok), value))


def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def within(vals, lo, hi):
    return min(vals) >= lo and max(vals) <= hi


e1, e2, e4, e5b, e6, e7, e8, e9 = (load(f) for f in ["e1_exactness.json", "e2_ensemble_size.json", "e4_poisson_dirichlet.json",
                                                    "e5b_mlp.json", "e6_realdata.json", "e7_realdesign.json",
                                                    "e8_rates_doa_lepski.json", "e9_pd_general_noise.json"])

# ------------------------------------------------------------------ Table 1 and Section 6.1 (Poisson-Dirichlet)
tab = {(1.25, 1): (".197", ".319", "4.34"), (1.25, 2): (".197", ".318", "4.36"), (1.25, 3): (".216", ".342", "4.09"),
       (1.5, 1): (".323", ".468", "2.58"), (1.5, 2): (".333", ".473", "2.58"), (1.5, 3): (".350", ".494", "2.40"),
       (2.0, 1): (".492", ".631", "1.40"), (2.0, 2): (".504", ".637", "1.40"), (2.0, 3): (".513", ".649", "1.32"),
       (3.0, 1): (".664", ".772", "0.74"), (3.0, 2): (".668", ".772", "0.76"), (3.0, 3): (".668", ".775", "0.72"),
       (5.0, 1): (".795", ".867", "0.39"), (5.0, 2): (".802", ".870", "0.40"), (5.0, 3): (".798", ".868", "0.39")}
okall = True
for (ratio, d), (m2, m15, H) in tab.items():
    row = [r for r in e4["pd"] if r["d"] == d and r["n"] == 1000000 and r["ratio"] == ratio and r["where"] == "interior"][0]
    ok = (f"{row['m2.0']:.3f}"[1:] == m2 and f"{row['m1.5']:.3f}"[1:] == m15 and f"{row['H']:.2f}" == H)
    okall &= ok
    if not ok:
        print("Table 1 mismatch", ratio, d, row["m2.0"], row["m1.5"], row["H"])
claim("Table 2", "all 45 simulated entries", okall, "")
pdok = all(abs(float(v) - pd) < 6e-4 for v, pd in [(".200", 0.2), (".333", 1 / 3), (".500", 0.5), (".667", 2 / 3), (".800", 0.8)]) \
    and all(f"{pd_moment(1.5, 1 / r):.3f}" == v for r, v in [(1.25, "0.319"), (1.5, "0.475"), (2.0, "0.637"), (3.0, "0.773"), (5.0, "0.870")]) \
    and all(f"{pd_entropy(1 / r):.2f}" == v for r, v in [(1.25, "4.71"), (1.5, "2.55"), (2.0, "1.39"), (3.0, "0.74"), (5.0, "0.39")])
claim("Table 2", "Poisson-Dirichlet columns", pdok, "")

ks = [v["ks_limit"] for v in e9.values()]; ks1 = [v["ks_single"] for v in e9.values()]
claim("6.1", "general noise: 27 cases (3 laws x 3 kappa/d x 3 n), 4000 designs", len(e9) == 27, len(e9))
claim("6.1", "Kolmogorov distance to the PD limit between 0.0074 and 0.024", within(ks, 0.0074, 0.024), (min(ks), max(ks)))
claim("6.1", "distance to a single noise variable between 0.029 and 0.361", within(ks1, 0.029, 0.361), (min(ks1), max(ks1)))


def growth(ratio, al):
    rr = sorted([x for x in e4["threshold"] if x["ratio"] == ratio and x["alpha"] == al], key=lambda x: x["n"])
    ns = np.array([x["n"] for x in rr]); md = np.array([x["med"] for x in rr])
    return np.polyfit(np.log(ns[-4:]), np.log(md[-4:]), 1)[0]


for ratio, al, val in [(1.25, 0.3, "0.62"), (1.25, 0.5, "0.37"), (2.0, 0.3, "0.41")]:
    v = growth(ratio, al)
    claim("6.1", f"growth exponent {val} at (alpha,kappa/d)=({al},{ratio})", f"{v:.2f}" == val, v)
cl = e4["classif"]
within2 = sum(abs(x["sim"] - x["exact"]) <= 2 * np.sqrt(x["sim_se"] ** 2 + x["exact"] * (1 - x["exact"]) / 4000) for x in cl)
maxdisc = max(abs(x["sim"] - x["exact"]) for x in cl)
claim("6.1", "classification: eleven of twelve within two combined s.e.", within2 == 11, within2)
claim("6.1", "largest classification discrepancy 0.02", round(maxdisc, 2) == 0.02, maxdisc)
ms = [x for x in e4["manifold"] if x["n"] == 1000000]
claim("S5.1", "manifold: E Lambda_2 closer to 1-2/kappa than to 1-5/kappa (n=1e6)",
      all(abs(x["m2"] - x["pd2_intrinsic"]) < abs(x["m2"] - x["pd2_ambient"]) for x in ms), "")

# ------------------------------------------------------------------ Section 6.2 (rates, Table 3, adaptive rule)
_tex = sys.argv[sys.argv.index("--tex") + 1] if "--tex" in sys.argv else os.path.join(HERE, "table2.tex")
print("Table 3 parsed from", os.path.abspath(_tex))
src = open(_tex, encoding="utf-8").read()
tabsrc = src[src.index("\\label{tab:rates}"):src.index("\\end{tabular}", src.index("\\label{tab:rates}"))]
t2 = make_table2.table(e8)
ok2 = True; nrows = 0
for kind, a, b, lab in make_table2.LAWS:
    line = [ln for ln in tabsrc.splitlines() if ln.strip().startswith(lab + " &")]
    if len(line) != 1:
        ok2 = False; print("Table 3: row not found", lab); continue
    cells = [c.strip().strip("$").replace("\\\\", "").strip().strip("$") for c in line[0].split("&")[1:]]
    want = []
    for d in [1, 2]:
        r = t2[(d, kind, a, b)]
        want += [make_table2.fmt(r["mean"]), make_table2.fmt(r["th_mean"]), make_table2.fmt(r["median"]), make_table2.fmt(r["ici1"])]
    if cells != want:
        ok2 = False; print("Table 3 mismatch", lab, cells, want)
    nrows += 1
claim("Table 3", "all 72 entries (9 laws x 2 dimensions x 4 columns)", ok2 and nrows == 9, nrows)

dev_mean = max(abs(v["mean"] - v["th_mean"]) for k, v in t2.items() if k[2] > 1)
claim("6.2", "median exponents within 0.03 of s/(2s+d) for all nine laws", max(abs(v["median"] - v["th_med"]) for v in t2.values()) <= 0.03, "")
claim("6.2", "mean exponents within 0.03 of theory for alpha in (1,2] and Student nu>1", dev_mean <= 0.03, dev_mean)
grows = all(t2[(d, k, a_, b_)]["mean"] < 0 for d in [1, 2] for (k, a_, b_) in [("stable", 0.7, 0.0), ("student", 0.8, None), ("stable", 1.0, 1.0)])
order1 = all(abs(t2[(d, "stable", 1.0, 0.0)]["mean"]) <= 0.02 for d in [1, 2])
claim("6.2", "mean error grows for alpha=0.7, t0.8 and skewed Cauchy; order one for symmetric Cauchy", grows and order1, "")
rr_ = {(d, k): t2[(d,) + k]["mean_last"] / t2[(d,) + k]["med_last"] for d in [1, 2] for k in [("stable", 1.3, 0.0), ("student", 1.5, None)]}
claim("6.2", "mean/median at n=3e5: 7.0, 3.5 (alpha=1.3) and 4.4, 3.0 (t1.5)",
      [round(rr_[(1, ("stable", 1.3, 0.0))], 1), round(rr_[(2, ("stable", 1.3, 0.0))], 1), round(rr_[(1, ("student", 1.5, None))], 1),
       round(rr_[(2, ("student", 1.5, None))], 1)] == [7.0, 3.5, 4.4, 3.0], rr_)
claim("6.2", "adaptive (lambda=1) exponents within 0.08 of s/(2s+d)", max(abs(v["ici1"] - v["th_med"]) for v in t2.values()) <= 0.08, "")
claim("6.2", "adaptive (lambda=1) error 1.7-2.7 times the fixed median at n=3e5", within([v["ratio1"] for v in t2.values()], 1.7, 2.7), "")
claim("6.2", "adaptive (theoretical lambda) error 4.3-12 times the fixed median at n=3e5", within([v["ratioth"] for v in t2.values()], 4.3, 12), "")
lam = [r["lam_theory"] for k in e8 for r in e8[k]]
claim("6.2", "theoretical lambda between 4.6 and 5.9", within(lam, 4.6, 5.9), (min(lam), max(lam)))
med_dev = max(abs(v["median"] - v["th_med"]) for v in t2.values())
ici_dev = max(abs(v["ici1"] - v["th_med"]) for v in t2.values())
r1 = [v["ratio1"] for v in t2.values()]; rth = [v["ratioth"] for v in t2.values()]
icith = [v["icith"] for v in t2.values()]

# ------------------------------------------------------------------ Sections 3.2 and 6.3 (ensemble size)
g = lambda fam, k, T: e2[fam][k][str(T)]
for fam, hi, txt in [("forest", 17, "interpolating trees"), ("forest_sub0.1", 138, "subsampled trees"),
                     ("bagged_nn_r0.02", 214, "bagged 1-NN"), ("shepard_k1.25d", 78, "random metric 1.25d")]:
    b = g(fam, "a0.5_b0.0", 1024)["med_abs_noise"]
    claim("6.3", f"alpha=0.5, 1024 members: {hi} for {txt}", round(b) == hi, b)
single = [g(f, "a0.5_b0.0", 1)["med_abs_noise"] for f in ["forest", "forest_sub0.1", "bagged_nn_r0.02", "shepard_k1.25d"]]
claim("6.3", "single member between 1.30 and 1.39", within(single, 1.30, 1.39), (min(single), max(single)))
a, b = g("forest_sub0.1", "a0.5_b0.0", 1)["med_abs_noise"], g("forest_sub0.1", "a0.5_b0.0", 1024)["med_abs_noise"]
claim("1.1", "subsampled forest at alpha=0.5: 1.4 for one tree, 138 for 1024 trees", round(a, 1) == 1.4 and round(b) == 138, (a, b))
dev = max(abs(e2[f]["a1.0_b0.0"][T]["med_abs_noise"] - 1) for f in e2 for T in e2[f]["a1.0_b0.0"])
claim("6.3", "symmetric Cauchy curves within 7% of 1", dev <= 0.07, dev)
med = [g("forest_sub0.1", k, 1024)["mae_median"] for k in ["a0.5_b0.0", "a0.7_b0.0", "a1.0_b0.0", "a1.0_b1.0", "a1.5_b0.0", "a2.0_b0.0"]]
claim("6.3", "median aggregate errors between 0.05 and 0.075", within(med, 0.05, 0.075), (min(med), max(med)))
mm = [g("forest_sub0.1", k, 1024)["mae_mean"] for k in ["a0.5_b0.0", "a0.7_b0.0", "a1.0_b1.0"]]
claim("6.3", "1024-tree mean forest errors 35, 2.3, 0.69", round(mm[0]) == 35 and round(mm[1], 1) == 2.3 and round(mm[2], 2) == 0.69, mm)

# ------------------------------------------------------------------ Section 6.4 (real covariate designs)
ds = list(e7)
claim("6.4", "six designs, 3722 to 8400 training points, 8 to 21 features",
      len(ds) == 6 and within([e7[d]["n_train"] for d in ds], 3722, 8400) and within([e7[d]["d"] for d in ds], 8, 21)
      and min(e7[d]["n_train"] for d in ds) == 3722 and max(e7[d]["d"] for d in ds) == 21, "")
P07 = max(np.max(e7[d]["sym0.7"]["scatter_pred"]) for d in ds); P15 = min(np.min(e7[d]["sym1.5"]["scatter_pred"]) for d in ds)
claim("6.4", "predicted ratios up to 15.6 (alpha=0.7) and down to 0.12 (alpha=1.5)", round(P07, 1) == 15.6 and round(P15, 2) in (0.12, 0.13) and P15 >= 0.12, (P07, P15))
q = {k: np.array([e7[d][k]["logratio_q10_q50_q90"] for d in ds]) for k in ["sym0.7", "sym1.5"]}
qb = {k: np.array([e7[d][k]["logratio_T1_q10_q90"] for d in ds]) for k in ["sym0.7", "sym1.5"]}
medlr = np.concatenate([q[k][:, 1] for k in q])
claim("6.4", "median log ratio between -0.009 and 0.022", within(medlr, -0.009, 0.022), (medlr.min(), medlr.max()))
claim("6.4", "10%/90% quantiles in [-0.165,0.188] (0.7) and [-0.102,0.089] (1.5)",
      q["sym0.7"][:, 0].min() >= -0.165 and q["sym0.7"][:, 2].max() <= 0.188 and q["sym1.5"][:, 0].min() >= -0.102 and q["sym1.5"][:, 2].max() <= 0.089,
      (q["sym0.7"][:, [0, 2]].min(), q["sym0.7"][:, [0, 2]].max(), q["sym1.5"][:, [0, 2]].min(), q["sym1.5"][:, [0, 2]].max()))
dT1 = max(np.abs(q[k][:, [0, 2]] - qb[k]).max() for k in q)
claim("6.4", "quantiles differ by at most 0.05 from those at T=1", dT1 <= 0.05, dT1)
sl = [e7[d]["skew1"]["slope_through_origin"] for d in ds]; r2 = [e7[d]["skew1"]["r2_linear"] for d in ds]
claim("6.4", "entropic slope between 0.318 and 0.323, R^2 between 0.985 and 0.987", within(sl, 0.318, 0.323) and within(r2, 0.985, 0.987), (sl, r2))
th = [e7[d]["skew1"]["theta_hat"] for d in ds]
claim("6.4", "residual estimate between 0.22 and 0.38, mean 0.29", within(th, 0.22, 0.38) and round(np.mean(th), 2) == 0.29, (min(th), max(th), np.mean(th)))
mmed = e7[ds[0]]["lognormal"]["mean_minus_median"]
claim("6.4", "control: E xi - med xi = 1.04", round(mmed, 2) == 1.04, mmed)
lc = [e7[d]["lognormal"]["loc_mean"][-1] for d in ds]; ls1 = [e7[d]["skew1"]["loc_mean"][-1] for d in ds]
claim("6.4", "shift at T=1024: control in [0.96,1.00], 1-stable in [1.71,1.89]", within(lc, 0.96, 1.00) and within(ls1, 1.71, 1.89) and max(lc) < mmed, (lc, ls1))
r2c = [e7[d]["lognormal"]["r2_linear"] for d in ds]
claim("6.4", "control: linear fit R^2 between 0.77 and 0.81", within(r2c, 0.77, 0.81), r2c)
h1 = [e7[d]["skew1"]["hill_alpha_resid"] for d in ds]; hc = [e7[d]["lognormal"]["hill_alpha_resid"] for d in ds]
claim("6.4", "Hill: 0.94-1.25 (1-stable) and 1.43-1.87 (control)", within(h1, 0.94, 1.25) and within(hc, 1.43, 1.87), (h1, hc))
claim("S6", "fewer than 10 leaves in a million stop early", max(e7[d]["frac_multi_leaves"] for d in ds) < 1e-5, max(e7[d]["frac_multi_leaves"] for d in ds))

# ------------------------------------------------------------------ Supplement S5.1 (checks of exact identities)
dr = np.array([[r["H"], r["shift"], r["pred"]] for r in e1["drift"]])
claim("S5.1", "60 weight vectors in the drift check", len(dr) == 60, len(dr))
claim("S5.1", "entropies between 0 and 5.7 nats", dr[:, 0].min() >= 0 and dr[:, 0].max() <= 5.7, (dr[:, 0].min(), dr[:, 0].max()))
gap = np.abs(dr[:, 1] - dr[:, 2]).max()
claim("S5.1", "drift agrees with (2/pi)H(W) to within 0.041", gap <= 0.041, gap)
corr = np.corrcoef(dr[:, 1], dr[:, 2])[0, 1]
claim("S5.1", "correlation 0.9998", round(corr, 4) == 0.9998, corr)
smax = max(r["scale"] for r in e1["transfer"])
claim("S5.1", "noise scale amplified 200-fold (max scale >= 200)", smax >= 200, smax)
claim("S5.1", "transfer law checked for alpha in {0.5,0.8,1.5} with 30 vectors",
      sorted(set(r["alpha"] for r in e1["transfer"])) == [0.5, 0.8, 1.5] and len(e1["transfer"]) == 30, len(e1["transfer"]))

# ------------------------------------------------------------------ Supplement S5.2 (trained networks)
def mlp(bits, law, T):
    return e5b[f"bits{bits}_{law}"][str(T)]


r07 = [mlp(b_, "a0.7_b0.0", 64)["mae_mean"] / mlp(b_, "a0.7_b0.0", 64)["mae_median"] for b_ in [4, 8, 32]]
claim("S5.2", "alpha=0.7 ratio between 1.9 and 2.5", within(r07, 1.9, 2.5), r07)
rc = [mlp(b_, law, 64)["mae_mean"] / mlp(b_, law, 64)["mae_median"] for b_ in [4, 8, 32] for law in ["a1.0_b0.0", "a1.0_b1.0"]]
claim("S5.2", "Cauchy ratios between 1.1 and 1.6", within(rc, 1.1, 1.6), (min(rc), max(rc)))
rb = [mlp(b_, law, 64)["mae_mean"] / mlp(b_, law, 64)["mae_median"] for b_ in [4, 8, 32] for law in ["a1.5_b0.0", "a2.0_b0.0"]]
claim("S5.2", "alpha>=1.5 ratios between 0.9 and 1.1", within(rb, 0.9, 1.1), (min(rb), max(rb)))
a, b = mlp(32, "a0.7_b0.0", 64)["mae_mean"], mlp(32, "a0.7_b0.0", 1)["mae_mean"]
claim("S5.2", "full precision alpha=0.7: 0.1725 vs 0.1771, within 3%", round(a, 4) == 0.1725 and round(b, 4) == 0.1771 and abs(a / b - 1) <= 0.03, (a, b))
fits07 = [e5b[f"bits{b_}_a0.7_b0.0"]["fit_rel"] for b_ in [4, 8, 32]]
fitsoth = [e5b[k]["fit_rel"] for k in e5b if "a0.7" not in k]
claim("S5.2", "fit errors 0.13-0.27 at alpha=0.7, below 0.1 otherwise", within(fits07, 0.13, 0.27) and max(fitsoth) < 0.1,
      (min(fits07), max(fits07), max(fitsoth)))

# ------------------------------------------------------------------ Section 6.5 (injected noise with CART forests, online news)
semi = e6["semi"]
claim("6.5", "six benchmarks", len(semi) == 6, list(semi))


def ratios(law):
    return [semi[d][law][m]["256"]["mean"] / semi[d][law][m]["256"]["med"] for d in semi for m in ["randforest", "cart_forest"]]


for law, lo, hi in [("a0.7_b0.0", 10, 61), ("a1.0_b1.0", 3.6, 12), ("a1.0_b0.0", 1.5, 4.9)]:
    rr = ratios(law)
    claim("6.5", f"ratios {lo}-{hi} for {law}", min(rr) >= lo - 0.05 and max(rr) <= hi + 0.05 and min(rr) < lo + 0.5, (min(rr), max(rr)))
rr = ratios("a1.5_b0.0") + ratios("a2.0_b0.0")
claim("6.5", "ratios 0.9-1.5 for alpha>=1.5", within(rr, 0.9, 1.5), (min(rr), max(rr)))
worse = all(semi[d][law][m]["256"]["mean"] > semi[d][law][m]["1"]["mean"] for d in semi for m in ["randforest", "cart_forest"] for law in ["a0.7_b0.0", "a1.0_b1.0"])
better = all(semi[d][law][m]["256"]["mean"] < semi[d][law][m]["1"]["mean"] for d in semi for m in ["randforest", "cart_forest"] for law in ["a1.5_b0.0", "a2.0_b0.0"])
claim("6.5", "256-tree mean forest worse than one tree (alpha=0.7, skewed Cauchy), better for alpha>=1.5", worse and better, (worse, better))
cart_up = [semi[d]["a0.7_b0.0"]["cart_forest"]["256"]["mean"] / semi[d]["a0.7_b0.0"]["cart_forest"]["1"]["mean"] for d in semi]
claim("1.1, 6.5", "CART, alpha=0.7: 256-tree mean forest 3.6 to 8.5 times one tree",
      3.6 <= min(cart_up) < 3.7 and 8.4 < max(cart_up) <= 8.5, (min(cart_up), max(cart_up)))
cart_mm = [semi[d]["a0.7_b0.0"]["cart_forest"]["256"]["mean"] / semi[d]["a0.7_b0.0"]["cart_forest"]["256"]["med"] for d in semi]
claim("1.1, 6.5", "CART, alpha=0.7: 256-tree mean forest 10 to 57 times the median forest",
      10 <= min(cart_mm) < 10.5 and 56.5 < max(cart_mm) <= 57, (min(cart_mm), max(cart_mm)))
c = semi["california"]["a0.7_b0.0"]["randforest"]
claim("6.5", "California alpha=0.7: 0.95 -> 4.3", round(c["1"]["mean"], 2) == 0.95 and round(c["256"]["mean"], 1) == 4.3, (c["1"]["mean"], c["256"]["mean"]))
news = e6["news"]
claim("6.5", "online news: 39,644 articles and 58 features", news["n"] == 39644 and news["d"] == 58, (news["n"], news["d"]))
hv = list(news["hill"].values())
claim("6.5", "Hill estimates between 1.45 and 1.71", within(hv, 1.45, 1.71), (min(hv), max(hv)))
rf = news["randforest"]
claim("6.5", "MedAE mean forest 1080.5 -> 1730.8, median forest 1080.5 -> 558",
      f'{rf["1"]["medae_mean"]:.1f}' == "1080.5" and f'{rf["512"]["medae_mean"]:.1f}' == "1730.8" and f'{rf["512"]["medae_median"]:.0f}' == "558",
      (rf["1"]["medae_mean"], rf["512"]["medae_mean"], rf["512"]["medae_median"]))
red = [1 - news[m]["512"]["mae_median"] / news[m]["512"]["mae_mean"] for m in ["randforest", "cart_forest"]]
claim("6.5", "MAE at T=512 lower by 23% and 32%", round(100 * red[0]) == 23 and round(100 * red[1]) == 32, red)
sl = [rf[str(T)]["loc_mean"] / rf[str(T)]["H"] for T in [2, 4, 8, 16]]
claim("6.5", "drift slope about 450 shares per nat for small entropies", within(sl, 400, 470), sl)

# ------------------------------------------------------------------ Supplement S6 (sampler check, recomputed live)
from scipy.stats import levy_stable  # noqa: E402
levy_stable.parameterization = "S1"
rng = np.random.default_rng(0)
worst = 0.0
for (al, be) in [(0.7, 0.0), (1.0, 1.0), (1.5, 0.5), (1.0, 0.0)]:
    x = rstable(al, be, 200000, rng=rng)
    worst = max(worst, np.max(np.abs(np.quantile(x, [0.25, 0.5, 0.75]) - levy_stable.ppf([0.25, 0.5, 0.75], al, be))))
claim("S6", "sampler quantiles agree with scipy to within 0.01", worst <= 0.01, worst)

# ------------------------------------------------------------------ report
nfail = 0
for where, text, ok, val in claims:
    print(f"{'PASS' if ok else 'FAIL'}  [{where}] {text}" + ("" if ok else f"   -> {val}"))
    nfail += (not ok)
print(f"\n{len(claims) - nfail}/{len(claims)} claims pass")
print("(rates: max |median exponent - theory| = %.3f, max |adaptive exponent - theory| = %.3f, adaptive/fixed median at n=3e5: lambda=1 %.2f-%.2f, theory %.2f-%.2f)"
      % (med_dev, ici_dev, min(r1), max(r1), min(rth), max(rth)))
sys.exit(1 if nfail else 0)
