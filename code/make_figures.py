"""Figures for the paper (PDF, written to ../paper)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, "..", "results")
PAP = os.path.join(HERE, "..", "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 3.6, "legend.frameon": False,
    "pdf.fonttype": 42, "font.family": "DejaVu Sans"})

# Diverging encoding around the Ribe line alpha = 1 (validated ordinal arms; gray midpoint).
STY = {
    (0.5, 0.0): dict(c="#9b1c1c", m="v", lab=r"$\alpha=0.5$"),
    (0.7, 0.0): dict(c="#ec4647", m="^", lab=r"$\alpha=0.7$"),
    (1.0, 0.0): dict(c="#8a8a8a", m="o", lab=r"$\alpha=1$"),
    (1.0, 1.0): dict(c="#3d3d3d", m="D", lab=r"$\alpha=1,\beta=1$", ls=(0, (4, 1.5, 1, 1.5))),
    (1.3, 0.0): dict(c="#84b9f3", m="s", lab=r"$\alpha=1.3$"),
    (1.5, 0.0): dict(c="#338ced", m="s", lab=r"$\alpha=1.5$"),
    (1.6, 0.0): dict(c="#2370cd", m="p", lab=r"$\alpha=1.6$"),
    (2.0, 0.0): dict(c="#0e3d7e", m="o", lab=r"$\alpha=2$"),
}


def key(a, b):
    return f"a{a}_b{b}"


def load(name):
    with open(os.path.join(RES, name)) as fh:
        return json.load(fh)


def style_ax(ax, logx=True, logy=True):
    if logx: ax.set_xscale("log")
    if logy: ax.set_yscale("log")
    ax.grid(True, which="major"); ax.grid(False, which="minor")
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def save(fig, name):
    fig.savefig(os.path.join(PAP, name), bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ Figure 1: phase diagram
def fig_phase():
    e2 = load("e2_ensemble_size.json")
    fig, axs = plt.subplots(1, 2, figsize=(5.45, 2.75), gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axs[0]
    x = np.linspace(0, 1, 200)
    ax.fill_between(x, 0, x, color="#fbd9d9", lw=0)                          # alpha < p*: diverges
    ax.fill_between(x, x, 2, color="#f1f1f1", lw=0)                          # alpha > p*, p* < 1: tempered
    ax.plot(x, x, color="#9b1c1c", lw=1.1, ls="--")
    ax.axhline(1, color="#3d3d3d", lw=1.2)
    ax.plot([1, 1], [1, 2], color="#2370cd", lw=3.0, solid_capstyle="butt")
    ax.plot([1, 1], [0, 1], color="#9b1c1c", lw=3.0, solid_capstyle="butt")
    ax.plot([1], [1], marker="o", color="#3d3d3d", ms=4, zorder=6, clip_on=False)
    ax.text(0.66, 0.30, "diverges\n" + r"($\alpha<p^\star$)", color="#9b1c1c", fontsize=6.8, ha="center")
    ax.text(0.30, 1.50, "tempered: bounded,\nnot consistent", color=INK2, fontsize=6.8, ha="center")
    ax.text(0.955, 1.62, "consistent", color="#2370cd", fontsize=6.8, ha="right")
    ax.text(0.03, 1.05, r"$\alpha=1$: scale frozen, drift $\vartheta H(W)$", color="#3d3d3d", fontsize=6.3)
    ax.text(0.40, 0.47, r"$\alpha=p^\star$", color="#9b1c1c", fontsize=6.4, rotation=37)
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 2)
    ax.set_xticks([0, 0.5, 0.8, 1.0])
    ax.set_xticklabels(["0\none\nlearner", "1/2\nShepard\n$\\kappa=2d$", "0.8\nShepard\n$\\kappa=1.25d$", "1\nNN,\nforests"],
                       fontsize=5.8)
    ax.set_xlabel(r"local exponent $p^\star(x)$ of the interpolation measure", labelpad=2)
    ax.set_ylabel(r"tail index $\alpha$ of the noise")
    ax.set_title("(a) mean aggregation: regimes", loc="left")
    ax.grid(False)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)

    ax = axs[1]
    fam = e2["forest_sub0.1"]
    Ts = sorted(int(t) for t in fam["profile"].keys())
    for (a, b) in [(0.5, 0.0), (0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.0)]:
        st = STY[(a, b)]; d = fam[key(a, b)]
        ym = [d[str(T)]["mae_mean"] for T in Ts]; yd = [d[str(T)]["mae_median"] for T in Ts]
        ax.plot(Ts, ym, color=st["c"], marker=st["m"], ls=st.get("ls", "-"), label=st["lab"])
        ax.plot(Ts, yd, color=st["c"], marker=st["m"], ls=":", lw=1.0, mfc="white")
    style_ax(ax)
    ax.set_xlabel("number of trees $T$"); ax.set_ylabel("median absolute error")
    ax.set_title("(b) forests: mean (solid) vs median (dotted)", loc="left")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h, l, ncol=2, loc="upper left", handlelength=2.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_phase.pdf")


# ------------------------------------------------------------------ Figure 2: Poisson-Dirichlet laws
def fig_pd():
    e4 = load("e4_poisson_dirichlet.json"); e9 = load("e9_pd_general_noise.json")
    fig, axs = plt.subplots(2, 2, figsize=(5.45, 4.3)); axs = axs.ravel()
    ax = axs[0]
    ratios = [1.25, 1.5, 2.0, 3.0, 5.0]
    ramp = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
    for ratio, c in zip(ratios, ramp):
        rows = sorted([r for r in e4["pd"] if r["d"] == 2 and r["ratio"] == ratio and r["where"] == "interior"], key=lambda r: r["n"])
        ax.plot([r["n"] for r in rows], [r["m2.0"] for r in rows], color=c, marker="o", label=fr"$\kappa/d={ratio}$")
        ax.axhline(1 - 1 / ratio, color=c, lw=0.8, ls="--")
    style_ax(ax, logy=False)
    ax.set_xlabel("$n$"); ax.set_ylabel(r"$\mathbb{E}\,\Lambda_2(W_n)$")
    ax.set_title(r"(a) $\mathbb{E}\Lambda_2\to 1-d/\kappa$ ($d=2$)", loc="left")
    ax.legend(fontsize=5.6, loc="lower right", ncol=2)
    ax = axs[1]
    cols = {"lognormal": "#f47230", "t1.5": "#2370cd", "exp": "#00b894"}
    labs = {"lognormal": "lognormal", "t1.5": "Student $t_{1.5}$", "exp": "centred exponential"}
    mks = {1.5: "v", 2.0: "o", 3.0: "s"}
    for kind in ["lognormal", "t1.5", "exp"]:
        for ratio in [1.5, 2.0, 3.0]:
            r = e9[f"ratio{ratio}_n1000000_{kind}"]
            ax.plot(r["q_lim"], r["q_emp"], ls="", marker=mks[ratio], color=cols[kind], mfc="white" if ratio != 2.0 else cols[kind],
                    label=labs[kind] if ratio == 2.0 else None)
    lim = [-3.3, 4.6]; ax.plot(lim, lim, color=INK, lw=0.8, ls="--")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"quantiles of $\sum_j P_j\xi_j$"); ax.set_ylabel(r"quantiles of the error, $n=10^6$")
    ax.set_title("(b) general noise (Theorem 4.4)", loc="left")
    h, l = ax.get_legend_handles_labels()
    h += [Line2D([], [], ls="", marker=mks[r], color=INK2, mfc="white") for r in [1.5, 2.0, 3.0]]
    l += [fr"$\kappa/d={r}$" for r in [1.5, 2.0, 3.0]]
    ax.legend(h, l, fontsize=5.4, loc="upper left")
    ax = axs[2]
    rows = e4["threshold"]; alist = sorted(set(r["alpha"] for r in rows))
    for ratio, c, m in [(1.25, "#9b1c1c", "v"), (2.0, "#3d3d3d", "o"), (4.0, "#2370cd", "s")]:
        sl = []
        for al in alist:
            rr = sorted([r for r in rows if r["ratio"] == ratio and r["alpha"] == al], key=lambda r: r["n"])
            ns = np.array([r["n"] for r in rr]); md = np.array([r["med"] for r in rr])
            sl.append(np.polyfit(np.log(ns[-4:]), np.log(md[-4:]), 1)[0])
        ax.plot(alist, sl, ls="", marker=m, color=c, label=fr"$\kappa/d={ratio}$")
        aa = np.linspace(0.25, 1.55, 100); ax.plot(aa, np.maximum(0, 1 - aa * ratio), color=c, lw=0.9)
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"noise index $\alpha$"); ax.set_ylabel(r"growth exponent of $\Lambda_\alpha(W_n)$")
    ax.set_title(r"(c) threshold $\alpha\kappa=d$", loc="left"); ax.legend(fontsize=6)
    ax = axs[3]
    cl = e4["classif"]
    for ratio, c, m in [(1.5, "#9b1c1c", "v"), (2.0, "#3d3d3d", "o"), (3.0, "#2370cd", "s")]:
        rr = sorted([r for r in cl if r["ratio"] == ratio], key=lambda r: r["p"])
        q = [r["p"] for r in rr]
        ax.errorbar(q, [r["sim"] for r in rr], yerr=[2 * r["sim_se"] for r in rr], ls="", marker=m, color=c, mfc="white",
                    capsize=1.5, lw=0.8, label=fr"$\kappa/d={ratio}$")
        ax.plot(q, [r["exact"] for r in rr], color=c, lw=1.0)
    ax.plot([0, 0.3], [0, 0.3], color=INK2, lw=0.7, ls="--")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"flip probability $q$"); ax.set_ylabel("classification error")
    ax.set_title("(d) classification: exact limits (lines)", loc="left"); ax.legend(fontsize=5.8, loc="upper left")
    fig.tight_layout(w_pad=0.9, h_pad=1.1)
    save(fig, "fig_pd.pdf")


# ------------------------------------------------------------------ Figure 3: rates at fixed schedules, adaptive rule
LAWS8 = [("stable", 0.7, 0.0), ("stable", 1.0, 0.0), ("stable", 1.0, 1.0), ("stable", 1.3, 0.0), ("stable", 1.6, 0.0),
         ("stable", 2.0, 0.0), ("student", 0.8, None), ("student", 1.5, None), ("student", 3.0, None)]
TSTY = {0.8: dict(c="#ec4647", m="^", lab=r"$t_{0.8}$"), 1.5: dict(c="#338ced", m="s", lab=r"$t_{1.5}$"),
        3.0: dict(c="#0e3d7e", m="o", lab=r"$t_{3}$")}


def e8key(d, kind, a, b):
    return f"d{d}_{kind}_a{a}" + (f"_b{b}" if kind == "stable" else "")


def fig_rates():
    e8 = load("e8_rates_doa_lepski.json")
    fig, axs = plt.subplots(1, 2, figsize=(5.45, 2.85), sharey=False)
    for ax, d in zip(axs, [1, 2]):
        meds, ici = [], []
        for kind, a, b in LAWS8:
            rows = e8[e8key(d, kind, a, b)]; ns = np.array([r["n"] for r in rows])
            ym = np.array([r["medabs_mean"] for r in rows])
            meds.append([r["medabs_median"] for r in rows]); ici.append([r["medabs_ici_one"] for r in rows])
            if kind == "stable":
                st = STY[(a, b)]; ax.plot(ns, ym, color=st["c"], marker=st["m"], ls=st.get("ls", "-"), label="mean, " + st["lab"])
            else:
                st = TSTY[a]; ax.plot(ns, ym, color=st["c"], marker=st["m"], ls=(0, (2, 1.2)), mfc="white", label="mean, " + st["lab"])
        meds = np.array(meds); ici = np.array(ici)
        ax.fill_between(ns, meds.min(0), meds.max(0), color="#9c9c9c", alpha=0.35, lw=0)
        ax.plot(ns, np.median(meds, 0), color=INK, ls=":", lw=1.3, label="median, fixed $r_n$ (band: nine laws)")
        ax.plot(ns, np.median(ici, 0), color=INK, ls="--", lw=1.1, marker="x", ms=3, label=r"median, adaptive rule ($\lambda=1$)")
        style_ax(ax); ax.set_xlabel("sample size $n$"); ax.set_ylabel("median absolute error")
        ax.set_title(fr"({'ab'[d-1]}) $d={d}$, $s=1$, fixed schedules", loc="left")
    h, l = axs[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2, rect=(0, 0.2, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=5.7, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_rates.pdf")


# ------------------------------------------------------------------ Figure 4: ensemble size laws
def fig_size():
    e2 = load("e2_ensemble_size.json")
    panels = [(e2["forest"], "(a) forest, interpolating"),
              (e2["forest_sub0.1"], "(b) forest, subsampling rate $0.1$"),
              (e2["bagged_nn_r0.02"], "(c) bagged 1-NN, $r=0.02$"),
              (e2["shepard_k1.25d"], r"(d) random metric, $\kappa=1.25d$")]
    fig, axs = plt.subplots(2, 2, figsize=(5.45, 4.1), sharey=True); axs = axs.ravel()
    for ax, (fam, title) in zip(axs, panels):
        for (a, b) in [(0.5, 0.0), (0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.0)]:
            k = key(a, b)
            if k not in fam: continue
            st = STY[(a, b)]
            Ts = sorted(int(t) for t in fam[k].keys())
            ax.plot(Ts, [fam[k][str(T)]["med_abs_noise"] for T in Ts], color=st["c"], marker=st["m"], ls=st.get("ls", "-"),
                    label=st["lab"])
        style_ax(ax); ax.set_title(title, loc="left", fontsize=7.5); ax.set_xlabel("ensemble size $T$")
    axs[0].set_ylabel("median |noise part|"); axs[2].set_ylabel("median |noise part|")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(w_pad=0.6, h_pad=1.0, rect=(0, 0.05, 1, 1))
    save(fig, "fig_size.pdf")


# ------------------------------------------------------------------ Figure 5: real covariate designs
def fig_real():
    e7 = load("e7_realdesign.json")
    dsets = list(e7.keys())
    fig, axs = plt.subplots(1, 2, figsize=(5.45, 2.55))
    ax = axs[0]
    for kind, c, m, lab in [("sym0.7", "#ec4647", "^", r"$\alpha=0.7$"), ("sym1.5", "#338ced", "s", r"$\alpha=1.5$")]:
        P = np.concatenate([np.array(e7[ds][kind]["scatter_pred"]).ravel() for ds in dsets])
        E = np.concatenate([np.array(e7[ds][kind]["scatter_emp"]).ravel() for ds in dsets])
        ax.plot(P, E, ls="", marker=m, ms=1.6, alpha=0.35, color=c, mew=0, label=lab)
    lim = [0.05, 40]; ax.plot(lim, lim, color=INK, lw=0.8, ls="--")
    style_ax(ax); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"predicted ratio $\Lambda_\alpha(W_T(x))^{1/\alpha}$"); ax.set_ylabel("observed spread ratio")
    ax.set_title("(a) scale of the noise part", loc="left")
    leg = ax.legend(loc="upper left", markerscale=3)
    for lh in leg.legend_handles: lh.set_alpha(1)
    ax = axs[1]
    for kind, c, m, lab in [("skew1", "#3d3d3d", "o", r"$\alpha=1,\ \beta=1$"), ("lognormal", "#f47230", "D", "lognormal control")]:
        H = np.concatenate([np.array(e7[ds][kind]["scatter_H"]).ravel() for ds in dsets])
        L = np.concatenate([np.array(e7[ds][kind]["scatter_loc"]).ravel() for ds in dsets])
        ax.plot(H, L, ls="", marker=m, ms=1.6, alpha=0.3, color=c, mew=0, label=lab)
    hh = np.linspace(0, 7.2, 50)
    ax.plot(hh, hh / np.pi, color=INK, lw=0.9, ls="--", label=r"$\vartheta H$, $\vartheta=1/\pi$")
    mm = e7[dsets[0]]["lognormal"]["mean_minus_median"]
    ax.axhline(mm, color="#f47230", lw=0.9, ls=":", label=r"$\mathbb{E}\xi-\mathrm{med}\,\xi$ (control)")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"entropy $H(W_T(x))$"); ax.set_ylabel("location shift of the noise part")
    ax.set_title("(b) entropic drift and a control", loc="left")
    leg = ax.legend(loc="upper left", fontsize=5.8, markerscale=3)
    for lh in leg.legend_handles: lh.set_alpha(1)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig_real.pdf")


# ------------------------------------------------------------------ Supplementary figures
def fig_supp_exact():
    e1 = load("e1_exactness.json"); e2 = load("e2_ensemble_size.json"); e4 = load("e4_poisson_dirichlet.json")
    fig, axs = plt.subplots(2, 2, figsize=(5.45, 4.1)); axs = axs.ravel()
    ax = axs[0]
    for beta, c, m in [(0.5, "#84b9f3", "s"), (1.0, "#0e3d7e", "o")]:
        rows = [r for r in e1["ribe"] if r["beta"] == beta]
        N = [r["N"] for r in rows]; q = np.array([r["q"] for r in rows])
        ax.fill_between(N, q[:, 1], q[:, 3], color=c, alpha=0.18, lw=0)
        ax.plot(N, q[:, 2], color=c, marker=m, label=fr"$\beta={beta}$: median")
        ax.plot(N, [r["exact_median"] for r in rows], color=c, ls=":", lw=1.0)
        ax.axhline(2 * beta / np.pi, color=c, lw=0.8, ls="--")
    style_ax(ax, logy=False)
    ax.set_xlabel("$N$"); ax.set_ylabel(r"$\sum_{i\leq N}\xi_i\,/\,(N\log N)$")
    ax.set_title(r"(a) constants from noise", loc="left")
    ax.legend(loc="upper right", fontsize=6)
    ax = axs[1]
    H = np.array([r["H"] for r in e1["drift"]]); sh = np.array([r["shift"] for r in e1["drift"]])
    ax.plot(H, sh, ls="", marker="o", ms=3, color="#2370cd", mfc="white")
    xx = np.linspace(0, H.max() * 1.05, 10); ax.plot(xx, 2 / np.pi * xx, color=INK, lw=0.9, ls="--")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"entropy $H(W)$"); ax.set_ylabel("location shift")
    ax.set_title(r"(b) drift $=\frac{2}{\pi}H(W)$", loc="left")
    ax = axs[2]
    names = {"forest": "forest", "forest_sub0.1": "subsampled forest", "bagged_nn_r0.02": "bagged 1-NN",
             "shepard_k2d": r"Shepard $\kappa=2d$", "shepard_k1.25d": r"Shepard $\kappa=1.25d$"}
    mk = ["o", "s", "^", "D", "v"]
    for i, (fam, lab) in enumerate(names.items()):
        s = e2[fam]["a1.0_b1.0"]["1024"]
        ax.plot(s["xi_q"], s["resid_q"], ls="", marker=mk[i], ms=3.5, color=["#257de0", "#f47230", "#00b894", "#3d3d3d", "#6a4ce2"][i],
                mfc="white", label=lab)
    lim = [-1.5, 7.5]; ax.plot(lim, lim, color=INK, lw=0.8, ls="--")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"quantiles of $\xi_1$"); ax.set_ylabel(r"quantiles of $N_\mu-\vartheta H(W_T)$")
    ax.set_title(r"(c) exact law, $T=1024$", loc="left")
    ax.legend(fontsize=5.4, loc="upper left")
    ax = axs[3]
    mf = e4["manifold"]
    for n, c, m in [(10000, "#84b9f3", "s"), (100000, "#2370cd", "o"), (1000000, "#0e3d7e", "D")]:
        rr = sorted([r for r in mf if r["n"] == n], key=lambda r: r["kappa"])
        ax.plot([r["kappa"] for r in rr], [r["m2"] for r in rr], ls="", marker=m, color=c, label=f"$n=10^{int(np.log10(n))}$")
    kk = np.linspace(2.2, 10.5, 100)
    ax.plot(kk, 1 - 2 / kk, color=INK, lw=1.0, label=r"$1-2/\kappa$ (intrinsic)")
    ax.plot(kk, np.maximum(0, 1 - 5 / kk), color=INK2, lw=1.0, ls="--", label=r"$1-5/\kappa$ (ambient)")
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"$\kappa$"); ax.set_ylabel(r"$\mathbb{E}\,\Lambda_2(W)$")
    ax.set_title(r"(d) 2-d sheet in $\mathbb{R}^5$", loc="left"); ax.legend(fontsize=5.6, loc="lower right")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    save(fig, "fig_supp_exact.pdf")



def fig_supp_real():
    e6 = load("e6_realdata.json")
    semi = e6["semi"]; dsets = [k for k in semi.keys()]
    fig = plt.figure(figsize=(5.45, 4.3))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axs[0]
    laws = [(0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.0)]
    for j, (a, b) in enumerate(laws):
        st = STY[(a, b)]
        ys = [semi[ds][key(a, b)]["randforest"]["256"]["mean"] / semi[ds][key(a, b)]["randforest"]["256"]["med"] for ds in dsets]
        yc = [semi[ds][key(a, b)]["cart_forest"]["256"]["mean"] / semi[ds][key(a, b)]["cart_forest"]["256"]["med"] for ds in dsets]
        xs = np.arange(len(dsets)) + (j - 2) * 0.13
        ax.plot(xs, ys, ls="", marker=st["m"], color=st["c"], label=st["lab"])
        ax.plot(xs, yc, ls="", marker=st["m"], color=st["c"], mfc="white")
    ax.axhline(1, color=INK2, lw=0.8)
    ax.set_yscale("log"); ax.set_xticks(np.arange(len(dsets))); ax.set_xticklabels([d.replace("_", " ") for d in dsets], fontsize=6.8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.set_ylabel("MedAE ratio, mean / median")
    ax.set_title("(a) injected noise, $T=256$", loc="left")
    ax.legend(fontsize=6.2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.set_ylim(0.6, 200)
    news = e6["news"]
    ax = axs[1]
    Ts = sorted(int(t) for t in news["randforest"].keys())
    for nm, mk, lab in [("randforest", "o", "random splits"), ("cart_forest", "s", "CART")]:
        ax.plot(Ts, [news[nm][str(T)]["medae_mean"] for T in Ts], color="#9b1c1c", marker=mk, label=f"mean, {lab}")
        ax.plot(Ts, [news[nm][str(T)]["medae_median"] for T in Ts], color="#2370cd", marker=mk, ls=":", label=f"median, {lab}")
    style_ax(ax, logy=False); ax.set_xlabel("number of trees $T$"); ax.set_ylabel("median absolute error (shares)")
    hill = np.median(list(news["hill"].values()))
    ax.set_title(fr"(b) news shares, $\hat\alpha\approx{hill:.1f}$", loc="left"); ax.legend(fontsize=5.6, loc="upper left")
    ax = axs[2]
    H = [news["randforest"][str(T)]["H"] for T in Ts]; L = [news["randforest"][str(T)]["loc_mean"] for T in Ts]
    ax.plot(H, L, color="#9b1c1c", marker="o")
    for T, h, l in zip(Ts, H, L):
        if T in (1, 8, 64, 512): ax.annotate(f"T={T}", (h, l), xytext=(3, -8), textcoords="offset points", fontsize=5.8, color=INK2)
    style_ax(ax, logx=False, logy=False)
    ax.set_xlabel(r"mean entropy $\overline{H}(W_T)$"); ax.set_ylabel("location of mean forest (shares)")
    ax.set_title("(c) drift of mean aggregation", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_supp_real.pdf")



def fig_mlp():
    path = os.path.join(RES, "e5b_mlp.json")
    if not os.path.exists(path): return
    e5 = load("e5b_mlp.json")
    fig, axs = plt.subplots(1, 3, figsize=(5.45, 2.2), sharey=True)
    for ax, bits in zip(axs, [4, 8, 32]):
        for (a, b) in [(0.7, 0.0), (1.0, 0.0), (1.0, 1.0), (1.5, 0.0), (2.0, 0.0)]:
            k = f"bits{bits}_a{a}_b{b}"
            if k not in e5: continue
            st = STY[(a, b)]
            Ts = sorted(int(t) for t in e5[k].keys() if t.isdigit())
            ax.plot(Ts, [e5[k][str(T)]["mae_mean"] for T in Ts], color=st["c"], marker=st["m"], ls=st.get("ls", "-"), label=st["lab"])
            ax.plot(Ts, [e5[k][str(T)]["mae_median"] for T in Ts], color=st["c"], marker=st["m"], ls=":", lw=1.0, mfc="white")
        style_ax(ax); ax.set_xlabel("ensemble size $T$")
        ax.set_title(f"({'abc'[[4, 8, 32].index(bits)]}) {bits}-bit weights" if bits < 32 else "(c) full precision", loc="left")
    axs[0].set_ylabel("median absolute error")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.08, 1, 1))
    save(fig, "fig_mlp.pdf")


if __name__ == "__main__":
    fig_phase(); fig_pd(); fig_rates(); fig_size(); fig_real()
    fig_supp_exact(); fig_supp_real(); fig_mlp()
