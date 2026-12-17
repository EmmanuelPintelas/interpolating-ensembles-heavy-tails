"""Table 3 of the paper (the file name is kept from an earlier version): fitted rate exponents at the theoretical schedules (from results/e8_rates_doa_lepski.json).

Prints the LaTeX rows and a summary of the adaptive rule. The same function is used by check_paper_numbers.py.
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
LAWS = [("stable", 0.7, 0.0, r"$\alpha=0.7$"), ("stable", 1.0, 0.0, r"$\alpha=1$"), ("stable", 1.0, 1.0, r"$\alpha=1$, $\beta=1$"),
        ("stable", 1.3, 0.0, r"$\alpha=1.3$"), ("stable", 1.6, 0.0, r"$\alpha=1.6$"), ("stable", 2.0, 0.0, r"$\alpha=2$"),
        ("student", 0.8, None, r"Student $t_{0.8}$"), ("student", 1.5, None, r"Student $t_{1.5}$"), ("student", 3.0, None, r"Student $t_{3}$")]


def key(d, kind, a, b):
    return f"d{d}_{kind}_a{a}" + (f"_b{b}" if kind == "stable" else "")


def slope(ns, ys):
    return -np.polyfit(np.log(ns), np.log(ys), 1)[0]


def theory_mean(a, d, s=1.0):
    if a <= 1:
        return 0.0
    a = min(a, 2.0)                      # finite variance: the minimax exponent s/(2s+d)
    return s * (a - 1) / (s * a + d * (a - 1))


def table(e8):
    out = {}
    for d in [1, 2]:
        for kind, a, b, lab in LAWS:
            rows = e8[key(d, kind, a, b)]
            ns = np.array([r["n"] for r in rows])
            g = lambda k: slope(ns, np.array([r[k] for r in rows]))
            out[(d, kind, a, b)] = dict(mean=g("medabs_mean"), median=g("medabs_median"), ici1=g("medabs_ici_one"),
                                        icith=g("medabs_ici_theory"), th_mean=theory_mean(a, d), th_med=1.0 / (2 + d),
                                        ratio1=rows[-1]["medabs_ici_one"] / rows[-1]["medabs_median"],
                                        ratioth=rows[-1]["medabs_ici_theory"] / rows[-1]["medabs_median"],
                                        mean_last=rows[-1]["medabs_mean"], med_last=rows[-1]["medabs_median"])
    return out


def fmt(v):
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


if __name__ == "__main__":
    e8 = json.load(open(os.path.join(RES, "e8_rates_doa_lepski.json")))
    t = table(e8)
    lines = []
    for kind, a, b, lab in LAWS:
        cells = []
        for d in [1, 2]:
            r = t[(d, kind, a, b)]
            cells += [f"${fmt(r['mean'])}$", f"${fmt(r['th_mean'])}$", f"${fmt(r['median'])}$", f"${fmt(r['ici1'])}$"]
        lines.append(lab + " & " + " & ".join(cells) + r"\\")
        print(lines[-1])
    with open(os.path.join(HERE, "table2.tex"), "w", encoding="utf-8") as fh:
        fh.write("% rows of Table 3, written by make_table2.py\n\\label{tab:rates}\n" + "\n".join(lines) + "\n\\end{tabular}\n")
    r1 = [t[k]["ratio1"] for k in t]; rth = [t[k]["ratioth"] for k in t]
    print("adaptive(lambda=1)/fixed median at n=3e5: %.2f - %.2f" % (min(r1), max(r1)))
    print("adaptive(theory)/fixed median at n=3e5: %.2f - %.2f" % (min(rth), max(rth)))
    print("ici theory exponents:", {k: round(v["icith"], 2) for k, v in t.items()})
    print("max |median - theory|:", round(max(abs(v["median"] - v["th_med"]) for v in t.values()), 3))
    print("max |ici1 - theory|:", round(max(abs(v["ici1"] - v["th_med"]) for v in t.values()), 3))
    print("mean/median ratio at n=3e5 for alpha=1.3, t1.5:", {k: round(v["mean_last"] / v["med_last"], 2) for k, v in t.items() if k[2] in (1.3, 1.5)})
