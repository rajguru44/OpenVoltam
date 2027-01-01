#!/usr/bin/env python3
"""Make the five figures of the OpenVoltam paper.

  python3 make_figures.py            uses the saved ElectroKitty curves
  python3 make_figures.py --rerun    runs ElectroKitty again (pip install electrokitty)

Figures are saved in figures/ as 600 dpi PNG files. Old ones are removed first.
"""
import csv, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openvoltam as ov

HERE = os.path.dirname(os.path.abspath(__file__))
OUT, REF = os.path.join(HERE, "figures"), os.path.join(HERE, "reference", "electrokitty_curves.csv")
SETS = [("0.04 mL", "oil_0.04mL"), ("0.05 mL", "oil_0.05mL"), ("0.06 mL", "oil_0.06mL")]
D, C, A, WIN = 6.7e-6, 1e-6, 0.07, (-0.2, 0.6, -0.2)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#00795A", "#6B6B6B"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .8, "mathtext.default": "regular", "figure.constrained_layout.use": True})
EPOT = "Potential / V"


def letter(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", fontsize=10)


# ------------------------------------------------ Figure 1: how the program works
def figure1():
    fig, ax = plt.subplots(figsize=(6.5, 2.75), constrained_layout=False)
    fig.subplots_adjust(0.005, 0.01, 0.995, 0.99)
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")

    def box(x, w, head, lines, colour, y=5, h=32):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=colour, lw=1.4))
        ax.add_patch(plt.Rectangle((x, y + h - 6.5), w, 6.5, fc=colour, ec=colour, lw=1.4))
        ax.text(x + w / 2, y + h - 3.4, head, ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        for n, t in enumerate(lines):
            ax.text(x + 1.3, y + h - 10 - 4.6 * n, t, ha="left", va="center", fontsize=8)
    box(0.5, 20, "Input", ["Folder of CV files", "(one per scan rate)", "Concentration", "Diffusion coefficient"], GREY)
    box(26.5, 20, "Check", ["Scan rate in header", "Scan rate in name", "Potential window", "Sign of current"], GREY)
    box(52.5, 21, "Fit all scans", ["1  Uniform", "2  Spread of $k^0$", "3  Resistance", "4  Leak", "5  Spread with leak"], BLUE)
    box(79.5, 20, "Output", ["$E^0$, $k^0$, $\\alpha$, spread", "Misfit", "Leave-one-out range", "Prediction test", "CSV files"], GREEN)
    for x in (21, 47, 74):
        ax.annotate("", (x + 5.2, 21), (x, 21), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="black"))
    return fig


# ------------------------------------------------ Figure 2: against ElectroKitty
def electrokitty_curves():
    from electrokitty import ElectroKitty
    from electrokitty.ElectroKitty_parameter_distributions import gaussian_distribution
    rows = []
    for v, spread, nt, nx in ((.01, 0, 800, 30), (.1, 0, 800, 30), (.8, 0, 800, 30), (.1, .55, 800, 30)):
        s = ElectroKitty("E(1):a=b"); s.V_potential(-.2, .6, v, 0, 0, nt)
        k = 2.5e-5
        if spread:
            g = spread * np.log(10)
            k = (gaussian_distribution(np.log(k), g), 30, np.log(k) - 4 * g, np.log(k) + 4 * g, "log")
        s.create_simulation([[.5, k, .22]], [298.15, 0., 0., A * 1e-4], [D * 1e-4] * 2, [], [.001, nx, 1e-6, 0], [[], [0., 1.]])
        r = s.simulate()
        rows += [[v, spread, e, i] for e, i in zip(r[0], r[1])]
    with open(REF, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scan_rate_V_s", "spread_decades", "E_V", "i_A"])
        w.writerows([[a, b, f"{c:.6f}", f"{d:.6e}"] for a, b, c, d in rows])


def figure2():
    d = np.loadtxt(REF, delimiter=",", skiprows=1)
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9))

    def draw(ax, v, s, colour, mark, label):
        q = d[(d[:, 0] == v) & (d[:, 1] == s)]
        E, i = ov.simulate([v], WIN, .22, 2.5e-3, .5, A, D, C, N=len(q), spread=s)
        y = 1e6 / np.sqrt(v)
        ax.plot(E, i[:, 0] * y, color=colour, lw=1.2, label=label)
        ax.plot(q[8::26, 2], q[8::26, 3] * y, mark, mfc="none", mec=colour, ms=4, mew=.9)
    draw(axs[0], .01, 0, BLUE, "o", "10"); draw(axs[0], .1, 0, GREEN, "s", "100"); draw(axs[0], .8, 0, ORANGE, "^", "800")
    draw(axs[1], .1, 0, GREEN, "s", "Uniform"); draw(axs[1], .1, .55, BLUE, "o", "Spread, 0.55 decades")
    for ax, t in zip(axs, ("Scan rate / mV s$^{-1}$", "100 mV s$^{-1}$")):
        h = [plt.Line2D([], [], color=l.get_color(), marker=m, mfc="none", ms=4, lw=1.2, label=l.get_label())
             for l, m in zip([x for x in ax.lines if not x.get_label().startswith("_")], ("o", "s", "^") if ax is axs[0] else ("s", "o"))]
        ax.legend(handles=h, title=t, loc="upper left", alignment="left", title_fontsize=8)
        ax.set_xlabel(EPOT); ax.margins(.04)
        ax.set_ylim(-46, 62)
    axs[0].set_ylabel("$i\\,v^{-1/2}$ / µA (V s$^{-1}$)$^{-1/2}$")
    letter(axs[0], "a"); letter(axs[1], "b")
    return fig


# ------------------------------------------------ Figure 3: peak separation and whole curve
def peak(x, y, w=.012):
    j = np.argmax(y); m = abs(x - x[j]) < w
    p = np.polyfit(x[m] - x[j], y[m], 3); g = np.linspace(-w, w, 2001)
    return x[j] + g[np.argmax(np.polyval(p, g))]


def separation(E, i):
    h = np.argmax(E)
    return peak(E[:h], i[:h]) - peak(E[h + 1:], -i[h + 1:])


def figure3():
    f = ov.F / (ov.R * 298.15)
    psi = np.logspace(-1.3, 1.5, 45)
    curve = np.array([separation(*(lambda E, i: (E, i[:, 0]))(*ov.simulate(
        [.1], WIN, .22, p * np.sqrt(np.pi * D * f * .1), .5, A, D, C, N=1600))) for p in psi])
    v = np.array([.01, .03, .05, .1, .2, .3, .5, .8])
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.0))
    ax = axs[0]
    for lab, kw, c, m in (("Uniform", {}, GREY, "s"), ("Spread, 0.6 decades", {"spread": .6}, BLUE, "o"),
                          ("Resistance, 500 $\\Omega$", {"Ru": 500.}, ORANGE, "^")):
        E, i = ov.simulate(v, WIN, .22, 2.5e-3, .5, A, D, C, N=1600, **kw)
        s = np.array([separation(E, i[:, j]) for j in range(len(v))])
        k = 10 ** np.interp(s, curve[::-1], np.log10(psi)[::-1]) * np.sqrt(np.pi * D * f * v)
        ax.plot(v * 1e3, k * 1e3, "-", marker=m, color=c, ms=4.5, lw=1.2, label=lab)
        print(f"  {lab}: mean apparent k0 {k.mean()*1e3:.2f}, range {k.min()*1e3:.2f} to {k.max()*1e3:.2f} (x 1e-3 cm/s)")
    ax.set_xscale("log"); ax.set_xlim(8, 1000); ax.set_ylim(0, 3)
    ax.set_xticks([10, 30, 100, 300, 800]); ax.set_xticklabels(["10", "30", "100", "300", "800"]); ax.minorticks_off()
    ax.set_xlabel("Scan rate / mV s$^{-1}$"); ax.set_ylabel("Apparent $k^0$ / 10$^{-3}$ cm s$^{-1}$")
    ax.legend(loc="lower left"); letter(ax, "a")
    # whole-curve fit of the uneven electrode
    rng = np.random.default_rng(2)
    E, i = ov.simulate(v, WIN, .22, 2.5e-3, .5, A, D, C, 2e-6, N=1600, spread=.6)
    sc = [(a, np.r_[-.2, E], np.r_[0, y + rng.normal(0, .01 * abs(y).max(), len(y))], "") for a, y in zip(v, i.T)]
    ax = axs[1]; j = 3
    for m, c, ls in (("uniform", ORANGE, "-"), ("spread", BLUE, "-")):
        r = ov.fit(sc, m, D, C); z = 100 * (r["data"] - r["fit"])[:, j] / (np.ptp(r["data"][:, j]) / 2)
        x = np.arange(1, len(z) + 1) / len(z) * 1.6
        ax.plot(x[8:], z[8:], color=c, lw=1.1 if m == "uniform" else .8, label=f"{m.capitalize()} model, misfit {r['misfit']:.1f} %")
        print(f"  fit of uneven electrode, {m}: misfit {r['misfit']:.2f} %, spread {r['spread']:.2f}")
    ax.axhline(0, color="black", lw=.6); ax.axvline(.8, ymax=.78, color=GREY, lw=.8, ls=":")
    ax.set_xticks([0, .4, .8, 1.2, 1.6]); ax.set_xticklabels(["−0.2", "0.2", "0.6", "0.2", "−0.2"])
    ax.set_xlabel("Potential during the cycle / V"); ax.set_ylabel("Data − fit / % of peak height")
    ax.set_ylim(-16, 24); ax.set_xlim(0, 1.6); ax.legend(loc="upper left"); letter(ax, "b")
    return fig


# ------------------------------------------------ Figures 4 and 5: measured data
def load():
    out = []
    for lab, d in SETS:
        sc, _ = ov.load_folder(os.path.join(HERE, "data", d))
        out.append((lab, {m: ov.fit(sc, m, D, C) for m in ("uniform", "spread")}))
        print(f"  {lab}: misfit uniform {out[-1][1]['uniform']['misfit']:.2f} %, spread {out[-1][1]['spread']['misfit']:.2f} %")
    return out


def figure4(res):
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.0), sharey=True)
    cols = {10: ("#56B4E9", "o"), 100: (GREEN, "s"), 300: (ORANGE, "^"), 800: ("#3B2F8F", "D")}
    for ax, (lab, r), s in zip(axs, res, "abc"):
        r = r["spread"]
        for j, v in enumerate(r["v"]):
            k = int(round(v * 1000))
            if k in cols:
                c, m = cols[k]
                ax.plot(r["E"][::9], r["data"][::9, j] * 1e6, m, mfc="none", mec=c, ms=2.8, mew=.7)
                ax.plot(r["E"], r["fit"][:, j] * 1e6, color=c, lw=1.1)
        ax.set_title(f"$\\bf{{{s}}}$  {lab} oil", loc="left"); ax.set_xlabel(EPOT); ax.margins(.05)
        ax.set_xticks([-.2, 0, .2, .4, .6]); ax.axhline(0, color="black", lw=.5, zorder=0)
    axs[0].set_ylabel("Current / µA")
    h = [plt.Line2D([], [], color=c, marker=m, mfc="none", ms=4, lw=1.1, label=f"{k} mV s$^{{-1}}$") for k, (c, m) in cols.items()]
    fig.legend(handles=h, loc="outside lower center", ncols=4)
    return fig


def figure5(res):
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 4.0), sharex=True, sharey=True)
    for c, (lab, r) in enumerate(res):
        for k, m in enumerate(("uniform", "spread")):
            ax, q = axs[k, c], r[m]
            z = 100 * (q["data"] - q["fit"]) / (np.ptp(q["data"], axis=0) / 2)
            x = np.arange(1, len(z) + 1) / len(z) * 1.6
            col = ORANGE if m == "uniform" else BLUE
            ax.plot(x[8:], z[8:], color=col, lw=.5, alpha=.4)
            ax.plot(x[8:], z[8:].mean(1), color=col, lw=1.8)
            ax.axhline(0, color="black", lw=.6); ax.axvline(.8, color=GREY, lw=.8, ls=":")
            ax.text(.97, .97, f"misfit {q['misfit']:.1f} %", transform=ax.transAxes, ha="right", va="top", fontsize=8)
            if k == 0: ax.set_title(f"$\\bf{{{'abc'[c]}}}$  {lab} oil", loc="left")
    axs[0, 0].set_ylim(-26, 32); axs[0, 0].set_xlim(0, 1.6); axs[0, 0].set_xticks([0, .4, .8, 1.2, 1.6]); axs[0, 0].set_xticklabels(["−0.2", "0.2", "0.6", "0.2", "−0.2"])
    axs[0, 0].set_ylabel("Uniform model\nData − fit / %"); axs[1, 0].set_ylabel("Spread model\nData − fit / %")
    fig.supxlabel("Potential during the cycle / V", fontsize=9)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    for p in glob.glob(os.path.join(OUT, "Figure_*.png")): os.remove(p)
    if "--rerun" in sys.argv: electrokitty_curves()
    figs = {}
    print("Figure 1"); figs[1] = figure1()
    print("Figure 2"); figs[2] = figure2()
    print("Figure 3"); figs[3] = figure3()
    print("Figures 4 and 5"); res = load(); figs[4] = figure4(res); figs[5] = figure5(res)
    for n, f in figs.items(): f.savefig(os.path.join(OUT, f"Figure_{n}.png"), dpi=600)
    print("Saved:", ", ".join(sorted(os.listdir(OUT))))
    return figs


if __name__ == "__main__":
    main()
