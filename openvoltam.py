#!/usr/bin/env python3
"""OpenVoltam: fit whole cyclic voltammograms at all scan rates together.

Model: one-electron transfer, planar diffusion, both forms with the same D,
Butler-Volmer kinetics, constant double-layer capacitance.
Options: a spread of rate constants over the surface, uncompensated resistance,
or a sloping background (leak), alone or with the spread.

  python3 openvoltam.py --test
  python3 openvoltam.py "folder with CV files" --conc 1.0 --D 6.7e-6

Author: Gururaj Kudur Jayaprakash. Licence: MIT.
"""
import argparse, csv, glob, os, re, sys
import numpy as np
from scipy.optimize import least_squares

__version__ = "1.0.0"
F, R = 96485.332, 8.314463
MODELS = ("uniform", "spread", "resistance", "leak", "spread+leak")


# ---------------------------------------------------------------- reading
def read_cv(path):
    """Return (scan rate V/s, E in V, i in A, list of warnings). First cycle only.
    Oxidation is made positive, whatever sign the instrument used."""
    text = open(path, errors="ignore").read()
    head, _, body = text.partition("Potential/V")
    warn, name = [], os.path.basename(path)
    m = re.search(r"Scan Rate \(V/s\)\s*=\s*([-+\d.eE]+)", head) if body else None
    n = re.search(r"(\d+(?:\.\d+)?)\s*mv", name, re.I)
    if m:
        v = float(m[1])
        if n and abs(float(n[1]) / 1000 - v) > 1e-6:
            warn.append(f"{name}: name says {n[1]} mV/s, file says {v*1000:g} mV/s; file used")
    elif n:
        v, body = float(n[1]) / 1000, body or text
    else:
        raise ValueError("no scan rate in the file or its name")
    rows = []
    for line in body.splitlines():
        try:
            rows.append([float(x) for x in re.split(r"[,;\s]+", line.strip())[:2]])
        except ValueError:
            continue
    d = np.array([r for r in rows if len(r) == 2])
    if len(d) < 50:
        raise ValueError("fewer than 50 data points")
    E, i = d[:, 0], d[:, 1]
    if np.ptp(E) > 10:
        raise ValueError("potential looks like mV; convert it to V first")
    s = np.sign(np.diff(E))
    turn = np.flatnonzero(s * s[0] < 0)
    if not len(turn):
        raise ValueError("only one sweep, no return sweep")
    back = np.flatnonzero(s[turn[0]:] * s[0] > 0)
    end = turn[0] + back[0] + 1 if len(back) else len(E)
    E, i = E[:end], i[:end]
    if np.sum(i[1:] * np.sign(np.diff(E))) < 0:
        i = -i
    return v, E, i, warn


def load_folder(folder):
    scans, notes = [], []
    for p in sorted(glob.glob(os.path.join(folder, "*"))):
        if not p.lower().endswith((".txt", ".csv")):
            continue
        try:
            v, E, i, w = read_cv(p)
            scans.append((v, E, i, os.path.basename(p))); notes += w
        except ValueError as e:
            notes.append(f"{os.path.basename(p)}: skipped ({e})")
    scans.sort(key=lambda s: s[0])
    if scans:
        w0 = [(s[1][0], s[1][np.argmax(abs(s[1] - s[1][0]))], s[1][-1]) for s in scans]
        ref = np.median(w0, axis=0)
        keep = [max(abs(np.array(w) - ref)) < 0.01 for w in w0]
        notes += [f"{s[3]}: skipped (different potential window)" for s, k in zip(scans, keep) if not k]
        scans = [s for s, k in zip(scans, keep) if k]
    return scans, notes


# ---------------------------------------------------------------- simulation
def simulate(v, window, E0, k0, alpha, area, D, conc, Cdl=0.0, Ru=0.0,
             spread=0.0, T=298.15, N=400):
    """CV at every scan rate in v (V/s). Returns E (N,) and i (N, len(v)) in A.
    window = (start, turn, end) in V; k0 cm/s; area cm2; D cm2/s; conc mol/cm3;
    Cdl F; Ru ohm; spread = standard deviation of log10(k0) over the surface.
    Upward first sweep: reduced form in solution. Downward: oxidised form."""
    v = np.atleast_1d(np.asarray(v, float))
    sgn = 1.0 if window[1] > window[0] else -1.0
    a, b, c = (sgn * np.array(window)).tolist()
    E0, al = sgn * E0, alpha if sgn > 0 else 1 - alpha
    f, rD, nv = F / (R * T), np.sqrt(D), len(v)
    length = (b - a) + (b - c)
    x = length * np.arange(1, N + 1) / N
    E = np.where(x <= b - a, a + x, 2 * b - a - x)
    dt = length / v / N
    P = 4 / 3 * (np.arange(N + 2)[:, None] * dt) ** 1.5 / np.sqrt(np.pi)
    w = np.vstack([P[1:2], P[2:] - 2 * P[1:-1] + P[:-2]]) / dt      # semi-integral weights
    if spread > 1e-6:
        g, h = np.polynomial.hermite_e.hermegauss(9)
        k, share = k0 * 10 ** (spread * g), h / h.sum()
    else:
        k, share = np.array([k0]), np.array([1.0])
    k, q = k[:, None], F * conc * rD * area * share[:, None]
    iF, it = np.zeros((N, len(k), nv)), np.zeros((N, nv))
    u, Eold = np.full(nv, a), a

    def current(p, H):
        z = np.clip(f * (p - E0), -60, 60)
        ka, kc = k * np.exp((1 - al) * z), k * np.exp(-al * z)
        y = (q / rD) * (ka - (ka + kc) * H / q) / (1 + (ka + kc) * w[0] / rD)
        return y, y.sum(0) + Cdl * (p - u) / dt

    for n in range(N):
        H = np.einsum("jv,jsv->sv", w[1:n + 1][::-1], iF[:n]) if n else np.zeros((len(k), nv))
        p = np.full(nv, E[n])
        if Ru > 0:
            p = u + E[n] - Eold
            for _ in range(30):
                i0 = current(p, H)[1]
                slope = (current(p + 1e-6, H)[1] - i0) / 1e-6
                step = np.clip((p + Ru * i0 - E[n]) / (1 + Ru * slope), -.05, .05)
                p = p - step
                if np.abs(step).max() < 1e-9:
                    break
        iF[n], it[n] = current(p, H)
        u, Eold = p, E[n]
    return sgn * E, sgn * it


# ---------------------------------------------------------------- fitting
def fit(scans, model="uniform", D=6.7e-6, conc=1e-6, T=298.15, N=400, start=None):
    """Fit all scans [(v, E, i, name), ...] with one set of parameters."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}")
    v = np.array([s[0] for s in scans])
    E1 = scans[0][1]
    window = (E1[0], E1[np.argmax(abs(E1 - E1[0]))], E1[-1])
    sgn = 1 if window[1] > window[0] else -1
    L = abs(window[1] - window[0]) + abs(window[1] - window[2])
    grid = L * np.arange(1, N + 1) / N
    Y, guess = [], []
    for s in scans:
        path = np.r_[0, np.cumsum(abs(np.diff(s[1])))]
        Y.append(np.interp(grid * path[-1] / L, path, s[2]))
        mid = np.argmax(abs(s[1] - s[1][0]))
        y = sgn * s[2]
        pf, pb = np.argmax(y[:mid]), mid + np.argmin(y[mid:])
        guess.append([(s[1][pf] + s[1][pb]) / 2, np.ptp(y) / 2 /
                      (0.4463 * F * conc * np.sqrt(F * s[0] * D / (R * T)))])
    Y = np.array(Y).T
    W = np.ptp(Y, axis=0) / 2
    Eg, Ag = np.median(guess, axis=0)
    names = ["E0", "log10 k0", "alpha", "log10 area", "log10 Cdl/uF"]
    lo = [Eg - .15, -6, .2, np.log10(Ag) - 1, -3]
    hi = [Eg + .15, 1, .8, np.log10(Ag) + 1, 3]
    sc = [.01, .2, .1, .05, .3]
    if "spread" in model:
        names.append("spread"); lo.append(0); hi.append(3); sc.append(.3)
    if model == "resistance":
        names.append("Ru/kohm"); lo.append(0); hi.append(20); sc.append(.3)

    if "leak" in model:
        names.append("leak/uS"); lo.append(0); hi.append(100); sc.append(3)

    def curve(p):
        kw = {"spread": p[5]} if "spread" in model else {"Ru": p[5] * 1e3} if model == "resistance" else {}
        e, i = simulate(v, window, p[0], 10 ** p[1], p[2], 10 ** p[3], D, conc,
                        10 ** p[4] * 1e-6, T=T, N=N, **kw)
        if "leak" in model:
            i = i + p[-1] * 1e-6 * (e - e.mean())[:, None]
        return e, i

    def resid(p, full=False):
        e, i = curve(p)
        r = ((i - Y) / W)[N // 50:]
        off = r.mean(0)                                   # instrument offset, one per scan
        return (r - off, e, i - off * W) if full else (r - off).ravel()

    starts = [start] if start is not None else [
        [Eg, k, .5, np.log10(Ag), 0] + [.3] * (len(names) - 5) for k in (-3.5, -2)]
    best = None
    for x0 in starts:
        x0 = np.clip(x0, np.array(lo) + 1e-6, np.array(hi) - 1e-6)
        s = least_squares(resid, x0, bounds=(lo, hi), x_scale=sc, diff_step=1e-3, max_nfev=60)
        if best is None or s.cost < best.cost:
            best = s
    p = best.x
    r, e, i = resid(p, True)
    edge = [n for n, q, a, b in zip(names, p, lo, hi)
            if min(q - a, b - q) < 0.002 * (b - a) and n not in ("log10 Cdl/uF",)]
    return dict(model=model, p=p, names=names, E0=p[0], k0=10 ** p[1], alpha=p[2],
                area=10 ** p[3], Cdl=10 ** p[4] * 1e-6,
                spread=p[5] if "spread" in model else 0.0, leak=p[-1] if "leak" in model else 0.0,
                Ru=p[5] * 1e3 if model == "resistance" else 0.0,
                misfit=100 * np.sqrt(np.mean(r ** 2)), at_limit=edge,
                v=v, E=e, data=Y, fit=i, D=D, conc=conc, T=T)


def predict(res, scans):
    """Misfit (% of peak height) for scans that were not used in the fit res."""
    N, E1 = len(res["E"]), scans[0][1]
    window = (E1[0], E1[np.argmax(abs(E1 - E1[0]))], E1[-1])
    e, i = simulate([s[0] for s in scans], window, res["E0"], res["k0"], res["alpha"], res["area"],
                    res["D"], res["conc"], res["Cdl"], res["Ru"], res["spread"], res["T"], N)
    i = i + res["leak"] * 1e-6 * (e - e.mean())[:, None]
    out = []
    for j, s in enumerate(scans):
        path = np.r_[0, np.cumsum(abs(np.diff(s[1])))]
        y = np.interp(path[-1] * np.arange(1, N + 1) / N, path, s[2])
        z = ((i[:, j] - y) / (np.ptp(y) / 2))[N // 50:]
        out.append(np.mean((z - z.mean()) ** 2))
    return 100 * np.sqrt(np.mean(out))


def leave_one_out(scans, res, N=400):
    """Refit leaving out each scan rate in turn; the range shows how stable the answer is."""
    return [fit(scans[:j] + scans[j + 1:], res["model"], res["D"], res["conc"],
                res["T"], N, start=res["p"]) for j in range(len(scans))]


# ---------------------------------------------------------------- self-test
def self_test():
    D, c, A, f = 6.7e-6, 1e-6, .07, F / (R * 298.15)
    ok = True

    def check(label, got, want, tol):
        nonlocal ok
        good = abs(got - want) <= tol; ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {label}: got {got:.5g}, expected {want:.5g} (+/- {tol:.2g})")

    def dEp(k, N=3200):
        E, i = simulate([.1], (-.2, .6, -.2), .2, k, .5, A, D, c, N=N)
        h = N // 2
        return i[:, 0].max(), 1000 * (E[:h][i[:h, 0].argmax()] - E[h:][i[h:, 0].argmin()])
    print("1. Against published theory")
    ip, sep = dEp(10.)
    check("Randles-Sevcik peak current (ratio)", ip / (.4463 * F * A * c * np.sqrt(f * .1 * D)), 1, .005)
    check("reversible peak separation, mV", sep, 57, 2)
    for psi, want in ((1, 84), (.5, 105), (.25, 141)):      # Nicholson, Anal. Chem. 1965, 37, 1351
        check(f"Nicholson peak separation at psi = {psi}, mV", dEp(psi * np.sqrt(np.pi * D * f * .1))[1], want, 3)
    print("2. Recovery of known answers (1% noise, fitted on a coarser grid)")
    rng, v = np.random.default_rng(1), [.01, .05, .1, .3, .8]
    for title, win, model, kw in (
            ("oxidation first", (-.2, .6, -.2), "uniform", {}),
            ("reduction first", (.6, -.2, .6), "uniform", {}),
            ("uneven surface", (-.2, .6, -.2), "spread", {"spread": .6}),
            ("resistance 500 ohm", (-.2, .6, -.2), "resistance", {"Ru": 500.}),
            ("uneven surface and 5 uS leak", (-.2, .6, -.2), "spread+leak", {"spread": .6, "leak": 5.})):
        kw = dict(kw); leak = kw.pop("leak", 0.0)
        E, i = simulate(v, win, .22, 2.5e-3, .45, A, D, c, 2e-6, N=1600, **kw)
        i = i + leak * 1e-6 * (E - E.mean())[:, None]
        s = [(vv, np.r_[win[0], E], np.r_[0, y + rng.normal(0, .01 * abs(y).max(), len(y))], "") for vv, y in zip(v, i.T)]
        r = fit(s, model, D, c)
        print(f"  {title}")
        check("  E0, V", r["E0"], .22, .002)
        check("  k0, cm/s", r["k0"], 2.5e-3, 1.5e-4)
        check("  alpha", r["alpha"], .45, .02)
        check("  area, cm2", r["area"], A, .002)
        if "spread" in kw: check("  spread, decades", r["spread"], .6, .06)
        if leak: check("  leak, uS", r["leak"], 5, .4)
        if "Ru" in kw: check("  resistance, ohm", r["Ru"], 500, 40)
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


# ---------------------------------------------------------------- command line
def main():
    a = argparse.ArgumentParser(description="Fit whole CVs at all scan rates together.")
    a.add_argument("folder", nargs="?")
    a.add_argument("--test", action="store_true", help="run the self-test")
    a.add_argument("--conc", type=float, help="concentration, mM")
    a.add_argument("--D", type=float, help="diffusion coefficient, cm2/s")
    a.add_argument("--T", type=float, default=25.0, help="temperature, C")
    a.add_argument("--out", default="openvoltam_results")
    o = a.parse_args()
    if o.test:
        sys.exit(0 if self_test() else 1)
    if not o.folder:
        a.error("give a folder, or --test")
    C, D = o.conc or 1.0, o.D or 6.7e-6
    scans, notes = load_folder(o.folder)
    for n in notes: print("NOTE", n)
    if len(scans) < 3:
        sys.exit(f"Need at least 3 usable scan rates, found {len(scans)}.")
    print(f"\n{len(scans)} CVs: {', '.join(f'{s[0]*1000:g}' for s in scans)} mV/s")
    print(f"Concentration {C:g} mM{'' if o.conc else ' (ASSUMED)'}, D {D:g} cm2/s{'' if o.D else ' (ASSUMED)'}, {o.T:g} C")
    os.makedirs(o.out, exist_ok=True)
    tag = re.sub(r"[^A-Za-z0-9.-]+", "_", os.path.basename(os.path.abspath(o.folder)))
    table = []
    for m in MODELS:
        r = fit(scans, m, D, C * 1e-6, o.T + 273.15)
        l = leave_one_out(scans, r)
        rng = lambda key, s=1: f"{min(x[key] for x in l)*s:.4g} to {max(x[key] for x in l)*s:.4g}"
        print(f"\n{m.upper()}   misfit {r['misfit']:.2f} % of peak height")
        h = len(scans) // 2
        if h >= 3:
            p1 = predict(fit(scans[:h], m, D, C * 1e-6, o.T + 273.15), scans[h:])
            p2 = predict(fit(scans[h:], m, D, C * 1e-6, o.T + 273.15), scans[:h])
            print(f"  prediction misfit: slow scans -> fast {p1:.2f} %, fast -> slow {p2:.2f} %")
        print(f"  E0     {r['E0']*1000:.1f} mV   (range {rng('E0', 1000)})")
        print(f"  k0     {r['k0']:.3g} cm/s   (range {rng('k0')})")
        print(f"  alpha  {r['alpha']:.3f}   (range {rng('alpha')})")
        print(f"  area   {r['area']:.4f} cm2   (range {rng('area')})" + ("" if o.conc and o.D else "   NOT RELIABLE: conc or D assumed"))
        print(f"  Cdl    {r['Cdl']*1e6:.2f} uF")
        if "spread" in m: print(f"  spread {r['spread']:.2f} decades   (range {rng('spread')})")
        if m == "resistance": print(f"  Ru     {r['Ru']:.0f} ohm   (range {rng('Ru')})")
        if "leak" in m: print(f"  leak   {r['leak']:.2f} uS   (range {rng('leak')})")
        if r["at_limit"]: print("  WARNING at a limit, do not trust:", ", ".join(r["at_limit"]))
        table.append([tag, m, r["misfit"], r["E0"], r["k0"], r["alpha"], r["area"], r["Cdl"], r["spread"], r["Ru"], r["leak"], C, D])
        with open(f"{o.out}/{tag}_{m.replace('+', '_')}_curves.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["E_V"] + [f"{k}_{x*1000:g}mVs_A" for x in r["v"] for k in ("data", "fit")])
            for n in range(len(r["E"])):
                w.writerow([f"{r['E'][n]:.5f}"] + [f"{q:.6e}" for j in range(len(r["v"])) for q in (r["data"][n, j], r["fit"][n, j])])
    with open(f"{o.out}/{tag}_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow("set model misfit_percent E0_V k0_cm_s alpha area_cm2 Cdl_F spread_decades Ru_ohm leak_uS conc_mM D_cm2_s".split())
        w.writerows(table)
    print("\n'Range' is the lowest and highest value when each scan rate is left out in turn.")
    print(f"Saved in {o.out}/. Oxidation is positive.")


if __name__ == "__main__":
    main()
