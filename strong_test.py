#!/usr/bin/env python3
   
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

                                                                           
L_UNITS = 100.0
RHO = 0.10
ETA = 0.02
GROUND_CLASS = 2
GROUND_FRAC = 0.90
N_MIN = 800
N_QUAD = 400_000
EPS = np.logspace(np.log10(2e-4), np.log10(0.2), 31)                               
C1_BAND = (0.8, 1.25)
C2_BAND = (0.67, 1.5)
C2_FRAC = 0.80
C3_FACTOR = 3.0
SEED = 2026


                                                                           
def plane_distance(a0, a1, a2, t):
                                                                                         
    cr = np.cross(a1 - a0, a2 - a0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    inbox = np.all((a0 >= RHO) & (a0 <= 1 - RHO) & (a1 >= RHO) & (a1 <= 1 - RHO)
                   & (a2 >= RHO) & (a2 <= 1 - RHO), axis=1)
    G = inbox & (area >= ETA)
    dist = np.full(a0.shape[0], np.inf)
    nrm = cr[G] / (2.0 * area[G])[:, None]
    dist[G] = np.abs(np.einsum("ij,ij->i", nrm, t[G] - a0[G]))
    return dist


def p_of_eps(dist):
    d = np.sort(dist)
    return np.searchsorted(d, EPS, side="right") / d.size


_EDGES = [((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)),
          ((0, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)),
          ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 1)),
          ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]
_E0 = np.array([e[0] for e in _EDGES], float)
_E1 = np.array([e[1] for e in _EDGES], float)


def section_area(n, b):
                                                               
    f0 = _E0 @ n - b
    f1 = _E1 @ n - b
    m = (f0 * f1 <= 0) & (f0 != f1)
    if m.sum() < 3:
        return 0.0
    tt = f0[m] / (f0[m] - f1[m])
    pts = _E0[m] + tt[:, None] * (_E1[m] - _E0[m])
    pts = np.unique(np.round(pts, 12), axis=0)
    if len(pts) < 3:
        return 0.0
    c = pts.mean(0)
    u = pts[0] - c
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    pts = pts[np.argsort(np.arctan2((pts - c) @ v, (pts - c) @ u))]
    s = np.zeros(3)
    for i in range(len(pts)):
        s += np.cross(pts[i], pts[(i + 1) % len(pts)])
    return 0.5 * abs(s @ n)


def uniform_curve(rng, n_anchor=400_000, n_mc=4_000_000):
                                                              
    a = rng.random((n_anchor, 3, 3))
    cr = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    G = np.all((a >= RHO) & (a <= 1 - RHO), axis=(1, 2)) & (area >= ETA)
    nrm = cr[G] / (2 * area[G])[:, None]
    b = np.einsum("ij,ij->i", nrm, a[G, 0])
    c_lin = 2.0 * sum(section_area(nv, bv) for nv, bv in zip(nrm, b)) / n_anchor
    q = rng.random((n_mc, 4, 3))
    p_mc = p_of_eps(plane_distance(q[:, 0], q[:, 1], q[:, 2], q[:, 3]))
    return np.where(p_mc * n_mc >= 2000, p_mc, c_lin * EPS), c_lin


                                                                             
def analyse_window(P, rng, n_quad=N_QUAD):
                                                                
    n = P.shape[0]
    perm = rng.permutation(n)
    A = P[perm[: n // 2]]
    B = P[perm[n // 2:]]

                       
    c = A.mean(0)
    w, V = np.linalg.eigh((A - c).T @ (A - c) / len(A))
    nrm, e2, e1 = V[:, 0], V[:, 1], V[:, 2]
    U1 = (A - c) @ e1
    U2 = (A - c) @ e2
    R = (A - c) @ nrm
    sigma = float(np.sqrt(np.mean(R ** 2)))

    def model_points(m, noise):
        i = rng.integers(0, len(A), m)                               
        j = rng.integers(0, len(A), m)                                
        off = R[j] if noise else 0.0
        return c + U1[i, None] * e1 + U2[i, None] * e2 + np.asarray(off)[..., None] * nrm

    p_model = p_of_eps(plane_distance(*(model_points(n_quad, True) for _ in range(4))))
    p_plane = p_of_eps(plane_distance(*(model_points(n_quad, False) for _ in range(4))))

                                                   
    m = len(B)
    idx = rng.integers(0, m, size=(int(n_quad * 1.05) + 10, 4))
    ok = ((idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 0] != idx[:, 3])
          & (idx[:, 1] != idx[:, 2]) & (idx[:, 1] != idx[:, 3]) & (idx[:, 2] != idx[:, 3]))
    idx = idx[ok][:n_quad]
    p_data = p_of_eps(plane_distance(B[idx[:, 0]], B[idx[:, 1]], B[idx[:, 2]], B[idx[:, 3]]))

    return dict(n=n, nA=len(A), nB=len(B), sigma=sigma,
                p_data=p_data, p_model=p_model, p_plane=p_plane)


                                                                           
def evaluate(results, p_unif):
    pd = np.array([r["p_data"] for r in results])
    pm = np.array([r["p_model"] for r in results])
    pp = np.array([r["p_plane"] for r in results])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pd / pm
        med = np.median(ratio, axis=0)
        c1 = bool(np.all((med >= C1_BAND[0]) & (med <= C1_BAND[1])))
        inband = np.all((ratio >= C2_BAND[0]) & (ratio <= C2_BAND[1]), axis=1)
        c2 = bool(inband.mean() >= C2_FRAC)
        miss_plane = np.max(np.abs(np.log(pd / pp)), axis=1)
        miss_unif = np.max(np.abs(np.log(pd / p_unif[None, :])), axis=1)
    c3 = bool(np.median(miss_plane) > np.log(C3_FACTOR)
              and np.median(miss_unif) > np.log(C3_FACTOR))
    return dict(ratio=ratio, med=med, inband=inband, c1=c1, c2=c2, c3=c3,
                miss_plane=miss_plane, miss_unif=miss_unif)


def report(ev, results, say, label):
    say(f"\n=== {label}: {len(results)} windows ===")
    say(f"median p_data/p_model over windows, by eps: min {ev['med'].min():.3f}, "
        f"max {ev['med'].max():.3f}   (C1 band {C1_BAND})")
    say(f"C1 (median ratio in band at every eps): {'PASS' if ev['c1'] else 'FAIL'}")
    say(f"fraction of windows with ratio in {C2_BAND} at every eps: "
        f"{ev['inband'].mean():.3f}   (needed {C2_FRAC})")
    say(f"C2: {'PASS' if ev['c2'] else 'FAIL'}")
    say(f"median worst-case miss factor: exact plane {np.exp(np.median(ev['miss_plane'])):.3g}, "
        f"uniform {np.exp(np.median(ev['miss_unif'])):.3g}   (needed > {C3_FACTOR})")
    say(f"C3: {'PASS' if ev['c3'] else 'FAIL'}")
    say(f"ALL CRITERIA: {'PASS' if (ev['c1'] and ev['c2'] and ev['c3']) else 'FAIL'}")
    sig = np.array([r["sigma"] for r in results]) * L_UNITS
    say(f"sigma_A (units): min {sig.min():.3f}, median {np.median(sig):.3f}, max {sig.max():.3f}")
    bad = ~ev["inband"]
    if bad.any():
        say(f"windows outside the C2 band: {int(bad.sum())}; their median sigma_A = "
            f"{np.median(sig[bad]):.3f} units")


def make_figure(results, ev, p_unif, path, title):
    pd = np.array([r["p_data"] for r in results])
    pm = np.array([r["p_model"] for r in results])
    pp = np.array([r["p_plane"] for r in results])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    m = (pd > 0) & (pm > 0)
    ax[0].loglog(pm[m], pd[m], ".", ms=2, alpha=0.4)
    lim = [max(1e-5, min(pm[m].min(), pd[m].min())), 1]
    ax[0].loglog(lim, lim, "k-", lw=0.8)
    ax[0].set_xlabel(r"$p_{\mathrm{model}}(\epsilon)$ (from half A)")
    ax[0].set_ylabel(r"$p_{\mathrm{data}}(\epsilon)$ (half B)")
    ax[0].set_title("(a) all windows and tolerances")
    e = EPS * L_UNITS
    q25, q50, q75 = np.nanpercentile(ev["ratio"], [25, 50, 75], axis=0)
    ax[1].fill_between(e, q25, q75, alpha=0.3, label="interquartile range")
    ax[1].semilogx(e, q50, "o-", ms=3, label="median")
    for y in C1_BAND:
        ax[1].axhline(y, color="k", ls="--", lw=0.7)
    ax[1].axhline(1, color="gray", lw=0.5)
    ax[1].set_ylim(0.5, 1.6)
    ax[1].set_xlabel(r"$\epsilon$ (units)")
    ax[1].set_ylabel(r"$p_{\mathrm{data}}/p_{\mathrm{model}}$")
    ax[1].set_title("(b) ratio across windows"); ax[1].legend(fontsize=8)
    sig = np.array([r["sigma"] for r in results])
    k = int(np.argsort(sig)[len(sig) // 2])                               
    ax[2].loglog(e, pd[k], "ko", ms=3, label="data (half B)")
    ax[2].loglog(e, pm[k], "-", label="plane + independent noise")
    ax[2].loglog(e, pp[k], "--", label="exact plane")
    ax[2].loglog(e, p_unif, ":", label="uniform in cube")
    ax[2].axvline(sig[k] * L_UNITS, color="gray", lw=0.5)
    ax[2].set_xlabel(r"$\epsilon$ (units)"); ax[2].set_ylabel(r"$p(\epsilon)$")
    ax[2].set_title(f"(c) median-noise window, $\\sigma$={sig[k]*L_UNITS:.2f}")
    ax[2].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def write_csv(results, ev, p_unif, outdir, prefix, ids):
    with open(outdir / f"{prefix}_windows.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "n_ground", "n_A", "n_B", "sigma_A_units",
                     "all_eps_in_C2_band", "worst_miss_plane", "worst_miss_uniform"])
        for wid, r, ib, mp, mu in zip(ids, results, ev["inband"], ev["miss_plane"], ev["miss_unif"]):
            wr.writerow([wid, r["n"], r["nA"], r["nB"], f"{r['sigma']*L_UNITS:.4f}",
                         int(ib), f"{np.exp(mp):.4g}", f"{np.exp(mu):.4g}"])
    with open(outdir / f"{prefix}_curves.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "eps_units", "p_data", "p_model", "p_plane", "p_unif"])
        for wid, r in zip(ids, results):
            for i, e in enumerate(EPS):
                wr.writerow([wid, f"{e*L_UNITS:.5g}", f"{r['p_data'][i]:.6g}",
                             f"{r['p_model'][i]:.6g}", f"{r['p_plane'][i]:.6g}",
                             f"{p_unif[i]:.6g}"])


                                                                            
def synthetic_window(rng, kind, n=1200, half_width=0.003, lattice=1e-4):
    xy = rng.random((n, 2))
    if kind == "iid":
        z = 0.5 + 0.05 * (xy[:, 0] - 0.5) + rng.uniform(-half_width, half_width, n)
    else:                                                                             
        z = 0.5 + 0.004 * np.sin(2 * np.pi * 3 * xy[:, 0]) * np.sin(2 * np.pi * 2 * xy[:, 1])
    P = np.column_stack([xy, z])
    return np.floor(P / lattice) * lattice                                    


def selftest(outdir, say):
    rng = np.random.default_rng(SEED)
    p_unif, c_lin = uniform_curve(rng, n_anchor=100_000, n_mc=1_000_000)
    for kind in ("iid", "wavy"):
        res = [analyse_window(synthetic_window(rng, kind), rng, n_quad=100_000)
               for _ in range(20)]
        ev = evaluate(res, p_unif)
        report(ev, res, say, f"SELF-TEST ({kind})")
        make_figure(res, ev, p_unif, outdir / f"selftest_{kind}", f"Self-test: {kind}")
    say("\nExpected: 'iid' passes C1 and C2 (the code is right).")
    say("'wavy' is a check of the power of the test; its outcome is informative either way.")


                                                                       
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?")
    ap.add_argument("--outdir", default="strong_results")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-windows", type=int, default=None,
                    help="optional cap, for a quick trial only (default: all eligible windows)")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    if args.selftest:
        selftest(out, say)
        (out / "selftest_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
        return
    if args.npz is None:
        ap.error("give the .npz file, or --selftest")

    t0 = time.time()
    d = np.load(args.npz)
    X, Y, Z, cls = d["X"], d["Y"], d["Z"], d["classification"]
    scale = float(d["scales"][0])
    assert np.allclose(d["scales"], scale), "unequal axis scales not supported"
    Lu = int(round(L_UNITS / scale))

    ix = (X - X.min()) // Lu
    iy = (Y - Y.min()) // Lu
    wid = ix * (iy.max() + 1) + iy
    order = np.argsort(wid, kind="stable")
    uw, start, cnt = np.unique(wid[order], return_index=True, return_counts=True)

    eligible = []
    for w, s, c in zip(uw, start, cnt):
        ii = order[s:s + c]
        g = cls[ii] == GROUND_CLASS
        if g.sum() >= N_MIN and g.mean() >= GROUND_FRAC:
            eligible.append((int(w), ii[g]))
    say(f"points {X.size:,}; windows {uw.size}; eligible ground windows {len(eligible)}")
    if args.max_windows is not None:
        eligible = eligible[: args.max_windows]
        say(f"TRIAL RUN: capped at {len(eligible)} windows (not the pre-registered analysis)")

    rng = np.random.default_rng(SEED)
    p_unif, c_lin = uniform_curve(rng)
    say(f"uniform baseline slope c = {c_lin:.4f}")

    results, ids = [], []
    for k, (w, ii) in enumerate(eligible):
        x0 = X.min() + ((X[ii[0]] - X.min()) // Lu) * Lu
        y0 = Y.min() + ((Y[ii[0]] - Y.min()) // Lu) * Lu
        zc = np.median(Z[ii])
        P = np.column_stack([(X[ii] - x0) / Lu, (Y[ii] - y0) / Lu,
                             (Z[ii] - zc) / Lu + 0.5]).astype(float)
        P = P[np.all((P >= 0) & (P <= 1), axis=1)]
        if len(P) < N_MIN:
            continue
        results.append(analyse_window(P, np.random.default_rng([SEED, w])))
        ids.append(w)
        if (k + 1) % 20 == 0:
            print(f"  {k+1}/{len(eligible)} windows, {time.time()-t0:.0f} s", flush=True)

    ev = evaluate(results, p_unif)
    report(ev, results, say, "REAL DATA (Autzen)")
    write_csv(results, ev, p_unif, out, "strong", ids)
    make_figure(results, ev, p_unif, out / "strong_test",
                "Autzen ground windows: data (half B) vs model fitted on half A")
    say(f"\nrun time {time.time()-t0:.0f} s; results in {out}/")
    (out / "strong_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
