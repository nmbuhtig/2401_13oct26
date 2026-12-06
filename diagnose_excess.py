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
SEED = 2026
DIST_BINS_UNITS = [0, 2, 5, 10, 25, 50]                                           


                                                           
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


def p_quadruples(Pts, rng, n_quad=N_QUAD):
                                                                                     
    m = len(Pts)
    idx = rng.integers(0, m, size=(int(n_quad * 1.05) + 10, 4))
    ok = ((idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 0] != idx[:, 3])
          & (idx[:, 1] != idx[:, 2]) & (idx[:, 1] != idx[:, 3]) & (idx[:, 2] != idx[:, 3]))
    idx = idx[ok][:n_quad]
    return p_of_eps(plane_distance(Pts[idx[:, 0]], Pts[idx[:, 1]], Pts[idx[:, 2]], Pts[idx[:, 3]]))


def quad_design(u, v):
    return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])


                                                             
def analyse_window(P, rng, extra, n_quad=N_QUAD):
    n = P.shape[0]
    perm = rng.permutation(n)                                                    
    A = P[perm[: n // 2]]
    B = P[perm[n // 2:]]

    c = A.mean(0)
    w, V = np.linalg.eigh((A - c).T @ (A - c) / len(A))
    nrm, e2, e1 = V[:, 0], V[:, 1], V[:, 2]
    uA, vA, rA = (A - c) @ e1, (A - c) @ e2, (A - c) @ nrm
    uB, vB, rB = (B - c) @ e1, (B - c) @ e2, (B - c) @ nrm
    sigma = float(np.sqrt(np.mean(rA ** 2)))

    def build(u, v, r):
        return c + u[:, None] * e1 + v[:, None] * e2 + r[:, None] * nrm

                                                              
    i = [rng.integers(0, len(A), n_quad) for _ in range(4)]
    j = [rng.integers(0, len(A), n_quad) for _ in range(4)]
    pts = [build(uA[a], vA[a], rA[b]) for a, b in zip(i, j)]
    p_model = p_of_eps(plane_distance(*pts))

    p_data = p_quadruples(B, rng, n_quad)
    S1 = build(uB, vB, rng.permutation(rB))
    p_s1 = p_quadruples(S1, rng, n_quad)
    coef, *_ = np.linalg.lstsq(quad_design(uA, vA), rA, rcond=None)
    qB = quad_design(uB, vB) @ coef
    S2 = build(uB, vB, qB + rng.permutation(rB - qB))
    p_s2 = p_quadruples(S2, rng, n_quad)

                                                                
    u = (P - c) @ e1; v = (P - c) @ e2; r = (P - c) @ nrm
    qA = quad_design(uA, vA) @ coef
    quad_R2 = float(1 - np.var(rA - qA) / np.var(rA))
    iu = np.triu_indices(len(r), 1)                                             
    du = u[iu[0]] - u[iu[1]]
    dv = v[iu[0]] - v[iu[1]]
    dist_p = np.sqrt(du ** 2 + dv ** 2) * L_UNITS
    rr_p = r[iu[0]] * r[iu[1]]
    var = np.mean(r ** 2)
    prof = []
    for lo, hi in zip(DIST_BINS_UNITS[:-1], DIST_BINS_UNITS[1:]):
        m = (dist_p >= lo) & (dist_p < hi)
        prof.append(float(rr_p[m].mean() / var) if m.sum() >= 30 else np.nan)
    ang = np.mod(np.arctan2(dv, du), np.pi)
    near = dist_p < 5
    sect = []
    for k in range(4):
        m = near & (ang >= k * np.pi / 4) & (ang < (k + 1) * np.pi / 4)
        sect.append(float(rr_p[m].mean() / var) if m.sum() >= 30 else np.nan)
    aniso = float(np.nanmax(sect) - np.nanmin(sect)) if np.sum(~np.isnan(sect)) >= 2 else np.nan
    z = (r - r.mean()) / r.std()
    kurt = float(np.mean(z ** 4) - 3)

    sel = EPS <= sigma
    if sel.sum() == 0:
        sel = np.zeros_like(EPS, bool); sel[0] = True

    def excess(p):
        with np.errstate(divide="ignore"):
            return float(np.mean(np.log(p[sel] / p_model[sel])))

    return dict(n=n, sigma=sigma, n_eps=int(sel.sum()),
                p_model=p_model, p_data=p_data, p_s1=p_s1, p_s2=p_s2,
                E_data=excess(p_data), E_s1=excess(p_s1), E_s2=excess(p_s2),
                rho_near=prof[0], rho_profile=prof, quad_R2=quad_R2, aniso=aniso,
                multi_return=extra.get("multi_return", np.nan), kurtosis=kurt)


                                                             
def ranks(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(len(x))
    return r


def spearman(x, y, control=None):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y))
    if control is not None:
        control = np.asarray(control, float); m &= ~np.isnan(control)
    rx, ry = ranks(x[m]), ranks(y[m])
    if control is not None:
        rc = ranks(control[m])
        D = np.column_stack([np.ones_like(rc), rc])
        rx = rx - D @ np.linalg.lstsq(D, rx, rcond=None)[0]
        ry = ry - D @ np.linalg.lstsq(D, ry, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1]), int(m.sum())


def summarise(res, say, label):
    say(f"\n=== {label}: {len(res)} windows ===")
    Ed = np.array([r["E_data"] for r in res])
    E1 = np.array([r["E_s1"] for r in res])
    E2 = np.array([r["E_s2"] for r in res])
    sig = np.array([r["sigma"] for r in res])
    say("Excess E = mean over eps <= sigma of log(p / p_model); exp(E) is the ratio.")
    say(f"median E_DATA = {np.median(Ed):+.3f}  (ratio {np.exp(np.median(Ed)):.3f})")
    say(f"median E_S1   = {np.median(E1):+.3f}  (ratio {np.exp(np.median(E1)):.3f})   shuffled offsets")
    say(f"median E_S2   = {np.median(E2):+.3f}  (ratio {np.exp(np.median(E2)):.3f})   quadratic + shuffled")
    h1 = abs(np.median(E1)) < 0.05
    say(f"H1 (S1 removes the excess, |median E_S1| < 0.05): {'YES' if h1 else 'NO'}")
    big = Ed > 0.05
    share = np.median(E2[big] / Ed[big]) if big.any() else np.nan
    say(f"H2 share: median of E_S2/E_DATA over the {int(big.sum())} windows with E_DATA > 0.05 "
        f"= {share:.3f}  (> 0.5 means curvature is the main cause)")
    o = np.argsort(sig)
    say("By sigma tertile (median E_DATA / E_S1 / E_S2):")
    for name, part in zip(["low", "mid", "high"], np.array_split(o, 3)):
        say(f"  {name:4s} sigma {sig[part].min()*L_UNITS:.3f}-{sig[part].max()*L_UNITS:.3f} units: "
            f"{np.median(Ed[part]):+.3f} / {np.median(E1[part]):+.3f} / {np.median(E2[part]):+.3f}")
    say("Rank correlation with E_DATA (raw | controlling for sigma), n:")
    for key in ["sigma", "rho_near", "quad_R2", "aniso", "multi_return", "kurtosis"]:
        x = sig if key == "sigma" else np.array([r[key] for r in res])
        rs, n = spearman(x, Ed)
        rp, _ = spearman(x, Ed, control=None if key == "sigma" else sig)
        say(f"  {key:13s} {rs:+.3f} | {rp:+.3f}   n={n}")
    prof = np.array([r["rho_profile"] for r in res])
    say("Median offset correlation by in-plane distance (units): " + ", ".join(
        f"[{a},{b}): {np.nanmedian(prof[:, k]):.3f}"
        for k, (a, b) in enumerate(zip(DIST_BINS_UNITS[:-1], DIST_BINS_UNITS[1:]))))


def figure(res, path, title):
    e = EPS * L_UNITS
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for key, lab in [("p_data", "data (half B)"), ("p_s1", "S1: shuffled offsets"),
                     ("p_s2", "S2: quadratic + shuffled")]:
        R = np.array([r[key] / r["p_model"] for r in res])
        ax[0].semilogx(e, np.median(R, 0), "o-", ms=3, label=lab)
    ax[0].axhline(1, color="gray", lw=0.6)
    ax[0].set_xlabel(r"$\epsilon$ (units)"); ax[0].set_ylabel(r"median $p/p_{\mathrm{model}}$")
    ax[0].set_title("(a) data and surrogates"); ax[0].legend(fontsize=8)
    Ed = np.array([r["E_data"] for r in res]); E2 = np.array([r["E_s2"] for r in res])
    E1 = np.array([r["E_s1"] for r in res])
    ax[1].plot(Ed, E2, ".", ms=4, alpha=0.6, label="S2")
    ax[1].plot(Ed, E1, ".", ms=4, alpha=0.6, label="S1")
    lim = [min(Ed.min(), E1.min(), E2.min()), max(Ed.max(), E2.max())]
    ax[1].plot(lim, lim, "k-", lw=0.7); ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_xlabel(r"$E_{\mathrm{data}}$"); ax[1].set_ylabel("surrogate excess")
    ax[1].set_title("(b) excess per window"); ax[1].legend(fontsize=8)
    rn = np.array([r["rho_near"] for r in res])
    ax[2].plot(rn, Ed, ".", ms=4, alpha=0.6)
    ax[2].set_xlabel("offset correlation, pairs < 2 units")
    ax[2].set_ylabel(r"$E_{\mathrm{data}}$"); ax[2].set_title("(c) excess vs short-range correlation")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150); fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def write_csv(res, ids, path):
    keys = ["n", "sigma", "n_eps", "E_data", "E_s1", "E_s2", "rho_near", "quad_R2",
            "aniso", "multi_return", "kurtosis"]
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window"] + keys)
        for wid, r in zip(ids, res):
            row = [r[k] * L_UNITS if k == "sigma" else r[k] for k in keys]
            wr.writerow([wid] + [f"{x:.5g}" if isinstance(x, float) else x for x in row])


                                                            
def synthetic_window(rng, kind, n=1200, half_width=0.003, lattice=1e-4):
    xy = rng.random((n, 2))
    if kind == "iid":
        z = 0.5 + 0.05 * (xy[:, 0] - 0.5) + rng.uniform(-half_width, half_width, n)
    else:                                                                        
        z = (0.5 + 0.02 * ((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)
             + rng.uniform(-half_width / 3, half_width / 3, n))
    return np.floor(np.column_stack([xy, z]) / lattice) * lattice


def selftest(outdir, say):
    rng = np.random.default_rng(SEED)
    for kind in ("iid", "bowl"):
        res = [analyse_window(synthetic_window(rng, kind), rng, {}, n_quad=100_000)
               for _ in range(20)]
        summarise(res, say, f"SELF-TEST ({kind})")
        figure(res, outdir / f"diag_selftest_{kind}", f"Self-test: {kind}")
    say("\nExpected: 'iid' gives E_DATA, E_S1, E_S2 all near 0.")
    say("'bowl' gives E_DATA > 0, E_S1 near 0, and E_S2 close to E_DATA.")


                                                       
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?")
    ap.add_argument("--outdir", default="diag_results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(msg):
        print(msg, flush=True); log.append(msg)

    if args.selftest:
        selftest(out, say)
        (out / "diag_selftest_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
        return
    if args.npz is None:
        ap.error("give the .npz file, or --selftest")

    t0 = time.time()
    d = np.load(args.npz)
    X, Y, Z, cls = d["X"], d["Y"], d["Z"], d["classification"]
    nret = d["number_of_returns"]
    scale = float(d["scales"][0])
    Lu = int(round(L_UNITS / scale))
    ix = (X - X.min()) // Lu
    iy = (Y - Y.min()) // Lu
    wid = ix * (iy.max() + 1) + iy
    order = np.argsort(wid, kind="stable")
    uw, start, cnt = np.unique(wid[order], return_index=True, return_counts=True)

    res, ids = [], []
    eligible = 0
    for w, s, c in zip(uw, start, cnt):
        ii = order[s:s + c]
        g = cls[ii] == GROUND_CLASS
        if not (g.sum() >= N_MIN and g.mean() >= GROUND_FRAC):
            continue
        eligible += 1
        ii = ii[g]
        x0 = X.min() + ((X[ii[0]] - X.min()) // Lu) * Lu
        y0 = Y.min() + ((Y[ii[0]] - Y.min()) // Lu) * Lu
        zc = np.median(Z[ii])
        P = np.column_stack([(X[ii] - x0) / Lu, (Y[ii] - y0) / Lu,
                             (Z[ii] - zc) / Lu + 0.5]).astype(float)
        keep = np.all((P >= 0) & (P <= 1), axis=1)
        P = P[keep]
        if len(P) < N_MIN:
            continue
        extra = {"multi_return": float(np.mean(nret[ii][keep] > 1))}
        res.append(analyse_window(P, np.random.default_rng([SEED, int(w)]), extra))
        ids.append(int(w))
        if len(res) % 20 == 0:
            print(f"  {len(res)} windows, {time.time()-t0:.0f} s", flush=True)

    say(f"eligible ground windows: {eligible}; analysed: {len(res)}")
    summarise(res, say, "REAL DATA (Autzen) -- exploratory")
    write_csv(res, ids, out / "diag_windows.csv")
    figure(res, out / "diag_excess", "Autzen: where does the excess come from?")
    say(f"\nrun time {time.time()-t0:.0f} s; results in {out}/")
    (out / "diag_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
