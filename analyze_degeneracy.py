#!/usr/bin/env python3
   
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

                                                                              
                                                     
                                                                              
L_UNITS = 100.0                                     
RHO = 0.10                                                                    
ETA = 0.02                                                        
K_COARSE = [1, 2, 5, 10, 20, 50, 100]
N_WIN_T1 = 150                                   
N_MIN_T1 = 300
N_QUAD = 400_000                                                   
GROUND_FRAC = 0.90
N_MIN_T2 = 800
N_WIN_T2 = 60
EPS = np.logspace(np.log10(2e-4), np.log10(0.2), 31)                          


                                                                              
                                                                
                                                                              
def count_exact_collinear(P):
                                                                                         
    n = P.shape[0]
    if n < 3:
        return 0
    span = int(np.abs(P - P.min(0)).max())
    if span >= 2 ** 20:
        raise ValueError("window too large for 21-bit direction packing")
    off = np.int64(2 ** 20)
    total = 0
    for i in range(n - 1):
        D = P[i + 1:] - P[i]                                   
        g = np.gcd.reduce(np.abs(D), axis=1)
        D = D // g[:, None]
                                                          
        s = np.where(D[:, 0] != 0, np.sign(D[:, 0]),
                     np.where(D[:, 1] != 0, np.sign(D[:, 1]), np.sign(D[:, 2])))
        D = D * s[:, None]
        key = ((D[:, 0] + off) << 42) | ((D[:, 1] + off) << 21) | (D[:, 2] + off)
        _, c = np.unique(key, return_counts=True)
        total += int((c * (c - 1) // 2).sum())
                                                                          
                                                                      
    return total


def phi_sieve(n):
    phi = np.arange(n + 1, dtype=np.int64)
    for p in range(2, n + 1):
        if phi[p] == p:
            phi[p::p] -= phi[p::p] // p
    return phi


def S_d(M, d):
                                                                   
    J = (M - 1) // d
    return M + 2 * (J * M - d * J * (J + 1) // 2)


def uniform_box_expectation(n, dims, phi):
                                                                                   
    Mx, My, Mz = (int(m) for m in dims)
    V = Mx * My * Mz
    Mmax = max(Mx, My, Mz)
    if Mmax < 3 or n < 3:
        return 0.0
    d = np.arange(2, Mmax, dtype=np.int64)
    prod = (S_d(Mx, d).astype(float) * S_d(My, d).astype(float)
            * S_d(Mz, d).astype(float))
    T = 3.0 * float(np.sum(phi[2:Mmax].astype(float) * (prod - V)))
    return math.comb(n, 3) * T / float(V) ** 3


                                                                              
                   
                                                                              
def anchored_distances(P, n_samples, rng):
                                                                 
    n = P.shape[0]
    idx = rng.integers(0, n, size=(int(n_samples * 1.1), 4))
    ok = ((idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 0] != idx[:, 3])
          & (idx[:, 1] != idx[:, 2]) & (idx[:, 1] != idx[:, 3]) & (idx[:, 2] != idx[:, 3]))
    idx = idx[ok][:n_samples]
    a0, a1, a2, t = (P[idx[:, j]] for j in range(4))
    return _plane_distance(a0, a1, a2, t)


def _plane_distance(a0, a1, a2, t):
    cr = np.cross(a1 - a0, a2 - a0)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    inbox = np.all((a0 >= RHO) & (a0 <= 1 - RHO) & (a1 >= RHO) & (a1 <= 1 - RHO)
                   & (a2 >= RHO) & (a2 <= 1 - RHO), axis=1)
    G = inbox & (area >= ETA)
    dist = np.full(a0.shape[0], np.inf)
    nrm = cr[G] / (2 * area[G])[:, None]
    dist[G] = np.abs(np.einsum("ij,ij->i", nrm, t[G] - a0[G]))
    return dist


def p_of_eps(dist):
    d = np.sort(dist)
    return np.searchsorted(d, EPS, side="right") / d.size


def uniform_baseline(rng, n_anchor=400_000, n_mc=4_000_000):
                                                                               
    a = rng.random((n_anchor, 3, 3))
    cr = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    inbox = np.all((a >= RHO) & (a <= 1 - RHO), axis=(1, 2))
    G = inbox & (area >= ETA)
    nrm = cr[G] / (2 * area[G])[:, None]
    b = np.einsum("ij,ij->i", nrm, a[G, 0])
    sec = np.array([_section_area(nv, bv) for nv, bv in zip(nrm, b)])
    c_lin = 2.0 * sec.sum() / n_anchor                             
                                     
    q = rng.random((n_mc, 4, 3))
    dist = _plane_distance(q[:, 0], q[:, 1], q[:, 2], q[:, 3])
    p_mc = p_of_eps(dist)
    p = np.where(p_mc * n_mc >= 2000, p_mc, c_lin * EPS)
    return p, c_lin, p_mc


_CUBE_EDGES = [((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)),
               ((0, 1, 1), (1, 1, 1)), ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)),
               ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)), ((0, 0, 0), (0, 0, 1)),
               ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]
_E0 = np.array([e[0] for e in _CUBE_EDGES], float)
_E1 = np.array([e[1] for e in _CUBE_EDGES], float)


def _section_area(n, b):
                                                    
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
    ang = np.arctan2((pts - c) @ v, (pts - c) @ u)
    pts = pts[np.argsort(ang)]
    s = np.zeros(3)
    for i in range(len(pts)):
        s += np.cross(pts[i], pts[(i + 1) % len(pts)])
    return 0.5 * abs(s @ n)


                                                                              
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--quick", action="store_true", help="fewer windows, for testing")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    d = np.load(args.npz)
    X, Y, Z = d["X"], d["Y"], d["Z"]
    scale = float(d["scales"][0])
    cls = d["classification"]
    assert np.allclose(d["scales"], scale), "unequal axis scales not supported"
    Lu = int(round(L_UNITS / scale))                                                    

    n_win1 = 20 if args.quick else N_WIN_T1
    n_win2 = 8 if args.quick else N_WIN_T2
    n_quad = 100_000 if args.quick else N_QUAD

                 
    ix = (X - X.min()) // Lu
    iy = (Y - Y.min()) // Lu
    wid = ix * (iy.max() + 1) + iy
    order = np.argsort(wid, kind="stable")
    wsorted = wid[order]
    uw, start, cnt = np.unique(wsorted, return_index=True, return_counts=True)
    windows = {int(w): order[s:s + c] for w, s, c in zip(uw, start, cnt)}
    log = []

    def say(msg):
        print(msg, flush=True)
        log.append(msg)

    say(f"points: {X.size:,}; lattice step {scale}; window side {L_UNITS} units "
        f"({Lu} lattice units); windows: {len(windows)}")

                                                                               
    t0 = time.time()
    phi = phi_sieve(2 ** 20)
    cand = [w for w, ii in windows.items() if N_MIN_T1 <= ii.size <= 4000]
    sel1 = rng.choice(cand, size=min(n_win1, len(cand)), replace=False)
    rows1 = []
    for w in sel1:
        ii = windows[int(w)]
        P0 = np.stack([X[ii], Y[ii], Z[ii]], 1)
        P0 = P0 - P0.min(0)
        for k in K_COARSE:
            P = np.unique(P0 // k, axis=0)
            n = P.shape[0]
            dims = P.max(0) + 1
            obs = count_exact_collinear(P)
            exp_u = uniform_box_expectation(n, dims, phi)
            rows1.append(dict(window=int(w), k=k, delta=k * scale, n_points=ii.size,
                              n_distinct=n, Mx=int(dims[0]), My=int(dims[1]), Mz=int(dims[2]),
                              observed=obs, uniform_expected=exp_u))
    with open(out / "test1_exact_collinear.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows1[0].keys()))
        wr.writeheader()
        wr.writerows(rows1)
    say(f"\nTest 1 ({len(sel1)} windows, {time.time()-t0:.0f} s)")
    say(f"{'Delta':>7} {'observed':>12} {'uniform exp.':>14} {'ratio':>10} {'windows>0':>10}")
    agg1 = []
    for k in K_COARSE:
        r = [x for x in rows1 if x["k"] == k]
        o = sum(x["observed"] for x in r)
        e = sum(x["uniform_expected"] for x in r)
        pos = sum(x["observed"] > 0 for x in r)
        agg1.append((k * scale, o, e))
        say(f"{k*scale:7.2f} {o:12,d} {e:14.4g} {o/e if e>0 else float('nan'):10.3g} "
            f"{pos:6d}/{len(r)}")

                                                                                
    t0 = time.time()
    p_u, c_lin, p_mc = uniform_baseline(rng)
    say(f"\nUniform baseline: p_unif(eps) ~ {c_lin:.4f} * eps for small eps")
    chk = [(e, pm / (c_lin * e)) for e, pm in zip(EPS, p_mc) if 0.005 <= e <= 0.02]
    say("  check MC / linear at eps in [0.005,0.02]: "
        + ", ".join(f"{r:.3f}" for _, r in chk))

    cand2 = []
    for w, ii in windows.items():
        g = cls[ii] == 2
        if g.sum() >= N_MIN_T2 and g.mean() >= GROUND_FRAC:
            cand2.append(w)
    sel2 = rng.choice(cand2, size=min(n_win2, len(cand2)), replace=False)
    rows2 = []
    curves = []
    for w in sel2:
        ii = windows[int(w)]
        ii = ii[cls[ii] == 2]
        x0 = (X[ii].min() // Lu) * Lu                              
        x0 = X.min() + ((X[ii].min() - X.min()) // Lu) * Lu
        y0 = Y.min() + ((Y[ii].min() - Y.min()) // Lu) * Lu
        zc = np.median(Z[ii])
        P = np.stack([(X[ii] - x0) / Lu, (Y[ii] - y0) / Lu,
                      (Z[ii] - zc) / Lu + 0.5], 1).astype(float)
        P = P[np.all((P >= 0) & (P <= 1), axis=1)]
        Q = P - P.mean(0)
        sig = float(np.sqrt(np.linalg.eigvalsh(Q.T @ Q / len(Q))[0]))
        dist = anchored_distances(P, n_quad, rng)
        p = p_of_eps(dist)
        R = p / p_u
        curves.append((sig, R, p))
        for e, pp, rr in zip(EPS, p, R):
            rows2.append(dict(window=int(w), n=len(P), sigma_norm=sig, sigma_units=sig * L_UNITS,
                              eps_norm=e, eps_units=e * L_UNITS, p_data=pp,
                              p_unif=float(p_u[list(EPS).index(e)]), R=rr))
    with open(out / "test23_coplanar_ratio.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows2[0].keys()))
        wr.writeheader()
        wr.writerows(rows2)
    say(f"\nTests 2-3 ({len(sel2)} ground windows, {time.time()-t0:.0f} s)")

    sig = np.array([c[0] for c in curves])
    Rm = np.array([c[1] for c in curves])
    say(f"sigma_w (units): min {sig.min()*L_UNITS:.3f}, median {np.median(sig)*L_UNITS:.3f}, "
        f"max {sig.max()*L_UNITS:.3f}; max/min = {sig.max()/sig.min():.2f}")
    say(f"P2: min over windows and eps of R = {Rm.min():.3g}; "
        f"median R at smallest eps = {np.median(Rm[:,0]):.3g}")
                                                 
    lo, hi = [], []
    for s, R, p in curves:
        m_lo = EPS <= s / 8
        m_hi = (EPS >= 4 * s) & (EPS <= 0.2)
        if m_lo.sum() >= 3 and np.all(R[m_lo] > 0):
            lo.append(np.polyfit(np.log(EPS[m_lo]), np.log(R[m_lo]), 1)[0])
        if m_hi.sum() >= 3 and np.all(R[m_hi] > 0):
            hi.append(np.polyfit(np.log(EPS[m_hi]), np.log(R[m_hi]), 1)[0])
    if lo:
        say(f"P3a: slope of log R for eps <= sigma/8: median {np.median(lo):.3f} "
            f"(IQR {np.percentile(lo,25):.3f} .. {np.percentile(lo,75):.3f}; {len(lo)} windows)")
    else:
        say("P3a: no window has >= 3 eps values below sigma/8")
    if hi:
        say(f"P3a: slope of log R for eps >= 4 sigma: median {np.median(hi):.3f} "
            f"(IQR {np.percentile(hi,25):.3f} .. {np.percentile(hi,75):.3f}; {len(hi)} windows)")
    prod = Rm[:, 0] * sig
    say(f"P3b: max/min of R(eps_min)*sigma = {prod.max()/prod.min():.2f}  vs  "
        f"max/min of sigma = {sig.max()/sig.min():.2f}")

                                                                           
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    dl = np.array([a[0] for a in agg1]); ob = np.array([a[1] for a in agg1])
    ex = np.array([a[2] for a in agg1])
    ax[0].loglog(dl, np.maximum(ob, 0.5), "o-", label="observed (exact integers)")
    ax[0].loglog(dl, ex, "s--", label="i.i.d. uniform, same boxes")
    ax[0].set_xlabel(r"lattice step $\Delta'$ (units)")
    ax[0].set_ylabel("exactly collinear triples (sum over windows)")
    ax[0].set_title("(a) Test 1"); ax[0].legend(fontsize=8)
    for s, R, p in curves:
        ax[1].loglog(EPS * L_UNITS, R, lw=0.7, alpha=0.6)
    ax[1].set_xlabel(r"$\epsilon$ (units)"); ax[1].set_ylabel(r"$R(\epsilon)$")
    ax[1].set_title("(b) Test 2: ground windows")
    for s, R, p in curves:
        ax[2].loglog(EPS / s, R * s, lw=0.7, alpha=0.6)
    xx = np.logspace(0.5, 2.5, 10)
    ax[2].loglog(xx, np.median(Rm[:, 0] * sig) * 3 / xx, "k:", label=r"slope $-1$")
    ax[2].axvline(1, color="gray", lw=0.5)
    ax[2].set_xlabel(r"$\epsilon/\sigma_w$"); ax[2].set_ylabel(r"$R(\epsilon)\,\sigma_w$")
    ax[2].set_title("(c) Test 3: rescaled"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "autzen_tests.png", dpi=150)
    fig.savefig(out / "autzen_tests.pdf")
    (out / "summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"\nWrote results to {out}/")


if __name__ == "__main__":
    main()
