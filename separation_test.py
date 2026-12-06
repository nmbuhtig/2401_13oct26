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
EPS = np.logspace(np.log10(2e-4), np.log10(0.2), 31)
SEED = 2026
D_UNITS = [0.0, 5.0, 10.0, 25.0]
N_ACCEPT = 200_000                                                             
MAX_ROUNDS = 12
N_BOOT = 2000
C1_BAND = (0.8, 1.25)
TOL = 0.01
MIN_E0 = 0.05                                                                    
SELFTEST_VERSION = 2                                               


                                                           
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


def separated(UV, D):
                                                    
    if D <= 0:
        return np.ones(UV.shape[0], bool)
    ok = np.ones(UV.shape[0], bool)
    D2 = D * D
    for a in range(4):
        for b in range(a + 1, 4):
            d = UV[:, a] - UV[:, b]
            ok &= (d[:, 0] ** 2 + d[:, 1] ** 2) >= D2
    return ok


def sample_accepted(draw, D, n_accept, rng):
                                                                                         
    dists, got, tried, m = [], 0, 0, n_accept
    for _ in range(MAX_ROUNDS):
        P, UV = draw(m)
        ok = separated(UV, D)
        tried += m
        if ok.any():
            Q = P[ok]
            dists.append(plane_distance(Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]))
            got += int(ok.sum())
        if got >= n_accept:
            break
        rate = max(got / tried, 0.02)
        m = int(min(4 * n_accept, (n_accept - got) / rate * 1.2) + 1000)
    d = np.concatenate(dists)[:n_accept] if dists else np.array([np.inf])
    return d, got / max(tried, 1)


                                                             
def analyse_window(P, rng, n_accept=N_ACCEPT):
    n = P.shape[0]
    perm = rng.permutation(n)                                                     
    A = P[perm[: n // 2]]
    B = P[perm[n // 2:]]
    c = A.mean(0)
    w, V = np.linalg.eigh((A - c).T @ (A - c) / len(A))
    nrm, e2, e1 = V[:, 0], V[:, 1], V[:, 2]
    uA, vA, rA = (A - c) @ e1, (A - c) @ e2, (A - c) @ nrm
    uB, vB = (B - c) @ e1, (B - c) @ e2
    sigma = float(np.sqrt(np.mean(rA ** 2)))

    def draw_model(m):
        i = rng.integers(0, len(A), (m, 4))
        j = rng.integers(0, len(A), (m, 4))
        Pm = (c + uA[i][..., None] * e1 + vA[i][..., None] * e2 + rA[j][..., None] * nrm)
        return Pm, np.stack([uA[i], vA[i]], -1)

    def draw_data(m):
        idx = rng.integers(0, len(B), (m, 4))
        ok = ((idx[:, 0] != idx[:, 1]) & (idx[:, 0] != idx[:, 2]) & (idx[:, 0] != idx[:, 3])
              & (idx[:, 1] != idx[:, 2]) & (idx[:, 1] != idx[:, 3]) & (idx[:, 2] != idx[:, 3]))
        idx = idx[ok]
        return B[idx], np.stack([uB[idx], vB[idx]], -1)

    sel = EPS <= sigma
    if not sel.any():
        sel = np.zeros_like(EPS, bool); sel[0] = True
    out = dict(n=n, sigma=sigma, n_eps=int(sel.sum()), curves={}, E={}, acc={})
    for D in D_UNITS:
        Dn = D / L_UNITS
        dd, acc_d = sample_accepted(draw_data, Dn, n_accept, rng)
        dm, acc_m = sample_accepted(draw_model, Dn, n_accept, rng)
        pd, pm = p_of_eps(dd), p_of_eps(dm)
        with np.errstate(divide="ignore", invalid="ignore"):
            E = float(np.mean(np.log(pd[sel] / pm[sel])))
        out["curves"][D] = (pd, pm)
        out["E"][D] = E
        out["acc"][D] = (acc_d, acc_m, len(dd))
    return out


                                                             
def boot_median_ci(x, rng, n_boot=N_BOOT):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    b = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def evaluate(res, say, label, rng):
    say(f"\n=== {label}: {len(res)} windows ===")
    say("E_D = mean over eps <= sigma of log(p_data/p_model); exp(E) is the ratio.")
    meds = []
    for D in D_UNITS:
        E = [r["E"][D] for r in res]
        m, lo, hi = boot_median_ci(E, rng)
        meds.append(m)
        acc = np.median([r["acc"][D][0] for r in res])
        nacc = np.min([r["acc"][D][2] for r in res])
        say(f"D = {D:4.0f} units: median E = {m:+.3f}  [95% CI {lo:+.3f}, {hi:+.3f}]  "
            f"ratio {np.exp(m):.3f}   data acceptance {acc:.3f}, min accepted {nacc:,}")
    mono = all(meds[k + 1] <= meds[k] + TOL for k in range(len(meds) - 1))
    diff = [r["E"][D_UNITS[0]] - r["E"][D_UNITS[-1]] for r in res]
    dm, dlo, dhi = boot_median_ci(diff, rng)
    say(f"paired E_0 - E_{D_UNITS[-1]:.0f}: median {dm:+.3f}  [95% CI {dlo:+.3f}, {dhi:+.3f}]")
    E0 = np.array([r["E"][D_UNITS[0]] for r in res])
    El = np.array([r["E"][D_UNITS[-1]] for r in res])
    if np.median(E0) > MIN_E0:
        say(f"fraction of the median D=0 excess removed at D={D_UNITS[-1]:.0f}: "
            f"{1 - np.median(El) / np.median(E0):.3f}")
    support = mono and dlo > 0
    say(f"monotone decline of median E_D (tolerance {TOL}): {'YES' if mono else 'NO'}")
    say(f"SUPPORT: {'YES' if support else 'NO'}")
    R = np.array([r["curves"][D_UNITS[-1]][0] / r["curves"][D_UNITS[-1]][1] for r in res])
    with np.errstate(invalid="ignore"):
        medR = np.nanmedian(R, axis=0)
    c1 = bool(np.all((medR >= C1_BAND[0]) & (medR <= C1_BAND[1])))
    say(f"at D = {D_UNITS[-1]:.0f}: median p_data/p_model over eps from {np.nanmin(medR):.3f} "
        f"to {np.nanmax(medR):.3f}; C1 band {C1_BAND}: {'PASS' if c1 else 'FAIL'}")
    say(f"STRONG SUPPORT: {'YES' if (support and c1) else 'NO'}")
    fail = (dlo <= 0) or (meds[-1] > meds[0] + TOL)
    say(f"FAIL (criteria file): {'YES' if fail else 'NO'}")
    o = np.argsort([r["sigma"] for r in res])
    say("By sigma tertile, median E_D for D = " + ", ".join(f"{D:.0f}" for D in D_UNITS) + ":")
    for name, part in zip(["low", "mid", "high"], np.array_split(o, 3)):
        sg = np.array([res[k]["sigma"] for k in part]) * L_UNITS
        vals = ", ".join(f"{np.median([res[k]['E'][D] for k in part]):+.3f}" for D in D_UNITS)
        say(f"  {name:4s} sigma {sg.min():.3f}-{sg.max():.3f}: {vals}")
    return dict(meds=meds, support=support, strong=support and c1,
                removed=(1 - np.median(El) / np.median(E0)) if np.median(E0) > MIN_E0 else np.nan,
                E0=float(np.median(E0)), dlo=dlo)


def figure(res, path, title, rng):
    e = EPS * L_UNITS
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for D in D_UNITS:
        R = np.array([r["curves"][D][0] / r["curves"][D][1] for r in res])
        ax[0].semilogx(e, np.nanmedian(R, 0), "o-", ms=3, label=f"D = {D:.0f}")
    for y in C1_BAND:
        ax[0].axhline(y, color="k", ls="--", lw=0.6)
    ax[0].axhline(1, color="gray", lw=0.5)
    ax[0].set_xlabel(r"$\epsilon$ (units)"); ax[0].set_ylabel(r"median $p_{\mathrm{data}}/p_{\mathrm{model}}$")
    ax[0].set_title("(a) ratio by separation D"); ax[0].legend(fontsize=8)
    m, lo, hi = zip(*[boot_median_ci([r["E"][D] for r in res], rng) for D in D_UNITS])
    ax[1].errorbar(D_UNITS, m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt="o-", capsize=3)
    ax[1].axhline(0, color="gray", lw=0.5)
    ax[1].set_xlabel("minimum pairwise separation D (units)")
    ax[1].set_ylabel(r"median excess $E_D$ (95% CI)"); ax[1].set_title("(b) excess vs separation")
    E0 = np.array([r["E"][D_UNITS[0]] for r in res]); El = np.array([r["E"][D_UNITS[-1]] for r in res])
    ax[2].plot(E0, El, ".", ms=4, alpha=0.6)
    lim = [min(E0.min(), El.min()), max(E0.max(), El.max())]
    ax[2].plot(lim, lim, "k-", lw=0.7); ax[2].axhline(0, color="gray", lw=0.5)
    ax[2].set_xlabel(r"$E_0$"); ax[2].set_ylabel(rf"$E_{ {D_UNITS[-1]:.0f}} $")
    ax[2].set_title("(c) per window")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=150); fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def write_csv(res, ids, outdir):
    with open(outdir / "sep_windows.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "n_ground", "sigma_A_units", "n_eps"]
                    + [f"E_D{D:.0f}" for D in D_UNITS]
                    + [f"accept_data_D{D:.0f}" for D in D_UNITS])
        for wid, r in zip(ids, res):
            wr.writerow([wid, r["n"], f"{r['sigma']*L_UNITS:.4f}", r["n_eps"]]
                        + [f"{r['E'][D]:.5g}" for D in D_UNITS]
                        + [f"{r['acc'][D][0]:.4f}" for D in D_UNITS])
    with open(outdir / "sep_curves.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "D_units", "eps_units", "p_data", "p_model"])
        for wid, r in zip(ids, res):
            for D in D_UNITS:
                pd, pm = r["curves"][D]
                for i, e in enumerate(EPS):
                    wr.writerow([wid, f"{D:.0f}", f"{e*L_UNITS:.5g}", f"{pd[i]:.6g}", f"{pm[i]:.6g}"])


                                                            
def synthetic_window(rng, kind, n=1200, lattice=1e-4):
    xy = rng.random((n, 2))
    if kind == "iid":
        z = 0.5 + 0.05 * (xy[:, 0] - 0.5) + rng.uniform(-0.003, 0.003, n)
    elif kind == "bowl":
        z = (0.5 + 0.02 * ((xy[:, 0] - 0.5) ** 2 + (xy[:, 1] - 0.5) ** 2)
             + rng.uniform(-0.001, 0.001, n))
    else:                                                                            
                                                                             
                                                  
        k = 300
        cen = rng.random((k, 2)) * 1.4 - 0.2
        amp = rng.normal(0, 0.0008, k)
        d2 = ((xy[:, None, :] - cen[None, :, :]) ** 2).sum(-1)
        z = 0.5 + (amp[None, :] * np.exp(-d2 / (2 * 0.08 ** 2))).sum(1)            + rng.uniform(-0.001, 0.001, n)
    return np.floor(np.column_stack([xy, z]) / lattice) * lattice


def selftest(outdir, say):
    rng = np.random.default_rng(SEED)
    brng = np.random.default_rng(SEED + 1)
    summ = {}
    for kind in ("iid", "local", "bowl"):
        res = [analyse_window(synthetic_window(rng, kind), rng, n_accept=60_000)
               for _ in range(20)]
        summ[kind] = evaluate(res, say, f"SELF-TEST ({kind})", brng)
        figure(res, outdir / f"sep_selftest_{kind}", f"Self-test: {kind}", brng)
    say(f"\n--- Self-test requirements (PREDICTIONS_SEP.md, amendment, version {SELFTEST_VERSION}) ---")
    ok_iid = all(abs(m) < 0.05 for m in summ["iid"]["meds"])
    say(f"iid: |median E_D| < 0.05 at every D: {'OK' if ok_iid else 'NOT OK'}")
    L = summ["local"]
    has_excess = L["E0"] > MIN_E0
    drop_ok = L["dlo"] > 0
    removed_ok = has_excess and np.isfinite(L["removed"]) and L["removed"] >= 0.70
    ok_loc = has_excess and drop_ok and removed_ok
    rem = f"{L['removed']:.2f}" if np.isfinite(L["removed"]) else "not computed"
    say(f"local: E_0 = {L['E0']:+.3f} (needs > {MIN_E0}); paired drop CI lower bound "
        f"{L['dlo']:+.3f} (needs > 0); fraction removed {rem} (needs >= 0.70): "
        f"{'OK' if ok_loc else 'NOT OK'}")
    B = summ["bowl"]
    remb = f"{B['removed']:.2f}" if np.isfinite(B["removed"]) else "not computed"
    say(f"bowl (reported only, no requirement): E_0 = {B['E0']:+.3f}, fraction removed {remb}")
    say(f"SELF-TEST OVERALL: {'OK' if (ok_iid and ok_loc) else 'NOT OK'}")


                                                       
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="?")
    ap.add_argument("--outdir", default="sep_results")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(msg):
        print(msg, flush=True); log.append(msg)

    if args.selftest:
        selftest(out, say)
        (out / "sep_selftest_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
        return
    if args.npz is None:
        ap.error("give the .npz file, or --selftest")

    t0 = time.time()
    d = np.load(args.npz)
    X, Y, Z, cls = d["X"], d["Y"], d["Z"], d["classification"]
    scale = float(d["scales"][0])
    Lu = int(round(L_UNITS / scale))
    ix = (X - X.min()) // Lu
    iy = (Y - Y.min()) // Lu
    wid = ix * (iy.max() + 1) + iy
    order = np.argsort(wid, kind="stable")
    uw, start, cnt = np.unique(wid[order], return_index=True, return_counts=True)

    res, ids, eligible = [], [], 0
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
        P = P[np.all((P >= 0) & (P <= 1), axis=1)]
        if len(P) < N_MIN:
            continue
        res.append(analyse_window(P, np.random.default_rng([SEED, int(w)])))
        ids.append(int(w))
        if len(res) % 20 == 0:
            print(f"  {len(res)} windows, {time.time()-t0:.0f} s", flush=True)

    say(f"eligible ground windows: {eligible}; analysed: {len(res)}")
    brng = np.random.default_rng(SEED + 1)
    evaluate(res, say, "REAL DATA (Autzen)", brng)
    write_csv(res, ids, out)
    figure(res, out / "sep_test", "Autzen: excess vs minimum separation", brng)
    say(f"\nrun time {time.time()-t0:.0f} s; results in {out}/")
    (out / "sep_summary.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
