#!/usr/bin/env python3
   
import argparse
import sys
from pathlib import Path

import numpy as np

try:
    import laspy
except ImportError:
    sys.exit('laspy is missing. Run:  pip install "laspy[lazrs]" numpy')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="path to a .las or .laz file")
    ap.add_argument("--max-points", type=int, default=2_000_000,
                    help="random subsample size if the tile is larger (default 2,000,000)")
    ap.add_argument("--bbox", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="optional crop box in real-world X/Y units of the file")
    ap.add_argument("--seed", type=int, default=20261206,
                    help="seed for the random subsample (default 20261206)")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.exists():
        sys.exit(f"File not found: {src}")

    print(f"Reading {src} ...")
    las = laspy.read(src)
    hdr = las.header

                                                                       
    X = np.asarray(las.X, dtype=np.int64)
    Y = np.asarray(las.Y, dtype=np.int64)
    Z = np.asarray(las.Z, dtype=np.int64)
    scales = np.asarray(hdr.scales, dtype=np.float64)
    offsets = np.asarray(hdr.offsets, dtype=np.float64)
    n_total = X.size

    def attr(name, dtype):
        try:
            return np.asarray(las[name], dtype=dtype)
        except Exception:
            return np.zeros(n_total, dtype=dtype)

    cls = attr("classification", np.uint8)
    ret = attr("return_number", np.uint8)
    nret = attr("number_of_returns", np.uint8)

    keep = np.ones(n_total, dtype=bool)
    if args.bbox is not None:
        xmin, ymin, xmax, ymax = args.bbox
        xr = X * scales[0] + offsets[0]
        yr = Y * scales[1] + offsets[1]
        keep &= (xr >= xmin) & (xr <= xmax) & (yr >= ymin) & (yr <= ymax)
        print(f"Crop box kept {keep.sum():,} of {n_total:,} points")

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        sys.exit("No points left after cropping. Check the --bbox values.")
    if idx.size > args.max_points:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(idx, size=args.max_points, replace=False))
        print(f"Random subsample: {idx.size:,} points (seed {args.seed})")

    out = src.with_name(src.stem + "_prepared.npz")
    np.savez_compressed(
        out,
        X=X[idx], Y=Y[idx], Z=Z[idx],
        scales=scales, offsets=offsets,
        classification=cls[idx], return_number=ret[idx],
        number_of_returns=nret[idx],
        n_total_in_file=np.int64(n_total),
        source_name=np.array(src.name),
        seed=np.int64(args.seed),
    )

                            
    classes, counts = np.unique(cls[idx], return_counts=True)
    lines = [
        f"source file        : {src.name}",
        f"LAS version        : {hdr.version}",
        f"point format       : {hdr.point_format.id}",
        f"points in file     : {n_total:,}",
        f"points saved       : {idx.size:,}",
        f"scales (x,y,z)     : {tuple(scales)}",
        f"offsets (x,y,z)    : {tuple(offsets)}",
        f"real X range       : {X[idx].min()*scales[0]+offsets[0]:.3f} .. {X[idx].max()*scales[0]+offsets[0]:.3f}",
        f"real Y range       : {Y[idx].min()*scales[1]+offsets[1]:.3f} .. {Y[idx].max()*scales[1]+offsets[1]:.3f}",
        f"real Z range       : {Z[idx].min()*scales[2]+offsets[2]:.3f} .. {Z[idx].max()*scales[2]+offsets[2]:.3f}",
        "classification counts (ASPRS codes):",
    ] + [f"    {int(c):3d} : {int(k):,}" for c, k in zip(classes, counts)]
    try:
        crs = hdr.parse_crs()
        lines.append(f"CRS                : {crs.name if crs is not None else 'not stated'}")
    except Exception:
        lines.append("CRS                : could not be parsed")

    txt = src.with_name(src.stem + "_header.txt")
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out}  ({out.stat().st_size/1e6:.1f} MB)")
    print(f"Wrote {txt}")
    print("Upload both files.")


if __name__ == "__main__":
    main()
