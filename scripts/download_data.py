#!/usr/bin/env python3
"""Download a subset of the Wang et al. (2022a) HLSS grism simulation
products from IRSA.

Each SCA set = direct FITS (383 MB) + slitless FITS (383 MB) + MOT catalog.
Start small:  python scripts/download_data.py --fov 0 --roll 0 --dither 0x_0y --sca 1 2

Full listing: https://irsa.ipac.caltech.edu/data/theory/Roman/Wang2022a/
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE = "https://irsa.ipac.caltech.edu/data/theory/Roman/Wang2022a/products"


def remote_size(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            return int(r.headers.get("Content-Length") or -1)
    except Exception:
        return -1


def fetch(url, dest: Path, skip_existing=True):
    dest.parent.mkdir(parents=True, exist_ok=True)
    rsize = remote_size(url)
    if skip_existing and dest.exists():
        lsize = dest.stat().st_size
        if lsize > 0 and (rsize < 0 or lsize == rsize):
            print(f"[skip] {dest}")
            return True
        print(f"[redo] {dest.name}: local {lsize/1e6:.1f} MB "
              f"!= remote {rsize/1e6:.1f} MB (incomplete download)")
    print(f"[get ] {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        lsize = dest.stat().st_size
        if 0 < rsize != lsize:
            print(f"[fail] size mismatch after download "
                  f"({lsize} != {rsize}); removing partial file")
            dest.unlink()
            return False
        print(f"       -> {dest} ({lsize/1e6:.1f} MB)")
        return True
    except Exception as e:
        print(f"[fail] {e}")
        if dest.exists():
            dest.unlink()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data", help="output root directory")
    ap.add_argument("--fov", type=int, nargs="+", default=[0])
    ap.add_argument("--roll", type=int, nargs="+", default=[0],
                    choices=[0, 5, 170, 175])
    ap.add_argument("--dither", nargs="+", default=["0x_0y"],
                    choices=["0x_0y", "1022x_1022y"])
    ap.add_argument("--sca", type=int, nargs="+", default=[1])
    ap.add_argument("--config", action="store_true", default=True,
                    help="also fetch aXe configuration files")
    args = ap.parse_args()

    out = Path(args.out)
    if args.config:
        for det in set(args.sca):
            fetch(f"{BASE}/configuration/Roman.det{det}.07242020.conf",
                  out / "configuration" / f"Roman.det{det}.07242020.conf")
        fetch(f"{BASE}/configuration/sens_0720_2020.fits",
              out / "configuration" / "sens_0720_2020.fits")

    for fov in args.fov:
        for roll in args.roll:
            for dith in args.dither:
                for sca in args.sca:
                    stem = (f"GRS_FOV{fov}_roll{roll}_dx{dith.split('x')[0]}"
                            f"_dy{dith.split('_')[1][:-1]}_SCA{sca}")
                    rel = f"FOV{fov}/roll_{roll}/dither_{dith}/SCA{sca}"
                    for kind in ("direct", "slitless"):
                        fetch(f"{BASE}/{rel}/{stem}_{kind}_final.fits",
                              out / rel / f"{stem}_{kind}_final.fits")
                    mot = f"MOT_SCA{sca}_roll_{roll}_dither_{dith}_cut_zcut.txt"
                    fetch(f"{BASE}/{rel}/{mot}", out / rel / mot)

    print("\nDone. Cite Wang et al. (2022a) and DOI 10.26131/IRSA548.")


if __name__ == "__main__":
    main()
