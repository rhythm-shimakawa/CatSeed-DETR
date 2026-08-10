"""Stage 1 of the two-stage detector: model and subtract bright traces.

Catalog-driven, deterministic (no learning).  For every direct-detected
source above a S/N threshold, the first-order trace is modelled as a
Gaussian cross-dispersion profile (per-source width measured on the
direct image, centre following the calibrated geometry incl. tilt) with
a free amplitude per dispersion row.  Amplitudes are fitted by optimal
extraction against the current residual, iterating bright-to-faint
(Gauss-Seidel) so that overlapping traces deblend each other.

Outputs, per threshold:
  runs/stage1/snr{T}/residual_stats.json   noise / tail statistics
  runs/stage1/snr{T}/cutouts.png           orig | model | residual regions
  runs/stage1/snr{T}/histograms.png        normalized pixel distributions
  runs/stage1/snr{T}/fluxcal.png           fitted trace flux vs direct flux
  runs/stage1/snr{T}/fluxcal.json          slope / intercept / scatter
The deblended trace photometry doubles as the contamination-robust
flux calibration (fluxcal v2).

Usage:
  python scripts/stage1_subtract.py --sca-dir data/FOV0/roll_0/dither_0x_0y/SCA1 \
      --geometry runs/geom/geometry.json --thresholds 10,15,20,30 --out runs/stage1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .axeconf import eval_field_poly, parse_axe_conf
from .fieldgeom import FieldGeometry
from .labels import GrismGeometry, load_mot, measure_line_snr


# ----------------------------------------------------------------- io utils
def read_fits_image(path):
    """First 2-D image HDU as float32 (torch-free copy of rgx.dataset's)."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as hdul:
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
                return np.asarray(hdu.data, dtype=np.float32)
    raise ValueError(f"no 2-D image found in {path}")


def find_sca_files(sca_dir):
    sca_dir = Path(sca_dir)
    slit = sorted(sca_dir.glob("*_slitless_final.fits"))
    mot = sorted(sca_dir.glob("MOT_*_cut_zcut.txt"))
    if not slit or not mot:
        raise FileNotFoundError(f"no slitless/MOT files under {sca_dir}")
    direct = Path(str(slit[0]).replace("_slitless_final.fits",
                                       "_direct_final.fits"))
    return direct, slit[0], mot[0]


# ------------------------------------------------------- source measurements
def source_sigma_x(direct, x, y, med, half=7):
    """Cross-dispersion (x) RMS width of a source, from the direct image."""
    H, W = direct.shape
    xi, yi = int(round(x)), int(round(y))
    x0, x1 = max(xi - half, 0), min(xi + half + 1, W)
    y0, y1 = max(yi - half, 0), min(yi + half + 1, H)
    cut = np.clip(direct[y0:y1, x0:x1] - med, 0, None)
    prof = cut.sum(axis=0)
    tot = prof.sum()
    if tot <= 0:
        return 1.2
    xs = np.arange(x0, x1, dtype=np.float64)
    mu = (prof * xs).sum() / tot
    var = (prof * (xs - mu) ** 2).sum() / tot
    return float(np.clip(np.sqrt(max(var, 0.25)), 0.8, 6.0))


def select_bright(mot, direct, med_d, noise_d, snr_min):
    """Direct-detected sources above snr_min, brightest first."""
    rows, snrs, sigmas, fluxes = [], [], [], []
    for row in mot:
        x, y, a = row["X_IMAGE"], row["Y_IMAGE"], row["A_IMAGE"]
        r_ap = max(3, int(round(1.5 * a)))
        s = measure_line_snr(direct, x, y, noise_d, r_ap=r_ap, r_bg=r_ap + 9)
        if s < snr_min:
            continue
        xi, yi = int(round(x)), int(round(y))
        H, W = direct.shape
        x0, x1 = max(xi - r_ap, 0), min(xi + r_ap + 1, W)
        y0, y1 = max(yi - r_ap, 0), min(yi + r_ap + 1, H)
        f = float((direct[y0:y1, x0:x1] - med_d).sum())
        rows.append(row); snrs.append(s)
        sigmas.append(source_sigma_x(direct, x, y, med_d))
        fluxes.append(f)
    order = np.argsort(fluxes)[::-1]
    return ([rows[i] for i in order], np.array(snrs)[order],
            np.array(sigmas)[order], np.array(fluxes)[order])


def merge_groups(rows, sigmas, fluxes, merge_dx=2.0, merge_dmag=1.0):
    """Group sources whose traces share a column within ``merge_dx`` px at
    comparable brightness (|dmag| < merge_dmag).  The amplitude SPLIT of
    such pairs is degenerate (estimator correlation exp(-dx^2/4 sigma^2)),
    while the SUM is well constrained — so each group is modelled as ONE
    trace anchored on its brightest member and flagged for photometry.

    Returns (groups, flags): groups is a list of index lists (brightest
    first); flags[i] is True when source i is part of a multi-source group.
    """
    n = len(rows)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    xs = np.array([r["X_IMAGE"] for r in rows])
    mags = np.array([r["MAG"] for r in rows])
    order = np.argsort(xs)
    for ii in range(n - 1):
        a = order[ii]
        for jj in range(ii + 1, n):
            b = order[jj]
            if xs[b] - xs[a] >= merge_dx:
                break
            if abs(mags[a] - mags[b]) < merge_dmag:
                parent[find(a)] = find(b)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out = []
    flags = np.zeros(n, bool)
    for g in groups.values():
        g = sorted(g, key=lambda i: -fluxes[i])
        out.append(g)
        if len(g) > 1:
            flags[np.array(g)] = True
    return out, flags


# ------------------------------------------------------------- trace fitting
class TraceModel:
    """Per-source trace: window geometry + per-row Gaussian amplitude."""

    __slots__ = ("rows", "xc", "x0", "x1", "amp", "amp_raw", "sigma")

    def __init__(self, row, sigma, geom, shape, d_pad=0.0):
        H, W = shape
        x, y = row["X_IMAGE"], row["Y_IMAGE"]
        if isinstance(geom, FieldGeometry):
            self.rows = geom.trace_rows(x, y, H, d_pad=d_pad)
        else:
            r = np.arange(H, dtype=np.float64)
            d = geom.sign * (r - y - geom.dy0)
            ok = ((d >= min(geom.d0, geom.d1) - d_pad) &
                  (d <= max(geom.d0, geom.d1) + d_pad))
            self.rows = np.nonzero(ok)[0]
        self.sigma = sigma
        if len(self.rows) == 0:
            self.xc = np.zeros(0); self.x0 = self.x1 = 0
            self.amp = np.zeros(0, np.float32)
            self.amp_raw = np.zeros(0, np.float32)
            return
        if isinstance(geom, FieldGeometry):
            self.xc = geom.trace_x(x, y, self.rows)
        else:
            self.xc = (x + geom.dx0 +
                       geom.tilt * (d[self.rows] - geom.d0)).astype(np.float64)
        half = max(4.0, 3.5 * sigma) + 3.0     # +3 margin for centre refits
        self.x0 = int(max(np.floor(self.xc.min() - half), 0))
        self.x1 = int(min(np.ceil(self.xc.max() + half) + 1, W))
        if self.x1 - self.x0 < 2:
            self.rows = self.rows[:0]; self.xc = self.xc[:0]
        self.amp = np.zeros(len(self.rows), np.float32)
        self.amp_raw = np.zeros(len(self.rows), np.float32)

    def weights(self):
        xs = np.arange(self.x0, self.x1, dtype=np.float64)
        return np.exp(-0.5 * ((xs[None, :] - self.xc[:, None])
                              / self.sigma) ** 2)

    def flux(self):
        """Total trace flux from the UNCLIPPED amplitudes (clipping rectifies
        noise and would put a positive bias floor under faint traces)."""
        return float(self.amp_raw.sum() * self.sigma * np.sqrt(2 * np.pi))

    def flux_err(self, noise):
        """1-sigma uncertainty of flux() from per-row LS variance."""
        if len(self.rows) == 0:
            return np.inf
        denom = (self.weights() ** 2).sum(axis=1)
        var_a = noise ** 2 / np.maximum(denom, 1e-9)
        return float(np.sqrt(var_a.sum()) * self.sigma * np.sqrt(2 * np.pi))

    def refine(self, resid, noise):
        """Re-measure profile centre and width from the grism data itself
        (amplitude-weighted mean cross-dispersion profile of this trace,
        neighbours already subtracted in ``resid``)."""
        if len(self.rows) == 0 or self.amp.max() <= 0:
            return
        sub = resid[self.rows, self.x0:self.x1]   # own model already re-added
        wt = np.clip(self.amp, 0, None)
        use = wt > 3.0 * noise                # rows with a real detection
        if use.sum() < 30:
            return
        xs = np.arange(self.x0, self.x1, dtype=np.float64)
        rel = xs[None, :] - self.xc[use, None]      # tilt-corrected offsets
        core = np.clip(sub[use], 0, None) * (np.abs(rel) <= 3.5 * self.sigma)
        tot = core.sum(axis=1)
        good = tot > 0
        if good.sum() < 30:
            return
        cen = (core * rel).sum(axis=1)[good] / tot[good]     # per-row offset
        ww = wt[use][good]
        dx = float(np.clip(np.average(cen, weights=ww), -3.0, 3.0))
        var = ((core[good] * (rel[good] - cen[:, None]) ** 2).sum(axis=1)
               / tot[good])
        sig = np.sqrt(max(np.average(var, weights=ww), 0.25))
        self.xc = self.xc + dx
        self.sigma = float(np.clip(sig, 0.8, 6.0))


def fit_subtract(resid, traces, passes=3, smooth=0, noise=1.0):
    """Gauss-Seidel amplitude fitting; modifies ``resid`` in place."""
    for p in range(passes):
        dmax = 0.0
        for t in traces:
            if len(t.rows) == 0:
                continue
            if p == 1:                      # neighbours subtracted once:
                w0 = t.weights()            # re-measure centre & width
                resid[t.rows, t.x0:t.x1] += t.amp[:, None] * w0
                t.refine(resid, noise)
                t.amp = np.zeros_like(t.amp)
            w = t.weights()
            sub = resid[t.rows, t.x0:t.x1]
            if p > 1:                       # add own model back before refit
                sub += t.amp[:, None] * w
            denom = (w * w).sum(axis=1)
            full = t.sigma * np.sqrt(np.pi)      # denom of an untruncated psf
            good = denom > 0.2 * full            # window holds enough of it
            a_raw = np.where(good,
                             (w * sub).sum(axis=1) / np.maximum(denom, 1e-9),
                             0.0)
            a = np.clip(a_raw, 0, None).astype(np.float32)
            if smooth and smooth > 1:
                from scipy.ndimage import median_filter
                a = median_filter(a, size=smooth)
            sub -= a[:, None] * w
            resid[t.rows, t.x0:t.x1] = sub
            dmax = max(dmax, float(np.abs(a - t.amp).max()) if len(a) else 0.0)
            t.amp = a
            t.amp_raw = a_raw.astype(np.float32)   # unbiased, for photometry
        yield p, dmax


# ----------------------------------------------------------- channel outputs
def render_c_channel(c_rows, c_sigmas, c_fpred, geom, shape):
    """Predicted-trace channel C for the UNsubtracted faint layer: each
    direct-detected source below the stage-1 threshold is painted at its
    field-dependent trace position with the flux the isolated calibration
    predicts (flat along the trace, Gaussian across it)."""
    C = np.zeros(shape, np.float32)
    for row, sig, fp in zip(c_rows, c_sigmas, c_fpred):
        if fp <= 0:
            continue
        t = TraceModel(row, sig, geom, shape)
        if len(t.rows) == 0:
            continue
        per_row = fp / len(t.rows)
        C[t.rows, t.x0:t.x1] += (per_row / (sig * np.sqrt(2 * np.pi))
                                 ) * t.weights().astype(np.float32)
    return C


def write_channels(out_dir, tag, resid, model, C, meta, sub_cat, c_cat):
    from astropy.io import fits
    ch = Path(out_dir) / f"{tag}_channels"
    ch.mkdir(parents=True, exist_ok=True)
    hdr = fits.Header()
    for k, v in meta.items():
        if isinstance(v, (int, float, str)):
            hdr[k[:8].upper()] = v
    for name, img in (("R", resid), ("M", model), ("C", C)):
        fits.PrimaryHDU(img.astype(np.float32), header=hdr).writeto(
            ch / f"{name}.fits", overwrite=True)
    (ch / "meta.json").write_text(json.dumps(meta, indent=2))
    for name, cat in (("stage1_subtracted", sub_cat), ("c_layer", c_cat)):
        lines = [",".join(cat["cols"])]
        for r in cat["rows"]:
            lines.append(",".join(f"{v:.6g}" if isinstance(v, float) else str(v)
                                  for v in r))
        (ch / f"{name}.csv").write_text("\n".join(lines) + "\n")
    return ch


# ---------------------------------------------------------------- diagnostics
def robust_stats(img):
    med = float(np.median(img))
    mad = float(1.4826 * np.median(np.abs(img - med)))
    return med, max(mad, 1e-9)


def tail_fractions(z):
    return {f"frac_gt_{t}sig": float(np.mean(z > t)) for t in (3, 5, 10, 30)}


def make_cutouts_png(path, orig, model, resid, regions, vmin, vmax):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(regions)
    fig, axes = plt.subplots(n, 3, figsize=(13, 4.3 * n))
    axes = np.atleast_2d(axes)
    for i, (y0, y1, x0, x1, tag) in enumerate(regions):
        for j, (im, name) in enumerate(((orig, "original"), (model, "model"),
                                        (resid, "residual"))):
            ax = axes[i, j]
            ax.imshow(im[y0:y1, x0:x1], origin="lower", cmap="gray_r",
                      vmin=vmin, vmax=vmax)
            ax.set_title(f"{tag} {name}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def make_hist_png(path, z_orig, z_resid, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(-5, 10, 121)
    for z, lab in ((z_orig, "original"), (z_resid, "residual")):
        axes[0].hist(np.clip(z, -5, 10).ravel()[::7], bins=bins,
                     histtype="step", label=lab, log=True)
    axes[0].set_xlabel("(pixel - med) / sigma"); axes[0].legend()
    axes[0].set_title(title, fontsize=9)
    bins2 = np.linspace(-3, 5, 121)
    for z, lab in ((z_orig, "original"), (z_resid, "residual")):
        axes[1].hist(np.arcsinh(np.clip(z, -50, 1e5) / 3.0).ravel()[::7],
                     bins=bins2, histtype="step", label=lab, log=True)
    axes[1].set_xlabel("asinh(z/3)  (= dataset normalize())"); axes[1].legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fluxcal_fit(fd, fg):
    """Robust (Theil-Sen on binned medians) log-log fit."""
    lx, ly = np.log10(fd), np.log10(fg)
    slope, intercept = np.polyfit(lx, ly, 1)
    resid = ly - (slope * lx + intercept)
    keep = np.abs(resid - np.median(resid)) < 3 * 1.4826 * np.median(
        np.abs(resid - np.median(resid))) + 1e-9
    slope, intercept = np.polyfit(lx[keep], ly[keep], 1)
    resid = ly - (slope * lx + intercept)
    scatter = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    return float(slope), float(intercept), float(scatter), int(keep.sum())


def make_fluxcal_png(path, fd, fg, slope, intercept, scatter,
                     iso_mask=None, iso_fit=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lx, ly = np.log10(fd), np.log10(fg)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(lx, ly, s=4, alpha=0.25, label="all (deblended)")
    xs = np.linspace(lx.min(), lx.max(), 50)
    ax.plot(xs, slope * xs + intercept, "r-", lw=1,
            label=f"all: slope={slope:.2f}, {scatter:.2f} dex")
    if iso_mask is not None and iso_mask.sum() > 10:
        ax.scatter(lx[iso_mask], ly[iso_mask], s=6, color="k", alpha=0.6,
                   label=f"isolated dx>5px (n={int(iso_mask.sum())})")
        if iso_fit:
            ax.plot(xs, iso_fit["slope"] * xs + iso_fit["intercept"], "g-",
                    lw=1.2, label=f"iso: slope={iso_fit['slope']:.2f}, "
                                  f"{iso_fit['scatter_dex']:.2f} dex")
    ax.set_xlabel("log10 F_direct"); ax.set_ylabel("log10 F_trace (fitted)")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sca-dir", required=True)
    ap.add_argument("--geometry", default=None,
                    help="legacy global geometry json (--axe-conf preferred)")
    ap.add_argument("--thresholds", default="50")
    ap.add_argument("--merge-dx", type=float, default=2.0,
                    help="merge sources whose trace columns are closer than "
                         "this AND within --merge-dmag (amplitude split is "
                         "degenerate below ~2 px; the SUM is well fitted)")
    ap.add_argument("--merge-dmag", type=float, default=1.0)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--smooth", type=int, default=0,
                    help="median window on per-row amplitudes (0 = off; "
                         "smoothing risks leaving emission lines in the "
                         "residual, so default off)")
    ap.add_argument("--out", default="runs/stage1")
    ap.add_argument("--axe-conf", default=None,
                    help="aXe .conf for the FIELD-DEPENDENT trace model "
                         "(strongly recommended; the global geometry is off "
                         "by up to ~25 px at the field edges)")
    ap.add_argument("--pad-disp", type=float, default=100.0,
                    help="extend the modelled dispersion range by this many "
                         "px on both ends (real traces run past d0/d1)")
    ap.add_argument("--save-residual", action="store_true",
                    help="save residual as float32 .npy (large)")
    ap.add_argument("--save-channels", action="store_true",
                    help="write the stage-2 input channels R/M/C as FITS "
                         "plus meta.json and the stage-1/C-layer catalogs")
    args = ap.parse_args()

    direct_p, slit_p, mot_p = find_sca_files(args.sca_dir)
    tag = Path(args.sca_dir).name
    if args.axe_conf:
        geom = FieldGeometry(args.axe_conf)
        print(f"[{tag}] field-dependent trace model from {args.axe_conf}")
    elif args.geometry:
        geom = GrismGeometry.load(args.geometry)
    else:
        sys.exit("need --axe-conf (recommended) or --geometry")
    grism = read_fits_image(slit_p)
    direct = read_fits_image(direct_p)
    mot = load_mot(mot_p)
    med_g, noise_g = robust_stats(grism)
    med_d, noise_d = robust_stats(direct)
    print(f"[{tag}] grism med={med_g:.3f} sig={noise_g:.3f}; "
          f"direct med={med_d:.3f} sig={noise_d:.3f}; {len(mot)} MOT rows")

    thresholds = [float(t) for t in args.thresholds.split(",")]
    # brightest star region + a median-brightness region for the cutouts
    ys, xs = np.unravel_index(np.argmax(grism), grism.shape)
    regions = [
        (max(ys - 300, 0), min(ys + 300, grism.shape[0]),
         max(xs - 300, 0), min(xs + 300, grism.shape[1]), "brightest"),
        (1800, 2400, 1800, 2400, "central"),
        (400, 1000, 3000, 3600, "corner"),
    ]

    rows_all, snrs_all, sigmas_all, fluxes_all = select_bright(
        mot, direct, med_d, noise_d, 5.0)      # one pass; split per threshold

    summary = {}
    for T in thresholds:
        t0 = time.time()
        bsel = snrs_all >= T
        rows = [r for r, k in zip(rows_all, bsel) if k]
        snrs, sigmas, fluxes = snrs_all[bsel], sigmas_all[bsel], fluxes_all[bsel]
        groups, merged_flag = merge_groups(rows, sigmas, fluxes,
                                           args.merge_dx, args.merge_dmag)
        traces, g_fd, g_mag, g_x, g_merged = [], [], [], [], []
        for g in groups:
            anchor = g[0]                      # brightest member
            ys = [rows[i]["Y_IMAGE"] for i in g]
            extra = max(abs(yy - ys[0]) for yy in ys)
            xspread = (max(rows[i]["X_IMAGE"] for i in g) -
                       min(rows[i]["X_IMAGE"] for i in g))
            sig0 = max(sigmas[i] for i in g) + 0.5 * xspread
            traces.append(TraceModel(rows[anchor], sig0, geom, grism.shape,
                                     d_pad=args.pad_disp + extra))
            g_fd.append(sum(fluxes[i] for i in g))
            g_mag.append(rows[anchor]["MAG"])
            g_x.append(rows[anchor]["X_IMAGE"])
            g_merged.append(len(g) > 1)
        g_merged = np.array(g_merged)
        n_multi = int(g_merged.sum())
        print(f"  [snr{T:g}] {len(rows)} sources -> {len(groups)} trace "
              f"models ({n_multi} merged groups)")
        resid = grism - med_g
        for p, dmax in fit_subtract(resid, traces, args.passes, args.smooth,
                                    noise=noise_g):
            print(f"  [snr{T:g}] pass {p + 1}/{args.passes} "
                  f"max|dA|={dmax:.3f} ({time.time() - t0:.0f}s)")
        model = grism - med_g - resid

        out = Path(args.out) / f"{tag}_snr{T:g}"
        out.mkdir(parents=True, exist_ok=True)
        z_o = (grism - med_g) / noise_g
        z_r = resid / noise_g
        med_r, noise_r = robust_stats(resid)
        stats = {
            "threshold": T, "n_sources": len(rows),
            "n_modeled": len(traces), "n_merged_groups": n_multi,
            "model_area_frac": float(np.mean(model > noise_g)),
            "noise_orig": noise_g, "noise_resid": noise_r,
            "orig": tail_fractions(z_o), "resid": tail_fractions(z_r),
            "passes": args.passes, "smooth": args.smooth,
            "runtime_s": round(time.time() - t0, 1),
        }
        # flux calibration byproduct from the deblended trace photometry;
        # require a >5 sigma trace so faint-end log selection is on signal,
        # not on upward noise fluctuations
        fg_all = np.array([t.flux() for t in traces])
        fe_all = np.array([t.flux_err(noise_g) for t in traces])
        fd = np.asarray(g_fd)
        ok = (fd > 0) & (fg_all > 5 * fe_all) & (~g_merged)
        fd, fg = fd, fg_all
        # column-isolation metric: nearest catalog source of comparable
        # brightness in x.  Nearly coincident columns (< ~3 px) are
        # degenerate in the fit and their photometry absorbs the neighbour,
        # so the CLEAN calibration uses isolated sources only.
        xm, magm = mot["X_IMAGE"], mot["MAG"]
        xs_sel = np.asarray(g_x)
        mag_sel = np.asarray(g_mag)
        crowd = np.array([np.where(
            (np.abs(xm - xs_sel[k]) > 1e-6) & (magm < mag_sel[k] + 1.0),
            np.abs(xm - xs_sel[k]), 1e9).min() for k in range(len(xs_sel))])
        if ok.sum() > 50:
            sl, ic, sc, nk = fluxcal_fit(fd[ok], fg[ok])
            stats["fluxcal"] = {"slope": sl, "intercept": ic,
                                "scatter_dex": sc, "n_used": nk}
            iso = ok & (crowd > 5.0)
            if iso.sum() > 50:
                sli, ici, sci, nki = fluxcal_fit(fd[iso], fg[iso])
                stats["fluxcal_isolated"] = {
                    "slope": sli, "intercept": ici, "scatter_dex": sci,
                    "n_used": nki, "min_dx_px": 5.0}
            (out / "fluxcal.json").write_text(json.dumps(
                {k: stats[k] for k in ("fluxcal", "fluxcal_isolated")
                 if k in stats}, indent=2))
            make_fluxcal_png(out / "fluxcal.png", fd[ok], fg[ok], sl, ic, sc,
                             iso_mask=iso[ok],
                             iso_fit=stats.get("fluxcal_isolated"))
        (out / "residual_stats.json").write_text(json.dumps(stats, indent=2))
        make_cutouts_png(out / "cutouts.png", grism - med_g, model, resid,
                         regions, vmin=-2 * noise_g, vmax=12 * noise_g)
        make_hist_png(out / "histograms.png", z_o, z_r,
                      f"{tag} snr>{T:g}: n={len(traces)}")
        if args.save_residual:
            np.save(out / "residual.npy", resid.astype(np.float32))
        if args.save_channels:
            csel = ~bsel & (snrs_all >= 5.0)
            c_rows = [r for r, k in zip(rows_all, csel) if k]
            c_sig = sigmas_all[csel]
            fi = stats.get("fluxcal_isolated") or stats.get("fluxcal")
            c_fp = np.where(fluxes_all[csel] > 0, 10.0 ** (
                fi["slope"] * np.log10(np.maximum(fluxes_all[csel], 1e-9))
                + fi["intercept"]), 0.0)
            Cimg = render_c_channel(c_rows, c_sig, c_fp, geom, grism.shape)
            meta = {"tag": tag, "threshold": T, "sigma_g": noise_g,
                    "med_g": med_g, "sigma_d": noise_d, "med_d": med_d,
                    "med_r": float(np.median(resid)),
                    "c_gain": 30.0,   # multiply C at load: predicted traces
                                      # are ~0.1 sigma/px physically
                    "c_snr_min": 5.0, "n_subtracted": len(rows),
                    "n_models": len(traces), "n_c_layer": len(c_rows),
                    "fluxcal": stats.get("fluxcal"),
                    "fluxcal_isolated": stats.get("fluxcal_isolated"),
                    "axe_conf": args.axe_conf,
                    "geometry": {"x0_shift": getattr(geom, "x0_shift", None),
                                 "row_ref": getattr(geom, "row_ref", None),
                                 "disp_sign": getattr(geom, "disp_sign", None)}}
            sub_cat = {"cols": ["NUMBER", "X", "Y", "MAG", "SNR", "MERGED"],
                       "rows": [[int(r["NUMBER"]), float(r["X_IMAGE"]),
                                 float(r["Y_IMAGE"]), float(r["MAG"]),
                                 float(s), int(m)]
                                for r, s, m in zip(rows, snrs, merged_flag)]}
            c_cat = {"cols": ["NUMBER", "X", "Y", "MAG", "SNR", "SIGMA_X",
                              "F_PRED"],
                     "rows": [[int(r["NUMBER"]), float(r["X_IMAGE"]),
                               float(r["Y_IMAGE"]), float(r["MAG"]),
                               float(s), float(sg), float(fp)]
                              for r, s, sg, fp in zip(
                                  c_rows, snrs_all[csel], c_sig, c_fp)]}
            ch = write_channels(args.out, tag, resid, model, Cimg, meta,
                                sub_cat, c_cat)
            print(f"  [snr{T:g}] channels written to {ch}")
        print(f"  [snr{T:g}] n={len(traces)} noise {noise_g:.3f}->{noise_r:.3f}"
              f"  >5sig {stats['orig']['frac_gt_5sig']:.4f}->"
              f"{stats['resid']['frac_gt_5sig']:.4f}"
              + (f"  fluxcal slope={stats['fluxcal']['slope']:.2f}"
                 f" scatter={stats['fluxcal']['scatter_dex']:.2f}"
                 if "fluxcal" in stats else ""))
        summary[f"snr{T:g}"] = stats
    (Path(args.out) / f"{tag}_summary.json").write_text(
        json.dumps(summary, indent=2))
    print(f"saved diagnostics under {args.out}/")


if __name__ == "__main__":
    main()
