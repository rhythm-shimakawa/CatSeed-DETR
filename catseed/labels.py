"""Ground-truth spectral-region boxes from the MOT input catalogs.

MOT columns (Wang et al. 2022a docs):
  NUMBER X_IMAGE Y_IMAGE A_IMAGE B_IMAGE THETA_IMAGE MAG_F158W
  SPECTEMP Z MODIMAGE RA DEC

In the released products the dispersion runs along the +y axis of the
grism image, and (X_IMAGE, Y_IMAGE) match the direct image.  The exact
offset/sign of the trace relative to the source position depends on the
aXe config and the 90-deg rotation applied by the sim pipeline, so the
geometry is parameterised and can be auto-calibrated on real files with
``scripts/verify_labels.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .fieldgeom import FieldGeometry

MOT_COLUMNS = ["NUMBER", "X_IMAGE", "Y_IMAGE", "A_IMAGE", "B_IMAGE",
               "THETA_IMAGE", "MAG", "SPECTEMP", "Z", "MODIMAGE", "RA", "DEC"]


def duplicate_mask(mot, tol=1.0):
    """True for catalog rows that duplicate a brighter row within ``tol`` px
    (sub-pixel multi-component entries; their trace photometry/labels are
    degenerate, keep only the brightest of each clump)."""
    from scipy.spatial import cKDTree
    x, y, mag = mot["X_IMAGE"], mot["Y_IMAGE"], mot["MAG"]
    tree = cKDTree(np.column_stack([x, y]))
    pairs = tree.query_pairs(tol, output_type="ndarray")
    dup = np.zeros(len(mot), bool)
    m = np.where(mag > 0, mag, np.inf)
    for i, j in pairs:                       # fainter member of each pair
        dup[i if m[i] >= m[j] else j] = True
    return dup

# Roman WFI grism: 1.00-1.93 um, ~10.8 A/pix  ->  ~860 px long first order
LAM_MIN, LAM_MAX, DISP_A_PER_PIX = 10000.0, 19300.0, 10.8


def load_mot(path):
    """Load an MOT catalog into a numpy record array."""
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] < 10:
        raise ValueError(f"unexpected MOT format ({data.shape[1]} cols) in {path}")
    rec = np.zeros(len(data), dtype=[(c, "f8") for c in MOT_COLUMNS])
    for i, c in enumerate(MOT_COLUMNS[: data.shape[1]]):
        rec[c] = data[:, i]
    return rec


@dataclass
class GrismGeometry:
    """Mapping from a direct-image position to its first-order trace box.

    In grism-image coordinates:
      disp axis y:  y in [y_src + d0, y_src + d1],  x in [x_src + perp offset]
    ``sign`` flips the dispersion direction; ``dx0/dy0`` are global offsets.
    """
    disp_axis: str = "y"
    sign: int = 1
    d0: float = 0.0                 # start of trace along dispersion (px)
    d1: float = (LAM_MAX - LAM_MIN) / DISP_A_PER_PIX   # ~861 px
    dx0: float = 0.0                # global cross-dispersion offset
    dy0: float = 0.0                # global dispersion-direction offset
    tilt: float = 0.0               # cross-disp drift per dispersion px

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    @classmethod
    def from_axe_conf(cls, beam, x0=2044.0, y0=2044.0, rotate=True):
        """Derive geometry from an aXe config evaluated at (x0, y0).

        ``rotate=True`` maps the aXe frame (disp along +x) onto the released
        images (disp along +y), as done by the simulation pipeline.
        """
        xoff, yoff = beam.trace_offset(x0, y0)
        p0 = beam.pixel_of_wavelength(x0, y0, LAM_MIN)
        p1 = beam.pixel_of_wavelength(x0, y0, LAM_MAX)
        lo, hi = min(p0, p1), max(p0, p1)
        if beam.beam != (0.0, 0.0):
            lo, hi = max(lo, beam.beam[0]), min(hi, beam.beam[1])
        slope = beam.trace_y(x0, y0, 1.0) - beam.trace_y(x0, y0, 0.0)
        if rotate:
            return cls(disp_axis="y", sign=1, d0=lo + xoff, d1=hi + xoff,
                       dx0=yoff + beam.trace_y(x0, y0, 0.0), dy0=0.0,
                       tilt=slope)
        return cls(disp_axis="x", sign=1, d0=lo + xoff, d1=hi + xoff,
                   dx0=0.0, dy0=yoff + beam.trace_y(x0, y0, 0.0), tilt=slope)


def spectrum_bbox(x, y, a_image, geom, pad_perp=2.5, min_w=16.0,
                  lam_range=None, half_w=None):
    """Bounding box (x0, y0, x1, y1) of the first-order spectrum of a source
    at direct-image position (x, y) with semi-major axis ``a_image`` (px).

    ``lam_range=(lmin, lmax)`` restricts the box to a wavelength interval
    (useful for emission-line-only boxes)."""
    if isinstance(geom, FieldGeometry):
        return geom.bbox(x, y, a_image, pad_perp=pad_perp, min_w=min_w,
                         lam_range=lam_range, half_w=half_w)
    d0, d1 = geom.d0, geom.d1
    if lam_range is not None:
        f0 = (lam_range[0] - LAM_MIN) / (LAM_MAX - LAM_MIN)
        f1 = (lam_range[1] - LAM_MIN) / (LAM_MAX - LAM_MIN)
        d0, d1 = geom.d0 + f0 * (geom.d1 - geom.d0), geom.d0 + f1 * (geom.d1 - geom.d0)
    if half_w is None:
        half_w = max(min_w / 2.0, 1.4 * a_image + pad_perp)
    tilt_span = abs(geom.tilt) * (d1 - d0)

    if geom.disp_axis == "y":
        y0 = y + geom.dy0 + geom.sign * d0
        y1 = y + geom.dy0 + geom.sign * d1
        xc = x + geom.dx0
        return (xc - half_w - tilt_span / 2, min(y0, y1),
                xc + half_w + tilt_span / 2, max(y0, y1))
    x0 = x + geom.dx0 + geom.sign * d0
    x1 = x + geom.dx0 + geom.sign * d1
    yc = y + geom.dy0
    return (min(x0, x1), yc - half_w - tilt_span / 2,
            max(x0, x1), yc + half_w + tilt_span / 2)


# Rest wavelengths (Angstrom) of lines searched for in faint sources
REST_LINES = {"OII": 3728.5, "Hb": 4862.7, "OIIIb": 4960.3, "OIIIa": 5008.2,
              "Ha": 6564.6, "SIIa": 6718.3, "SIIb": 6732.7}


def line_pixel_positions(x, y, z, geom):
    """Predicted grism-image positions of standard emission lines for a
    source at direct-image (x, y) and redshift z.

    Returns a list of (name, lam, xl, yl) for lines inside the grism band."""
    if isinstance(geom, FieldGeometry):
        return geom.line_positions(x, y, z, REST_LINES)
    out = []
    if z <= 0:
        return out
    for name, rest in REST_LINES.items():
        lam = rest * (1.0 + z)
        if not (LAM_MIN + 50 < lam < LAM_MAX - 50):
            continue
        frac = (lam - LAM_MIN) / (LAM_MAX - LAM_MIN)
        d = geom.d0 + frac * (geom.d1 - geom.d0)
        if geom.disp_axis == "y":
            xl = x + geom.dx0 + geom.tilt * (d - geom.d0)
            yl = y + geom.dy0 + geom.sign * d
        else:
            xl = x + geom.dx0 + geom.sign * d
            yl = y + geom.dy0 + geom.tilt * (d - geom.d0)
        out.append((name, lam, xl, yl))
    return out


def measure_line_snr(grism, xl, yl, noise, r_ap=3, r_bg=12):
    """Aperture S/N at a predicted line position, minus local background.

    Background is the median of a (2*r_bg+1)^2 box excluding the core, which
    also removes any continuum trace running through the aperture."""
    H, W = grism.shape
    xi, yi = int(round(xl)), int(round(yl))
    if not (r_bg <= xi < W - r_bg and r_bg <= yi < H - r_bg):
        return -np.inf
    patch = grism[yi - r_bg:yi + r_bg + 1, xi - r_bg:xi + r_bg + 1]
    core = grism[yi - r_ap:yi + r_ap + 1, xi - r_ap:xi + r_ap + 1]
    mask = np.ones(patch.shape, bool)
    c = r_bg
    mask[c - r_ap:c + r_ap + 1, c - r_ap:c + r_ap + 1] = False
    bg = np.median(patch[mask])
    npix = core.size
    return float((core.sum() - bg * npix) / (noise * np.sqrt(npix)))


def find_line_emitters(grism, mot, geom, direct_maglim=25.5,
                       snr_min=5.0, snr_ignore=3.0, a_min=1.0):
    """Locate *real* faint emission-line sources in the grism image.

    For every MOT source too faint for the direct-image catalog
    (MAG > direct_maglim) but with known z, measure the image S/N at each
    predicted line position.  Sources with a line above ``snr_min`` become
    class-2 targets (box around the detected lines); sources in
    [snr_ignore, snr_min) become 'ignore' regions that are excluded from the
    background loss, so the model is not punished either way.

    Returns (boxes2, ignore_boxes) as float32 arrays (N,4)/(M,4).
    """
    med = np.median(grism)
    noise = max(1.4826 * np.median(np.abs(grism - med)), 1e-6)
    boxes2, ignore = [], []
    H, W = grism.shape
    for row in mot:
        if row["MAG"] <= direct_maglim or row["MODIMAGE"] != 0:
            continue
        lines = line_pixel_positions(row["X_IMAGE"], row["Y_IMAGE"],
                                     row["Z"], geom)
        if not lines:
            continue
        snrs = [measure_line_snr(grism, xl, yl, noise)
                for _, _, xl, yl in lines]
        best = max(snrs)
        det = [lam for (_, lam, _, _), s in zip(lines, snrs) if s >= snr_min]
        if det:
            b = spectrum_bbox(row["X_IMAGE"], row["Y_IMAGE"],
                              max(row["A_IMAGE"], a_min), geom,
                              lam_range=(min(det) - 150, max(det) + 150))
            b = (max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H))
            if b[2] - b[0] >= 4 and b[3] - b[1] >= 4:
                boxes2.append(b)
        elif best >= snr_ignore:
            lam_all = [lam for _, lam, _, _ in lines]
            b = spectrum_bbox(row["X_IMAGE"], row["Y_IMAGE"],
                              max(row["A_IMAGE"], a_min), geom,
                              lam_range=(min(lam_all) - 200, max(lam_all) + 200))
            b = (max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H))
            if b[2] - b[0] >= 4 and b[3] - b[1] >= 4:
                ignore.append(b)
    return (np.asarray(boxes2, np.float32).reshape(-1, 4),
            np.asarray(ignore, np.float32).reshape(-1, 4))


def measure_trace_snr(grism, x, y, geom, noise, med, half_w=3.0,
                      mask_lines=None, mask_r=10):
    """Integrated S/N of the CONTINUUM trace of a source at (x, y).

    Sums a narrow strip along the full first-order trace; sensitive to
    surface brightness ~0.1 sigma/pix thanks to the ~5000-pix footprint.
    ``mask_lines`` = [(xl, yl), ...] predicted emission-line positions —
    segments within ``mask_r`` px along the dispersion axis are excluded,
    so line flux does not masquerade as continuum."""
    H, W = grism.shape
    if isinstance(geom, FieldGeometry):
        rows, strip = geom.rectified_strip(grism, x, y,
                                           half_w=max(int(round(half_w)), 2))
        if strip is None or len(rows) < 20:
            return -np.inf
        keep = np.ones(len(rows), bool)
        if mask_lines:
            for _, yl in mask_lines:
                keep &= np.abs(rows - yl) > mask_r
        if keep.sum() < 20:
            return -np.inf
        region = strip[keep]
        npix = region.size
        return float((region.sum() - med * npix) / (noise * np.sqrt(npix)))
    b = spectrum_bbox(x, y, 0.0, geom, min_w=2.0 * half_w)
    x0, y0 = int(max(b[0], 0)), int(max(b[1], 0))
    x1, y1 = int(min(b[2], W)), int(min(b[3], H))
    if x1 - x0 < 2 or y1 - y0 < 20:
        return -np.inf
    region = grism[y0:y1, x0:x1]
    if geom.disp_axis == "y":
        keep = np.ones(y1 - y0, bool)
        if mask_lines:
            for _, yl in mask_lines:
                lo = max(0, int(yl - mask_r) - y0)
                hi = min(y1 - y0, int(yl + mask_r) - y0 + 1)
                if hi > lo:
                    keep[lo:hi] = False
        if keep.sum() < 20:
            return -np.inf
        region = region[keep, :]
    else:
        keep = np.ones(x1 - x0, bool)
        if mask_lines:
            for xl, _ in mask_lines:
                lo = max(0, int(xl - mask_r) - x0)
                hi = min(x1 - x0, int(xl + mask_r) - x0 + 1)
                if hi > lo:
                    keep[lo:hi] = False
        if keep.sum() < 20:
            return -np.inf
        region = region[:, keep]
    npix = region.size
    return float((region.sum() - med * npix) / (noise * np.sqrt(npix)))


def measure_trace_width(grism, x, y, geom, noise, med, half_search=40,
                        thresh_sig=3.0):
    """Measured cross-dispersion half-width of a continuum trace.

    Collapses the trace along the dispersion axis (median) and expands
    from the center while the profile stays above threshold — captures the
    true visible extent of bright traces (PSF wings), which the catalog
    semi-major axis underestimates."""
    H, W = grism.shape
    if isinstance(geom, FieldGeometry):
        rows, strip = geom.rectified_strip(grism, x, y, half_w=half_search)
        if strip is None or len(rows) < 50:
            return None
        prof = np.median(strip, axis=0) - med
        n_along = strip.shape[0]
        center = half_search               # strip is trace-centred
        thr = thresh_sig * 1.253 * noise / np.sqrt(max(n_along, 1))
        if prof[center] <= thr:
            return None
        left = center
        while left > 0 and prof[left - 1] > thr:
            left -= 1
        right = center
        while right < len(prof) - 1 and prof[right + 1] > thr:
            right += 1
        return (right - left + 1) / 2.0
    b = spectrum_bbox(x, y, 0.0, geom, half_w=float(half_search))
    x0, y0 = int(max(b[0], 0)), int(max(b[1], 0))
    x1, y1 = int(min(b[2], W)), int(min(b[3], H))
    if x1 - x0 < 8 or y1 - y0 < 50:
        return None
    region = grism[y0:y1, x0:x1]
    if geom.disp_axis == "y":
        prof = np.median(region, axis=0) - med
        n_along = region.shape[0]
        center = int(round(x + geom.dx0)) - x0
    else:
        prof = np.median(region, axis=1) - med
        n_along = region.shape[1]
        center = int(round(y + geom.dy0)) - y0
    # sigma of a median over n samples ~ 1.253 * sigma / sqrt(n)
    thr = thresh_sig * 1.253 * noise / np.sqrt(max(n_along, 1))
    center = min(max(center, 0), len(prof) - 1)
    if prof[center] <= thr:
        return None
    left = center
    while left > 0 and prof[left - 1] > thr:
        left -= 1
    right = center
    while right < len(prof) - 1 and prof[right + 1] > thr:
        right += 1
    return (right - left + 1) / 2.0


def build_targets(grism, mot, geom, direct=None, direct_snr=5.0,
                  direct_maglim=26.5, line_snr=5.0, cont_snr=5.0,
                  ignore_snr=3.0, min_overlap=0.2, return_aux=False,
                  dropout_band=(5.0, 25.0), skip_duplicates=True,
                  real_c2="ignore", exclude_numbers=None,
                  return_records=False):
    """Full ground truth for one frame.

    A source becomes a target only if its spectrum is actually VISIBLE in
    the grism image — either the continuum trace (integrated S/N >=
    ``cont_snr``) or at least one emission line (aperture S/N >=
    ``line_snr``).  Direct imaging is much deeper than a single grism
    exposure, so most direct-detected sources have invisible spectra;
    labelling those would flood the target set with empty boxes.

    class 1 : visible spectrum, source detectable in the direct image
              (measured aperture S/N >= ``direct_snr`` when ``direct`` is
              given; MAG <= ``direct_maglim`` fallback otherwise).
              Box = full trace if the continuum is visible, else the
              line region.
    class 2 : visible emission lines, source NOT detectable in the
              direct image (line-region boxes)
    ignore  : marginal spectra (best S/N in [ignore_snr, threshold)) —
              excluded from the background loss

    ``real_c2`` policy for direct-undetected sources with a line above
    ``line_snr``: "label" makes them class-2 GT; "ignore" (default) makes
    them ignore regions — a shuffled-redshift control showed the apparent
    detections at this depth are noise coincidences (same rate, ~4%), so
    they must not enter the loss with either sign; "off" drops them.
    ``exclude_numbers``: MOT NUMBER values already handled by stage 1
    (subtracted traces) — excluded from the GT entirely.

    Returns (boxes (N,4), labels (N,), ignore_boxes (M,4)); with
    ``return_aux=True`` also returns counterpart-dropout candidates:
    borderline class-1 sources (direct S/N inside ``dropout_band``,
    detected lines, invisible continuum) whose counterpart channel entry
    can be erased to create class-2-like examples (see dataset).
    """
    H, W = grism.shape
    med_g = np.median(grism)
    noise_g = max(1.4826 * np.median(np.abs(grism - med_g)), 1e-6)
    if direct is not None:
        med_d = np.median(direct)
        noise_d = max(1.4826 * np.median(np.abs(direct - med_d)), 1e-6)

    dup = duplicate_mask(mot) if skip_duplicates else np.zeros(len(mot), bool)
    excl = set(exclude_numbers) if exclude_numbers is not None else None

    boxes, labels, ignore, aux = [], [], [], []
    records = {}     # per direct-detected source: seed ground truth
    for k, row in enumerate(mot):
        if dup[k] or (excl is not None and int(row["NUMBER"]) in excl):
            continue
        x, y, a = row["X_IMAGE"], row["Y_IMAGE"], row["A_IMAGE"]

        # --- direct-image detectability --------------------------------
        if direct is not None:
            r_ap = max(3, int(round(1.5 * a)))
            s_dir = measure_line_snr(direct, x, y, noise_d,
                                     r_ap=r_ap, r_bg=r_ap + 9)
        else:
            s_dir = np.inf if row["MAG"] <= direct_maglim else -np.inf
        detected_dir = s_dir >= direct_snr

        # --- emission-line measurement in the grism image --------------
        line_box, best_snr, lam_all, line_pos = None, -np.inf, [], []
        if row["Z"] > 0 and row["MODIMAGE"] == 0:
            lines = line_pixel_positions(x, y, row["Z"], geom)
            line_pos = [(xl, yl) for _, _, xl, yl in lines]
            if lines:
                snrs = [measure_line_snr(grism, xl, yl, noise_g)
                        for _, _, xl, yl in lines]
                best_snr = max(snrs)
                lam_all = [lam for _, lam, _, _ in lines]
                det = [lam for (_, lam, _, _), s in zip(lines, snrs)
                       if s >= line_snr]
                if det:
                    b = spectrum_bbox(x, y, max(a, 1.0), geom,
                                      lam_range=(min(det) - 150,
                                                 max(det) + 150))
                    b = _clip(b, W, H)
                    if b is not None:
                        line_box = b

        # --- continuum-trace visibility in the grism image -------------
        s_cont = measure_trace_snr(grism, x, y, geom, noise_g, med_g,
                                   half_w=max(3.0, 1.4 * a),
                                   mask_lines=line_pos)
        visible_cont = s_cont >= cont_snr

        # --- assemble target -------------------------------------------
        rec_box = None
        if visible_cont:
            hw = None
            wm = measure_trace_width(grism, x, y, geom, noise_g, med_g)
            if wm is not None:
                hw = max(wm + 2.0, 1.4 * a + 2.5, 8.0)
            b = spectrum_bbox(x, y, a, geom, half_w=hw)
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            cb = _clip(b, W, H)
            good_cov = (cb is not None and area > 0 and
                        (cb[2] - cb[0]) * (cb[3] - cb[1]) / area
                        >= min_overlap)
            if good_cov:
                rec_box = cb
                if detected_dir:
                    boxes.append(cb)
                    labels.append(1)
                elif real_c2 == "label":
                    boxes.append(cb)
                    labels.append(2)
                elif real_c2 == "ignore":
                    ignore.append(cb)
        elif line_box is not None:
            rec_box = line_box
            if detected_dir:
                boxes.append(line_box)
                labels.append(1)
                if (return_aux
                        and dropout_band[0] <= s_dir <= dropout_band[1]):
                    aux.append({"idx": len(boxes) - 1, "line_box": line_box,
                                "x": float(x), "y": float(y),
                                "number": int(row["NUMBER"]),
                                "r": float(max(4.0, 3.0 * a))})
            elif real_c2 == "label":
                boxes.append(line_box)
                labels.append(2)
            elif real_c2 == "ignore":
                ignore.append(line_box)
        if return_records and detected_dir:
            records[int(row["NUMBER"])] = {
                "visible": rec_box is not None,
                "box": rec_box, "s_dir": float(s_dir)}
        elif max(best_snr, s_cont) >= ignore_snr:
            if best_snr >= s_cont and lam_all:
                b = spectrum_bbox(x, y, max(a, 1.0), geom,
                                  lam_range=(min(lam_all) - 200,
                                             max(lam_all) + 200))
            else:
                b = spectrum_bbox(x, y, max(a, 1.0), geom)
            b = _clip(b, W, H)
            if b is not None:
                ignore.append(b)

    out = (np.asarray(boxes, np.float32).reshape(-1, 4),
           np.asarray(labels, np.int64),
           np.asarray(ignore, np.float32).reshape(-1, 4))
    if return_aux:
        out = out + (aux,)
    if return_records:
        out = out + (records,)
    return out


def _clip(b, W, H, min_size=4.0):
    cb = (max(b[0], 0.0), max(b[1], 0.0), min(b[2], float(W)), min(b[3], float(H)))
    if cb[2] - cb[0] < min_size or cb[3] - cb[1] < min_size:
        return None
    return cb


def mot_to_boxes(mot, geom, mag_limit=25.5, image_shape=(4088, 4088),
                 min_overlap=0.2):
    """Convert an MOT catalog to detection targets on the grism image.

    Returns ``boxes`` (N,4 float32, x0y0x1y1 clipped to the image) and
    ``labels`` (N int64, all class 1 = imaged source).  Sources fainter than
    ``mag_limit`` are dropped: they mimic what the standard pipeline would
    extract from the direct-image detection catalog.
    """
    H, W = image_shape
    boxes, labels = [], []
    for row in mot:
        if row["MAG"] > mag_limit:
            continue
        b = spectrum_bbox(row["X_IMAGE"], row["Y_IMAGE"], row["A_IMAGE"], geom)
        area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        cb = (max(b[0], 0), max(b[1], 0), min(b[2], W), min(b[3], H))
        carea = max(0.0, cb[2] - cb[0]) * max(0.0, cb[3] - cb[1])
        if area <= 0 or carea / area < min_overlap:
            continue
        boxes.append(cb)
        labels.append(1)
    return (np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            np.asarray(labels, dtype=np.int64))
