"""Field-dependent grism trace geometry (image coordinates).

Replaces the global GrismGeometry approximation, which is only exact at
the field centre — the aXe DYDX/DLDP coefficients are 2-D polynomials of
the source position and vary by up to ~50 px (offset) and ~10x (tilt)
across an SCA.

Empirically validated mapping for the Wang et al. (2022a) products
(SCA1: trace offset MAD 0.03 px, slope MAD 1.7e-4 on isolated bright
traces; dispersion zeropoint calibrated on stacked emission lines):

  cross-dispersion:  x_trace(u) = X + A0(X,Y) + x0_shift
                                  - A1(X,Y) * u + A2(X,Y) * u**2
                     with u = row - Y and A_i = DYDX_A_i evaluated
                     directly at (X_IMAGE, Y_IMAGE)
  dispersion:        row(lambda) = Y + row_ref + p(lambda)
                     with p = (lambda - DLDP_A_0(X,Y)) / DLDP_A_1(X,Y)

``x0_shift`` and ``row_ref`` are global constants calibrated on data
(scripts/verify_labels.py will refit them; defaults below are the SCA1
calibration).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .axeconf import eval_field_poly, parse_axe_conf

LAM_MIN, LAM_MAX = 10000.0, 19300.0


class FieldGeometry:
    """aXe field-dependent trace model, evaluated in IMAGE coordinates."""

    disp_axis = "y"          # released Wang2022a products disperse along +y

    def __init__(self, conf_path, x0_shift=-1.02, row_ref=-5.0,
                 disp_sign=-1, lam_min=LAM_MIN, lam_max=LAM_MAX, pad=0.0):
        self.conf_path = str(conf_path)
        self.beam = parse_axe_conf(conf_path)
        self.x0_shift = float(x0_shift)
        self.row_ref = float(row_ref)
        self.disp_sign = int(disp_sign)   # row = Y + row_ref + disp_sign * p
        self.lam_min, self.lam_max = float(lam_min), float(lam_max)
        self.pad = float(pad)

    # ------------------------------------------------------------- persist
    def save(self, path):
        Path(path).write_text(json.dumps({
            "conf_path": self.conf_path, "x0_shift": self.x0_shift,
            "row_ref": self.row_ref, "disp_sign": self.disp_sign,
            "lam_min": self.lam_min, "lam_max": self.lam_max,
            "pad": self.pad}, indent=2))

    @classmethod
    def load(cls, path, conf_path=None):
        d = json.loads(Path(path).read_text())
        if conf_path is not None:
            d["conf_path"] = str(conf_path)
        return cls(**d)

    # ------------------------------------------------- dispersion relation
    def _dldp(self, X, Y):
        a0 = eval_field_poly(self.beam.dldp[0], X, Y)
        a1 = eval_field_poly(self.beam.dldp[1], X, Y)
        return a0, a1

    def row_of_wavelength(self, X, Y, lam):
        """Image row where wavelength ``lam`` falls for source (X, Y)."""
        a0, a1 = self._dldp(X, Y)
        p = (np.asarray(lam, dtype=np.float64) - a0) / a1
        return Y + self.row_ref + self.disp_sign * p

    def wavelength_of_row(self, X, Y, row):
        a0, a1 = self._dldp(X, Y)
        p = self.disp_sign * (np.asarray(row, dtype=np.float64)
                              - Y - self.row_ref)
        return a0 + a1 * p

    def row_range(self, X, Y, lam_range=None):
        """(row_lo, row_hi) covered by [lam_min, lam_max] (or lam_range)."""
        l0, l1 = lam_range if lam_range is not None else (self.lam_min,
                                                         self.lam_max)
        r0 = self.row_of_wavelength(X, Y, l0)
        r1 = self.row_of_wavelength(X, Y, l1)
        lo, hi = (r0, r1) if r0 <= r1 else (r1, r0)
        return lo - self.pad, hi + self.pad

    # ------------------------------------------------------- trace centre
    def trace_x(self, X, Y, rows):
        """Cross-dispersion centre of the trace at the given image rows."""
        u = np.asarray(rows, dtype=np.float64) - Y
        a0 = eval_field_poly(self.beam.dydx[0], X, Y)
        a1 = eval_field_poly(self.beam.dydx[1], X, Y)
        a2 = (eval_field_poly(self.beam.dydx[2], X, Y)
              if len(self.beam.dydx) > 2 else 0.0)
        return X + a0 + self.x0_shift - a1 * u + a2 * u ** 2

    def trace_rows(self, X, Y, H, lam_range=None, d_pad=0.0):
        """Integer image rows covered by the trace (clipped to [0, H))."""
        lo, hi = self.row_range(X, Y, lam_range)
        r0 = int(max(np.floor(lo - d_pad), 0))
        r1 = int(min(np.ceil(hi + d_pad) + 1, H))
        return np.arange(r0, r1)

    # ------------------------------------------------------------- boxes
    def bbox(self, X, Y, a_image=0.0, pad_perp=2.5, min_w=16.0,
             lam_range=None, half_w=None):
        """Bounding box (x0, y0, x1, y1) of the (curved) first-order trace."""
        if half_w is None:
            half_w = max(min_w / 2.0, 1.4 * a_image + pad_perp)
        lo, hi = self.row_range(X, Y, lam_range)
        rows = np.array([lo, 0.5 * (lo + hi), hi])
        xc = self.trace_x(X, Y, rows)
        return (float(xc.min() - half_w), float(lo),
                float(xc.max() + half_w), float(hi))

    def line_positions(self, X, Y, z, rest_lines, margin=50.0):
        """[(name, lam, xl, row)] for redshifted lines inside the band."""
        out = []
        if z <= 0:
            return out
        for name, rest in rest_lines.items():
            lam = rest * (1.0 + z)
            if not (self.lam_min + margin < lam < self.lam_max - margin):
                continue
            row = float(self.row_of_wavelength(X, Y, lam))
            xl = float(self.trace_x(X, Y, np.array([row]))[0])
            out.append((name, lam, xl, row))
        return out

    # --------------------------------------------------------- rectified
    def rectified_strip(self, img, X, Y, half_w=8, lam_range=None, d_pad=0.0):
        """Trace-centred strip: rows x (2*half_w+1) columns, each row
        re-centred on the (tilted, curved) trace so that a collapse along
        axis 0 is meaningful.  Returns (rows, strip) or (rows, None) when
        the trace leaves the frame."""
        H, W = img.shape
        rows = self.trace_rows(X, Y, H, lam_range, d_pad)
        if len(rows) == 0:
            return rows, None
        xi = np.round(self.trace_x(X, Y, rows)).astype(int)
        good = (xi >= half_w) & (xi < W - half_w)
        rows, xi = rows[good], xi[good]
        if len(rows) == 0:
            return rows, None
        cols = xi[:, None] + np.arange(-half_w, half_w + 1)[None, :]
        return rows, img[rows[:, None], cols]
