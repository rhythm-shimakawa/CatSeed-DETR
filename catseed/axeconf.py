"""Parser and evaluator for aXe/aXeSIM grism configuration files.

The Wang et al. (2022a) HLSS simulation ships one aXe config per detector
(``configuration/Roman.detN.07242020.conf``).  These describe, in the aXe
frame (dispersion along +x), the first-order beam ("A"):

  XOFF_A / YOFF_A      offset from the direct-image position to the trace ref
  DYDX_A_i             trace polynomial  y(dx) = sum_i DYDX_A_i(x0,y0) * dx**i
  DISP relations       lambda(d) = sum_i DLDP_A_i(x0,y0) * d**i
  BEAMA mmin mmax      extent of the beam along dispersion (pixels, rel. ref)

Field-dependent coefficients are 2-D polynomials in the source position
(x0, y0) with aXe term ordering: 1, x, y, x^2, xy, y^2, ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


def eval_field_poly(coeffs, x, y):
    """Evaluate an aXe 2-D field polynomial at (x, y).

    ``coeffs`` has n = (k+1)(k+2)/2 entries for polynomial order k, ordered
    1, x, y, x^2, xy, y^2, x^3, x^2 y, ...
    """
    val, i = 0.0, 0
    order = 0
    # find polynomial order from coefficient count
    while (order + 1) * (order + 2) // 2 < len(coeffs):
        order += 1
    for p in range(order + 1):          # total degree p
        for j in range(p + 1):          # y-power j, x-power p-j
            if i >= len(coeffs):
                break
            val += coeffs[i] * (x ** (p - j)) * (y ** j)
            i += 1
    return val


@dataclass
class AxeBeam:
    name: str = "A"
    xoff: list = field(default_factory=lambda: [0.0])
    yoff: list = field(default_factory=lambda: [0.0])
    dydx: list = field(default_factory=list)   # list of coefficient lists
    dldp: list = field(default_factory=list)   # list of coefficient lists
    beam: tuple = (0.0, 0.0)                   # (mmin, mmax) along dispersion

    def trace_offset(self, x0, y0):
        return (eval_field_poly(self.xoff, x0, y0),
                eval_field_poly(self.yoff, x0, y0))

    def trace_y(self, x0, y0, dx):
        """Cross-dispersion coordinate of the trace at distance dx (aXe frame)."""
        return sum(eval_field_poly(c, x0, y0) * dx ** i
                   for i, c in enumerate(self.dydx))

    def wavelength(self, x0, y0, d):
        """Wavelength (Angstrom) at distance d along the trace."""
        return sum(eval_field_poly(c, x0, y0) * d ** i
                   for i, c in enumerate(self.dldp))

    def pixel_of_wavelength(self, x0, y0, lam):
        """Invert a linear dispersion relation (adequate for Roman grism)."""
        a0 = eval_field_poly(self.dldp[0], x0, y0)
        a1 = eval_field_poly(self.dldp[1], x0, y0) if len(self.dldp) > 1 else 10.8
        return (lam - a0) / a1


def parse_axe_conf(path, beam_name="A"):
    """Parse an aXe configuration file, returning an AxeBeam."""
    beam = AxeBeam(name=beam_name)
    dydx, dldp = {}, {}
    txt = Path(path).read_text(errors="replace")
    for line in txt.splitlines():
        line = line.split(";")[0].split("#")[0].strip()
        if not line:
            continue
        parts = line.split()
        key, vals = parts[0].upper(), parts[1:]
        try:
            nums = [float(v) for v in vals]
        except ValueError:
            continue
        if key == f"XOFF_{beam_name}":
            beam.xoff = nums
        elif key == f"YOFF_{beam_name}":
            beam.yoff = nums
        elif key == f"BEAM{beam_name}" and len(nums) >= 2:
            beam.beam = (nums[0], nums[1])
        else:
            m = re.match(rf"DYDX_{beam_name}_(\d+)$", key)
            if m:
                dydx[int(m.group(1))] = nums
                continue
            m = re.match(rf"DLDP_{beam_name}_(\d+)$", key)
            if m:
                dldp[int(m.group(1))] = nums
    beam.dydx = [dydx[i] for i in sorted(dydx)]
    beam.dldp = [dldp[i] for i in sorted(dldp)]
    return beam
