# CatSeed-DETR

**Catalog-Seeded DETR for detecting spectral regions in Roman WFI grism images.**

CatSeed-DETR is a two-stage detector that outputs bounding boxes and classes
for every spectral feature in a Roman Space Telescope WFI grism (slitless
spectroscopy) exposure — including **emission-line sources that are invisible
in the direct image**, which standard catalog-driven extraction pipelines
cannot recover. The name reflects the core mechanism: every source in the
direct-image catalog is *seeded* as a detection query ("cadet") whose
spectroscopic visibility the transformer audits.

> **Status: research preview (v0.1).** The model is trained and validated
> **exclusively on the Wang et al. (2022a) HLSS grism simulation**. It has
> **not** been validated on other simulation suites (e.g. Roman I-Sim /
> Roman Research Nexus products) or on real observations. An accompanying
> paper is in preparation; **if you intend to use CatSeed-DETR for a
> scientific publication, please contact the author beforehand** (see
> [Contact](#contact)).

---

## How it works

**Stage 1 — deterministic bright-trace subtraction (no ML).**
Every direct-image source above S/N = 50 gets its first-order trace modeled
(catalog-driven joint profile fit, Gauss–Seidel deblending, field-dependent
aXe trace geometry) and subtracted. Byproducts: a deblended trace-photometry
catalog and an empirical direct↔grism flux calibration.

**Stage 2 — CatSeed-DETR (ONNX).**
A DETR-style transformer runs on three co-registered channels:

| channel | content |
|---|---|
| `R` | residual image (grism − background − stage-1 model) |
| `M` | the subtracted bright-trace model (provenance/attribution map) |
| `C` | predicted traces of the *unsubtracted* faint catalog layer (5 ≤ S/N < 50) |

Each faint-layer catalog source becomes a **seed query** (anchored at its
predicted trace box, carrying its photometric priors) with a fixed 1:1
assignment — no Hungarian matching, no query starvation, no NMS among seeds.
A small pool of free queries handles everything not in the catalog:
emission-line sources without imaging counterparts (class 2) and artifacts
(class 3).

**Output classes**

| class | name | definition |
|---|---|---|
| 1 | `imaged` | spectrum visible, source detectable in the direct image |
| 2 | `line_emitter` | emission line(s) visible, **no** direct-image counterpart — the science target |
| 3 | `artifact` | ghosts, streaks, halos and other spurious features |

The final catalog is the **union of the stage-1 catalog** (bright, subtracted,
deterministically measured) **and the stage-2 detections**.

## Installation

PyTorch is **not** required — inference runs on ONNX Runtime.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # numpy scipy astropy onnxruntime (+matplotlib)
```

## Required data — read this carefully

CatSeed-DETR is **catalog-conditioned**: it does not run on a grism image
alone. For each detector (SCA) you need all of the following, on a
**common pixel grid** (the direct and grism images must be astrometrically
aligned, as in the Wang et al. products):

1. **Grism (slitless) image** — FITS, 2-D.
2. **Direct image** — FITS, same field, same pixel grid. Used for source
   detectability measurements and trace-profile widths.
3. **Source catalog (MOT format)** — whitespace-separated text with columns
   `NUMBER X_IMAGE Y_IMAGE A_IMAGE B_IMAGE THETA_IMAGE MAG SPECTEMP Z
   MODIMAGE RA DEC`. Only the first seven are essential for detection:
   positions **in pixel coordinates of the direct/grism grid**, source size
   (`A_IMAGE`, px) and magnitude. This is the catalog that seeds the model —
   its astrometry directly controls where traces are predicted, so
   sub-pixel-accurate positions matter.
4. **aXe configuration file** for the same detector — provides the
   field-dependent trace and dispersion polynomials (`DYDX_A_*`, `DLDP_A_*`).
   The five Roman detector configurations shipped with the Wang et al.
   (2022a) release are included here under `configuration/` (see
   [Acknowledgments](#acknowledgments)).

For the Wang et al. (2022a) simulation, everything can be fetched
automatically:

```bash
python scripts/download_data.py --out data --fov 0 --roll 0 --dither 0x_0y --sca 1
# per SCA: direct FITS (383 MB) + slitless FITS (383 MB) + MOT catalog
```

**Adapting to other data** (untested — see the notice above): you would need
(a) a direct-image detection catalog in the MOT column layout, (b) a trace /
dispersion solution for your grism data, and (c) verification of the
calibration constants baked into the geometry model (`x0_shift`, `row_ref`,
`disp_sign` in `catseed/fieldgeom.py`), which were measured on the Wang
et al. simulation. Stage 1 prints an isolated-source flux calibration
(`fluxcal_isolated`) that should come out near slope ≈ 1; a strongly
discrepant slope indicates a geometry mismatch.

**Note on trace solutions:** the aXe-format configuration files consumed by
this package are specific to the Wang et al. (2022a) release; newer Roman
data products and simulations generally do **not** ship aXe-format files
(different suites use their own trace-solution formats, and official
calibration reference files for WFI spectroscopy are still in development).
A configuration-free self-calibration mode — deriving the field-dependent
trace geometry directly from bright traces and emission-line positions in
the data — is planned for a future release.

## Quickstart

```bash
# 1. Stage 1: subtract bright traces, write model-input channels (~30 s/SCA)
python scripts/run_stage1.py \
    --sca-dir data/FOV0/roll_0/dither_0x_0y/SCA1 \
    --axe-conf configuration/Roman.det1.07242020.conf \
    --passes 4 --save-channels --out runs/stage1

# 2. Stage 2: CatSeed-DETR detection (ONNX Runtime, CPU is fine)
python scripts/run_detect.py \
    --onnx model/catseed_v0.1.onnx \
    --channels runs/stage1/SCA1_channels \
    --conf configuration/Roman.det1.07242020.conf \
    --out runs/detections/SCA1
```

Sanity checks after stage 1: `fluxcal_isolated` slope 1.0–1.15 with scatter
≤ 0.2 dex; residual >5σ pixel fraction ≈ 0.5%.

### Outputs

`catseed_catalog.csv` — one row **per faint-layer catalog source**
(the per-source spectroscopic *visibility catalog*, a product in itself):

| column | meaning |
|---|---|
| `NUMBER` | source ID from the input catalog |
| `X, Y, MAG, SNR, F_PRED` | catalog position, magnitude, direct-image S/N, predicted trace flux |
| `VIS_PROB` | **calibrated** probability that the source's spectrum is visible in this exposure (aggregated over tiles; on held-out validation the reliability curve is close to diagonal) |
| `x0 y0 x1 y1` | detected trace bounding box (empty if below `--vis-thr`) |

`detections_free.csv` — class-2/3 candidates found by the free queries
(`class, score, x0, y0, x1, y1`), after per-class NMS, seed de-duplication
and a frame-border exclusion cut. **Class-2 rows are candidates, not
confirmed line emitters** — at the simulated survey depth genuinely
counterpart-free emitters are rare (a few per detector at most), so treat
this list as follow-up material.

`overlay.png` — visual summary (green: visible seeded traces, cyan/red:
class 2/3 candidates).

## Model

7.9 M parameters: anisotropic-stride CNN backbone (stride 32 along the
dispersion axis, 8 across), 3-layer transformer encoder, 3-layer decoder
with catalog-seeded queries (DAB-style box anchors + photometric content
embeddings, fixed 1:1 assignment) plus 32 grid-anchored free queries with
iterative box refinement. Exported to ONNX (opset 18-compatible, dynamic
batch/seed axes); numerical parity with the PyTorch reference is ~1e-5.

Held-out validation (same simulation, fixed tile set, synthetic
injections for classes 2/3):

- seed visibility: AUC 0.988, reliability curve ≈ diagonal (calibrated)
- class 2 (injected, aperture S/N 4–40): recall 0.89 overall;
  0.72 / 0.85 / 0.97 for S/N <10 / 10–20 / >20
- class 3 (injected artifacts): recall 0.99

## Known limitations

- **Simulation-trained only.** All training and validation used Wang et al.
  (2022a) HLSS products (grism 301 s, direct 141 s, 1.00–1.93 µm,
  dispersion along +y). Transfer to Roman Research Nexus / I-Sim products
  or to real WFI data is **unverified**; the field-dependent geometry
  constants are simulation-specific and must be re-calibrated for other
  trace solutions.
- The training simulation contains **no 0th/2nd order images and no cosmic
  rays**; class-3 training relies on synthetic artifact injection.
  Real-data artifact behavior is therefore unconstrained.
- Class-2 completeness quoted above is measured on **synthetic injections**;
  the class-2 rows on real frames are unvetted candidates.
- Detections within 12 px of the frame border are discarded by default
  (truncated-context false positives).
- Seed visibility is judged per 512-px tile and aggregated; sources whose
  visible flux lies mostly outside a given tile are recovered through the
  multi-tile aggregation, not within single tiles.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

This model was trained on the **Roman HLSS grism simulation products of
Wang et al. (2022a)**, publicly distributed by IPAC/IRSA:
Wang, Y., et al. 2022, ApJ, 928, 1, DOI
[10.26131/IRSA548](https://www.ipac.caltech.edu/doi/irsa/10.26131/IRSA548)
(data: <https://irsa.ipac.caltech.edu/data/theory/Roman/Wang2022a/>).
The aXe configuration files under `configuration/` originate from that
release and are redistributed here unchanged for reproducibility.
Please cite Wang et al. (2022a) and the IRSA DOI in any work that uses
this model or data derived from it.

The Nancy Grace Roman Space Telescope is a NASA observatory; this software
is an independent research tool and is not affiliated with or endorsed by
NASA or the Roman project.

## Citation

A methods paper is in preparation. Until it is published, please cite this
repository (see `CITATION.cff`) and contact the author before scientific
use.

## Contact

Rhythm Shimakawa — <rhythm.shimakawa@gmail.com>
