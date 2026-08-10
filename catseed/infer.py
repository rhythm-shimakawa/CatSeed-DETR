"""CatSeed-DETR inference with ONNX Runtime (no PyTorch required).

Runs the exported network over one SCA's stage-1 channel cache with a
sliding window, aggregates per-seed visibility across tiles, and applies
per-class NMS + seed de-duplication to the free detections.

Inputs (produced by ``catseed.stage1`` / ``scripts/run_stage1.py``):
  <channels>/R.fits, M.fits, C.fits    residual / model / predicted layers
  <channels>/meta.json                 sigma_g, med_r, c_gain, calibration
  <channels>/c_layer.csv               seed catalog (NUMBER, X, Y, MAG,
                                       SNR, SIGMA_X, F_PRED)
plus the aXe configuration file of the same detector (trace geometry).

Outputs:
  catseed_catalog.csv    per-source visibility probability + box
  detections_free.csv    class-2/3 candidates
  overlay.png            visual summary (optional, needs matplotlib)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .boxes import box_iou, cxcywh_to_xyxy, nms
from .fieldgeom import FieldGeometry


def read_fits_image(path):
    from astropy.io import fits
    with fits.open(path, memmap=True) as hdul:
        for hdu in hdul:
            if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
                return np.asarray(hdu.data, dtype=np.float32)
    raise ValueError(f"no 2-D image found in {path}")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def seeds_from_clayer(clayer, geom):
    """One seed per catalog source: predicted trace bbox (frame coords)
    plus the photometric prior feature vector the network was trained on."""
    out = []
    for num, r in clayer.items():
        X, Y = float(r["X"]), float(r["Y"])
        sig = float(r["SIGMA_X"])
        fp = float(r["F_PRED"])
        bb = geom.bbox(X, Y, half_w=max(8.0, 3.0 * sig))
        out.append({
            "number": num, "bbox": bb, "x": X, "y": Y,
            "feat": np.array([np.log10(max(fp, 1e-3)) / 3.0,
                              sig / 3.0,
                              (float(r["MAG"]) - 23.0) / 3.0,
                              np.log10(max(float(r["SNR"]), 1.0)) / 2.0],
                             np.float32)})
    return out


def load_geometry(conf_path, meta):
    geom = FieldGeometry(conf_path)
    gk = meta.get("geometry") or {}
    for key in ("x0_shift", "row_ref", "disp_sign"):
        if gk.get(key) is not None:
            setattr(geom, key,
                    gk[key] if key != "disp_sign" else int(gk[key]))
    return geom


def run(onnx_path, channels_dir, conf_path, out_dir, tile=512, overlap=128,
        vis_thr=0.5, score_free=0.5, edge_margin=12, providers=None,
        make_overlay=True):
    """``edge_margin``: free detections whose box touches the frame border
    within this many pixels are dropped — the network sees truncated
    context there and produces spurious compact candidates (a standard
    border-exclusion cut)."""
    import onnxruntime as ort
    ch = Path(channels_dir)
    meta = json.loads((ch / "meta.json").read_text())
    sg = meta["sigma_g"]
    R = read_fits_image(ch / "R.fits") - meta.get("med_r", 0.0)
    M = read_fits_image(ch / "M.fits")
    C = read_fits_image(ch / "C.fits") * meta.get("c_gain", 30.0)
    k = 3.0 * sg
    img = np.stack([np.arcsinh(R / k), np.arcsinh(M / k),
                    np.arcsinh(C / k)]).astype(np.float32)
    H, W = R.shape

    geom = load_geometry(conf_path, meta)
    clayer = {int(float(r["NUMBER"])): r
              for r in read_csv(ch / "c_layer.csv")}
    seeds = seeds_from_clayer(clayer, geom)

    sess = ort.InferenceSession(
        str(onnx_path), providers=providers or ["CPUExecutionProvider"])

    step = tile - overlap
    starts = sorted({min(s, H - tile) for s in range(0, H, step)})
    agg = {s["number"]: {"probs": [], "boxes": []} for s in seeds}
    free_boxes, free_cls, free_scores = [], [], []

    for y0 in starts:
        for x0 in starts:
            sel, anch, feats = [], [], []
            for s in seeds:
                bb = s["bbox"]
                ox0, oy0 = max(bb[0], x0), max(bb[1], y0)
                ox1 = min(bb[2], x0 + tile)
                oy1 = min(bb[3], y0 + tile)
                if ox1 - ox0 < 2 or oy1 - oy0 < 16:
                    continue
                sel.append(s)
                anch.append(((ox0 + ox1) / 2 - x0, (oy0 + oy1) / 2 - y0,
                             ox1 - ox0, oy1 - oy0))
            if not sel:
                continue
            feats = np.stack([s["feat"] for s in sel])[None]
            a = (np.asarray(anch, np.float32) / tile)[None]
            m = np.ones((1, len(sel)), bool)
            x = img[:, y0:y0 + tile, x0:x0 + tile][None]
            vis_l, sb, fl, fb = sess.run(
                None, {"x": np.ascontiguousarray(x), "seed_anchors": a,
                       "seed_feats": feats.astype(np.float32),
                       "seed_mask": m})
            vis = 1.0 / (1.0 + np.exp(-vis_l[0]))
            sbx = cxcywh_to_xyxy(sb[0]) * tile
            for i, s in enumerate(sel):
                agg[s["number"]]["probs"].append(float(vis[i]))
                agg[s["number"]]["boxes"].append(
                    (sbx[i, 0] + x0, sbx[i, 1] + y0,
                     sbx[i, 2] + x0, sbx[i, 3] + y0))
            e = np.exp(fl[0] - fl[0].max(axis=-1, keepdims=True))
            prob = e / e.sum(axis=-1, keepdims=True)
            sc = prob[:, 1:].max(-1)
            cl = prob[:, 1:].argmax(-1) + 1
            fbx = cxcywh_to_xyxy(fb[0]) * tile
            for i in np.nonzero(sc > score_free)[0]:
                free_boxes.append((fbx[i, 0] + x0, fbx[i, 1] + y0,
                                   fbx[i, 2] + x0, fbx[i, 3] + y0))
                free_cls.append(int(cl[i]))
                free_scores.append(float(sc[i]))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---- seed aggregation: max prob over tiles; box = union of confident
    seed_rows, seed_boxes_vis = [], []
    for s in seeds:
        num = s["number"]
        probs = agg[num]["probs"]
        p = max(probs) if probs else 0.0
        box = None
        if probs and p >= vis_thr:
            bs = [b for q, b in zip(probs, agg[num]["boxes"])
                  if q >= 0.6 * p]
            box = (min(b[0] for b in bs), min(b[1] for b in bs),
                   max(b[2] for b in bs), max(b[3] for b in bs))
            seed_boxes_vis.append(box)
        r = clayer[num]
        seed_rows.append(
            [num, r["X"], r["Y"], r["MAG"], r["SNR"], r["F_PRED"],
             f"{p:.4f}"] + ([f"{v:.1f}" for v in box] if box else
                            ["", "", "", ""]))
    with open(out / "catseed_catalog.csv", "w") as f:
        f.write("NUMBER,X,Y,MAG,SNR,F_PRED,VIS_PROB,x0,y0,x1,y1\n")
        for r in seed_rows:
            f.write(",".join(str(v) for v in r) + "\n")

    # ---- free detections: per-class NMS, then de-dup against seed boxes
    kept = []
    fb_ = np.asarray(free_boxes, np.float32).reshape(-1, 4)
    fc_ = np.asarray(free_cls)
    fs_ = np.asarray(free_scores, np.float32)
    sv = np.asarray(seed_boxes_vis, np.float32).reshape(-1, 4)
    for c in (1, 2, 3):
        m_ = fc_ == c
        if not m_.any():
            continue
        for i in nms(fb_[m_], fs_[m_], 0.5):
            b = fb_[m_][i]
            if (b[0] < edge_margin or b[1] < edge_margin
                    or b[2] > W - edge_margin or b[3] > H - edge_margin):
                continue                     # frame-border exclusion
            if len(sv) and float(box_iou(b[None], sv).max()) > 0.8:
                continue
            kept.append((c, float(fs_[m_][i]), *b.tolist()))
    with open(out / "detections_free.csv", "w") as f:
        f.write("class,score,x0,y0,x1,y1\n")
        for r in kept:
            f.write(",".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                             for v in r) + "\n")

    if make_overlay:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            fig, ax = plt.subplots(figsize=(14, 14))
            ax.imshow(img[0], origin="lower", cmap="gray_r",
                      vmin=-0.5, vmax=3.0)
            for b in seed_boxes_vis:
                ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0],
                                       b[3] - b[1], fill=False,
                                       edgecolor="lime", lw=0.4))
            for c, s_, x0_, y0_, x1_, y1_ in kept:
                col = {1: "yellow", 2: "cyan", 3: "red"}[c]
                ax.add_patch(Rectangle((x0_, y0_), x1_ - x0_, y1_ - y0_,
                                       fill=False, edgecolor=col, lw=0.8))
            ax.set_xticks([]); ax.set_yticks([])
            fig.savefig(out / "overlay.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
        except Exception as e:            # matplotlib is optional
            print(f"overlay skipped: {e}")

    return {"n_seeds": len(seeds), "n_visible": len(seed_boxes_vis),
            "n_free": len(kept),
            "n_free_c2": sum(1 for r in kept if r[0] == 2),
            "n_free_c3": sum(1 for r in kept if r[0] == 3)}
