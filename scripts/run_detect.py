#!/usr/bin/env python3
"""CatSeed-DETR detection on one SCA (ONNX Runtime, no PyTorch).

  python scripts/run_detect.py \
      --onnx model/catseed_v0.1.onnx \
      --channels runs/stage1/SCA1_channels \
      --conf configuration/Roman.det1.07242020.conf \
      --out runs/detections/SCA1
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catseed.infer import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--channels", required=True,
                    help="one <SCA>_channels directory from run_stage1")
    ap.add_argument("--conf", required=True,
                    help="aXe .conf of the SAME detector (SCA)")
    ap.add_argument("--out", default="runs/detections")
    ap.add_argument("--vis-thr", type=float, default=0.5)
    ap.add_argument("--score-free", type=float, default=0.5)
    ap.add_argument("--no-overlay", action="store_true")
    args = ap.parse_args()
    stats = run(args.onnx, args.channels, args.conf, args.out,
                vis_thr=args.vis_thr, score_free=args.score_free,
                make_overlay=not args.no_overlay)
    print(stats)


if __name__ == "__main__":
    main()
