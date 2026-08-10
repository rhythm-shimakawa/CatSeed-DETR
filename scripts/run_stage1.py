#!/usr/bin/env python3
"""Stage 1: bright-trace subtraction + R/M/C channel generation.

Thin CLI around catseed.stage1 (see that module for all options).
Typical use, one SCA:

  python scripts/run_stage1.py \
      --sca-dir data/FOV0/roll_0/dither_0x_0y/SCA1 \
      --axe-conf configuration/Roman.det1.07242020.conf \
      --passes 4 --save-channels --out runs/stage1
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catseed.stage1 import main

if __name__ == "__main__":
    main()
