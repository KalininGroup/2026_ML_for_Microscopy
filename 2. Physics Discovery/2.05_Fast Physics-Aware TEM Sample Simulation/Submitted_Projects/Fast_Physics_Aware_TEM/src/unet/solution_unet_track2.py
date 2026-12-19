"""Challenge 2.5, second track (option B), with the trained U-Net. python -m mlm3.hrtem solution_unet_track2.py --backend harness"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nngen  # noqa: E402
import hkframe  # noqa: E402


def enhance(image, meta):
    d = hkframe.description(meta["sample"], meta["x_nm"], meta["y_nm"], meta["defocus_nm"], meta["target_n"], meta["target_px_nm"],
                            meta["kv"], meta["cs_mm"])
    return nngen.generate(d, whole=True)
