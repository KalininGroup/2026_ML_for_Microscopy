"""Challenge 2.5, main task, with the trained U-Net. python -m mlm3.hrtem_desc solution_unet.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nngen import generate  # noqa: E402,F401
