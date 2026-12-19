"""Main submission for track 1 (physics + network): python -m mlm3.hrtem_desc solution.py --seed 2026
Needs mlm3 and the TEM twin (EDMORE) as the challenge describes, and requirements.txt. Nothing is downloaded at run time."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src" / "unet"))
from resgen import generate  # noqa: E402,F401
