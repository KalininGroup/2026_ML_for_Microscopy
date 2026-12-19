import os, sys
from pathlib import Path
TV = str(Path(__file__).resolve().parent.parent / "tv")   # tv/ sits next to this task folder
os.environ.setdefault("TEMVIEW_ROOT", TV + "/TEM-view")
sys.path.insert(0, TV + "/TEM-view-hackathon-2026/kit")
D = TV + "/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A"
import temview_kit as tk
