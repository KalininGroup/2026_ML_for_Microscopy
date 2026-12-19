import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent          # the folder that holds this task folder and ext/
os.environ.setdefault("EDMORE", str(ROOT / "ext" / "EDMORE"))
sys.path.insert(0, str(ROOT / "ext" / "MLM3_Challenges"))
import warnings; warnings.filterwarnings("ignore")
