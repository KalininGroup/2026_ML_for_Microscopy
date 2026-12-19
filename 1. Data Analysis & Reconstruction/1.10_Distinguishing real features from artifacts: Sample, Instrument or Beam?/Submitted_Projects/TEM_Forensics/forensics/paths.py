"""All locations in one place. Override with environment variables."""
import os, gzip
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
KIT_REPO = Path(os.environ.get("KIT_REPO", ROOT / "external" / "TEM-view-hackathon-2026"))
DATA = KIT_REPO / "challenges" / "05-sample-instrument-beam" / "data"
TEMVIEW_KIT = KIT_REPO / "kit"
TWIN = Path(os.environ.get("TWIN_DIR", ROOT / "data" / "twin"))          # generated series + metadata
FEAT = Path(os.environ.get("FEAT_DIR", ROOT / "data" / "features"))      # evidence vectors
OUT = Path(os.environ.get("OUT_DIR", ROOT / "outputs"))
FIG = ROOT / "figures"
STATS = Path(__file__).with_name("real_input_stats.json")

def jsonl(path):
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        return [l for l in f if l.strip()]
