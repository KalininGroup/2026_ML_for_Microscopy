"""Shared setup: paths, thread limits, vendored organiser package."""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ["CASCADE_HUNTERS_DATA"] = os.environ.get("DATA_DIR") or os.environ.get("CASCADE_HUNTERS_DATA") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.environ["HF_HUB_OFFLINE"] = "1"
SRC = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(SRC)  # deliverable root: cache/, predictions/, figures/, weights/
sys.path.insert(0, SRC + "/vendor"); sys.path.insert(0, SRC)
DATA = os.environ["CASCADE_HUNTERS_DATA"]
