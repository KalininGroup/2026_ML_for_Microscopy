"""Track T: the clean twin of a double-tip scan = same label with degradation_class 0 (same seeds, same noise)?"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot.official import datasets
from copilot.official.sparse import SPARSE_KINDS

_, t, _ = datasets._sim()
print("analytic kinds:", t and __import__("simulator.surfaces", fromlist=["x"]).SURFACE_KINDS, "| sparse kinds:", SPARSE_KINDS)
for name, i in (("tune", 8), ("tune_sparse", 3)):
    lab = datasets.label(name, i); on = lab["onset_line"]
    a = datasets.generate(lab); b = datasets.generate(dict(lab, degradation_class=0, onset_line=-1))
    sd = t.tip_schedule(t.CLASSES[3], on, **lab["tip_params"]); sc = t.tip_schedule("clean", -1)
    print(name, i, lab["sample_category"], "onset", on, "| pre-onset identical:", np.array_equal(a["height_trace"][:on], b["height_trace"][:on]),
          "| post max diff", float((a["height_trace"][on:] - b["height_trace"][on:]).max()),
          "| main apex same:", (sd[on + 5].radius_nm, sd[on + 5].half_angle_deg) == (sc[on + 5].radius_nm, sc[on + 5].half_angle_deg),
          "| min diff (should be >= 0):", float((a["height_trace"] - b["height_trace"]).min()))
