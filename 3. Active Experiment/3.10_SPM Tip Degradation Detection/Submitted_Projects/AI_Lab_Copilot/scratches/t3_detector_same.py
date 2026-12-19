"""Track T: detector.py before and after dropping FIRST_LINE and the env variables gives the same output, line by line."""
import os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from copilot.learned import detector as new
os.environ["COPILOT_TIPNET"] = str(new.CHECKPOINT)
import _old_detector as old
from copilot.official import datasets
for i in (1, 22, 603 % 600):
    lab = datasets.label("tune", i); scan = datasets.generate(lab)
    info = {"pixel_size_nm": lab["pixel_size_nm"]}
    a, b = old.LearnedTipDetector(info), new.LearnedTipDetector(info)
    n = 0
    for y in range(datasets.N):
        (p, c), (q, d) = (m.step(y, scan["height_trace"][y], scan["height_retrace"][y]) for m in (a, b))
        assert p == q and np.array_equal(c, d), (i, y)
        n += 1
    print("identical", i, n, "lines, final p_deg", p)
