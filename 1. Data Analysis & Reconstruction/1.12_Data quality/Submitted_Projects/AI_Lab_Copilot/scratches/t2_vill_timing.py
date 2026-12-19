"""How long does Villarrubia take on one 128 x 512 window with an 81 x 145 tip? (track T, T2 fair evaluation)"""
import time
import numpy as np
from copilot.official import datasets
from copilot.learned import data
from copilot.tip.villarrubia import estimate_tip
for name, i in (("tune", 1), ("tune", 4), ("tune", 2)):
    lab = datasets.label(name, i)
    scan = datasets.generate(lab)
    line, c0 = data.choose_windows(lab)[0]
    x = data.prepare(scan["height_trace"], scan["height_retrace"], line, c0)[0].astype(np.float64)
    onset = lab["onset_line"]
    seg0 = max(line - 127, onset) if 0 <= onset <= line else line - 127
    img = x[seg0 - (line - 127):]
    sigma = np.median(np.abs(np.diff(img, axis=1))) / 0.6745 / np.sqrt(2)
    for shape in ((41, 73), (81, 145)):
        t0 = time.perf_counter()
        tip, n = estimate_tip(img, shape, thresh=3 * sigma)
        print(f"{lab['scan_id']} class {lab['degradation_class']} px {lab['pixel_size_nm']} rows {img.shape[0]} "
              f"tip {shape}: {time.perf_counter() - t0:.2f} s, {n} refinements, sigma {sigma:.2f}")
