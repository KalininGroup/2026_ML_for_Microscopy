"""Does Villarrubia get tighter with full mode or a smaller threshold? (track T, T2; whole scan since the change)"""
import time
import numpy as np
from copilot.official import datasets
from copilot.learned import data
from copilot.learned.tipnet import pack_tip, unpack_tip
from copilot.contracts import TipParams, render_tip
from copilot.tip.villarrubia import estimate_tip
_, tips, _ = datasets._sim()
for i in (2, 4, 9):
    lab = datasets.label("tune", i)
    scan = datasets.generate(lab)
    kind = tips.CLASSES[lab["degradation_class"]]
    sched = tips.tip_schedule(kind, lab["onset_line"], **lab["tip_params"])
    line = data.choose_windows(lab)[0][0]
    seg = scan["height_trace"][lab["onset_line"]: line + 1].astype(np.float64)
    seg -= np.median(seg, axis=1, keepdims=True)
    true = render_tip(TipParams.from_auburn(sched[line]), lab["pixel_size_nm"], data.KERNEL_HALF)
    sigma = float(np.median(np.abs(np.diff(seg, axis=1)))) / 0.6745 / np.sqrt(2)
    m = true > -20
    for partial in (True, False):
        for k in (3, 1.5):
            t0 = time.perf_counter()
            v, n = estimate_tip(seg, (81, 145), thresh=k * sigma, partial=partial)
            print(f"tune_{i:05d} cls {lab['degradation_class']} partial {partial!s:5s} thresh {k} sigma: "
                  f"{time.perf_counter() - t0:5.1f} s, mean above truth {np.mean(np.maximum(v, -20)[m] - true[m]):5.2f} nm, "
                  f"below truth {(v < true - 0.5)[m].sum()} px")
