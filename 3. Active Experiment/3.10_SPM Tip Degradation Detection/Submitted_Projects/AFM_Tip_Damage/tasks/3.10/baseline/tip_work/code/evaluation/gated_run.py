"""Organizer-side scoring loop for a packed frame. Only committed predictions are scored."""

from contextlib import nullcontext

import numpy as np

from . import harness
from .peer import connected_detector
from .row_container import open_rows


def run_frame(path, entry, master, *, peer=None, factory=None):
    if master is not None and (not peer or factory is not None):
        raise ValueError("hidden grading requires a row-only detector peer")
    with open_rows(path, entry, master) as rows:
        ny, nx = rows.shape
        connection = (connected_detector(peer, rows.info) if peer
                      else nullcontext(factory(dict(rows.info))))
        p_deg = np.empty(ny, dtype=np.float64)
        probs = np.empty((ny, harness.N_CLASSES), dtype=np.float64)
        mean = np.empty((ny, nx), dtype=np.float32)
        with connection as detector:
            for _ in range(ny):
                y, trace, retrace = rows.next_line()
                mean[y] = (trace.astype(np.float64) + retrace) * 0.5
                p_deg[y], probs[y] = rows.submit(y, detector.step(y, trace, retrace))
            outputs = harness._checked_outputs(getattr(detector, "finalize", lambda: None)(), rows.shape)
    return {"p_deg": p_deg, "class_probs": probs, "outputs": outputs}, mean
