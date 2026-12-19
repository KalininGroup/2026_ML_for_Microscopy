"""Team starter detector for Challenge 3.10 (SPM tip degradation).

This is a deliberately simple, working template, not a strong model.
Copy it, rename the class, and improve one idea at a time.

How it works
------------
1. Per line, compute a few numbers ("features") that should change when the
   tip degrades:
     - mismatch:  robust spread of (trace - retrace). A damaged or dirty tip
                  often makes the forward and backward passes disagree more.
     - roughness: high-frequency energy of the line (after removing its tilt).
                  A blunt tip smooths sharp features, so this tends to drop;
                  a double tip or debris can add ghost structure.
2. The first REF_LINES lines are always clean (onset is never before line
   103), so they define "normal" for this scan: a mean and spread per feature.
3. Each new line becomes a z-score ("how unusual is this line?"), and a CUSUM
   accumulates evidence: S = max(0, S + |z| - DRIFT). Isolated noisy lines
   decay away; a sustained change keeps S growing.
4. p_deg = 1 - exp(-S / SCALE). The official `score.py calibrate` step then
   picks the threshold tau on p_deg for you.

Rules the harness enforces: step() is called for y = 0, 1, ..., N-1 in order,
must only use lines it has already seen, must be deterministic, and must
return (p_deg in [0, 1], five class probabilities summing to 1).
"""

import numpy as np

N_CLASSES = 5          # 0 clean, 1 blunting, 2 fracture, 3 double tip, 4 debris
REF_LINES = 96         # lines used to learn "normal" (onset is always >= 103)
DRIFT = 3.0            # CUSUM slack: z-scores below this add no evidence
SCALE = 20.0           # converts accumulated evidence S into a probability


def line_features(row_trace, row_retrace):
    """Return a small vector of numbers describing one scan line."""
    t = np.asarray(row_trace, dtype=np.float64)
    r = np.asarray(row_retrace, dtype=np.float64)
    good = np.isfinite(t) & np.isfinite(r)
    if good.sum() < 16:
        return None
    t, r = t[good], r[good]

    # Trace/retrace mismatch, robust to outliers (median absolute deviation).
    d = t - r
    mismatch = np.median(np.abs(d - np.median(d)))

    # Remove the line's tilt, then measure fine-scale structure.
    line = np.minimum(t, r)
    x = np.arange(line.size)
    line = line - np.polyval(np.polyfit(x, line, 1), x)
    roughness = np.mean(np.abs(np.diff(line, n=2)))

    return np.log(np.array([mismatch, roughness]) + 1e-6)


class MyDetector:
    def __init__(self, scan_info):
        # scan_info has pixel_size_nm, n_lines, n_columns, sample_category ...
        # but never the labels.
        self.pixel_size_nm = float(scan_info.get("pixel_size_nm", 1.0))
        self.reference = []     # features of the clean reference lines
        self.mean = None
        self.std = None
        self.cusum = 0.0

    def step(self, y, row_trace, row_retrace):
        f = line_features(row_trace, row_retrace)

        if f is not None:
            if self.mean is None:
                # Still learning what "normal" looks like for this scan.
                self.reference.append(f)
                if len(self.reference) >= REF_LINES:
                    ref = np.array(self.reference)
                    self.mean = ref.mean(axis=0)
                    self.std = ref.std(axis=0) + 1e-6
            else:
                z = np.abs((f - self.mean) / self.std).max()
                self.cusum = max(0.0, self.cusum + z - DRIFT)

        p_deg = float(1.0 - np.exp(-self.cusum / SCALE))

        # Placeholder classifier: "clean" with prob 1 - p_deg, the rest split
        # evenly over the four degradation types. Replace this later.
        class_probs = np.full(N_CLASSES, p_deg / (N_CLASSES - 1))
        class_probs[0] = 1.0 - p_deg
        return p_deg, class_probs

    def finalize(self):
        # Optional: return {"tip_radius_per_line": ..., "surface": ...}.
        # Returning nothing means the scorer uses the nominal radius and the
        # mean of trace and retrace.
        return None
