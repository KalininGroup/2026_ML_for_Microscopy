"""Stress-test twin: synthetic repeated acquisitions with injected failures.

Extends the starter's procedural scenes (same image model, carrier, size and
Poisson counting) with the acquisition problems named in the challenge brief.
Each scene has exact truth for the *intended* measurement (the specimen state
at the first frame) and a label saying whether more frames could, in
principle, fix it. Labels are used only by the evaluator.

Faults
------
none                   stationary specimen and reference: noise-limited
fringe_drift           biprism/carrier phase drifts between frames (harmless
                       for a gauge-free difference measurement: a specificity
                       check, more frames help)
reference_jitter       each reference frame has its own small random tilt
                       (zero-mean excess scatter: more frames still help, but
                       counting statistics under-state the error)
bad_frames             1-3 frames with collapsed counts or fringe contrast
                       (more frames help if those frames are down-weighted)
specimen_drift         specimen translates steadily (averaging blurs, more
                       frames make it worse)
specimen_change        phase changes abruptly part-way (e.g. switching or beam
                       damage); more frames do not recover the first state
reference_bias         every reference carries the same extra tilt that the
                       object frames do not: a persistent bias that repeats
                       cannot reveal (expected to be undetectable)
"""

from __future__ import annotations

import numpy as np

FAULTS = (
    "none",
    "fringe_drift",
    "reference_jitter",
    "bad_frames",
    "specimen_drift",
    "specimen_change",
    "reference_bias",
)
# Whether the intended measurement can in principle be reached by averaging
# more frames of this acquisition (evaluator-only label).
FIXABLE = {
    "none": True,
    "fringe_drift": True,
    "reference_jitter": True,
    "bad_frames": True,
    "specimen_drift": False,
    "specimen_change": False,
    "reference_bias": False,
}
SIZE = 128
CARRIER = (0, 28)


def _scene_phase(rng, x, y, shift=0.0):
    amp = 0.25 + 0.15 * rng.random()
    off = rng.uniform(-0.3, 0.3)
    xs = x - shift / SIZE

    def phase(xx):
        p = amp * np.sin(2 * np.pi * xx + off)
        return p + 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * xx)

    return phase


def simulate_scene(seed, *, counts, visibility, fault="none", pairs=16):
    """Return objects, references, truth phase (state at frame 0), info dict."""
    if fault not in FAULTS:
        raise ValueError(f"Unknown fault {fault!r}")
    rng = np.random.default_rng(seed)
    y, x = np.indices((SIZE, SIZE)) / SIZE
    phase_fn = _scene_phase(rng, x, y)
    background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * CARRIER[1] * x
    truth = phase_fn(x)
    info = {"fault": fault, "fixable": FIXABLE[fault]}

    # Fault parameters are drawn once per scene.
    drift_px = rng.uniform(0.6, 1.5) * rng.choice([-1, 1])  # px per frame
    change_at = int(rng.integers(3, pairs - 3))
    change_scale = 1 + rng.uniform(0.25, 0.5) * rng.choice([-1, 1])
    jitter = 0.10  # rad across the field, sd of random reference tilt
    bias_tilt = rng.uniform(0.08, 0.15) * rng.choice([-1, 1])  # rad across field
    bad = set(rng.choice(pairs, size=int(rng.integers(1, 4)), replace=False).tolist())
    info.update(
        drift_px_per_frame=float(drift_px) if fault == "specimen_drift" else 0.0,
        change_at=change_at if fault == "specimen_change" else None,
        bad_frames=sorted(bad) if fault == "bad_frames" else [],
    )

    objects = np.empty((pairs, SIZE, SIZE), np.float32)
    references = np.empty_like(objects)
    for i in range(pairs):
        obj_phase = truth
        c_obj = counts
        v_obj = visibility
        ref_extra = 0.0
        fringe = 0.0
        if fault == "specimen_drift":
            obj_phase = phase_fn(x - drift_px * i / SIZE)
        elif fault == "specimen_change" and i >= change_at:
            obj_phase = truth * change_scale
        elif fault == "fringe_drift":
            fringe = 0.4 * i  # rad per frame, common to the whole object frame
        elif fault == "reference_jitter":
            ty, tx = rng.normal(0, jitter, size=2)
            ref_extra = tx * (x - 0.5) + ty * (y - 0.5)
        elif fault == "reference_bias":
            ref_extra = bias_tilt * (x - 0.5)
        elif fault == "bad_frames" and i in bad:
            if rng.random() < 0.5:
                c_obj = counts * 0.08
            else:
                v_obj = visibility * 0.15
        oi = c_obj * (1 + v_obj * np.cos(carrier + background + obj_phase + fringe))
        ri = counts * (1 + visibility * np.cos(carrier + background + ref_extra))
        objects[i] = rng.poisson(oi)
        references[i] = rng.poisson(ri)
    return objects, references, truth, info


def scene_plan(split, n_scenes):
    """Deterministic list of scene conditions for a split.

    Validation seeds start at 100 and test seeds at 10000, as in the starter,
    so no scene (or any of its frames) is shared between splits.
    """
    start = {"validation": 100, "test": 10000}[split]
    rng = np.random.default_rng(start)
    count_levels = (2, 5, 15, 50, 200)
    vis_levels = (0.0, 0.04, 0.1, 0.2, 0.35, 0.5)
    plan = []
    for i in range(n_scenes):
        fault = FAULTS[i % len(FAULTS)]
        plan.append(
            {
                "scene": i,
                "seed": start + i,
                "fault": fault,
                "counts": float(rng.choice(count_levels)),
                "visibility": float(rng.choice(vis_levels, p=[0.08, 0.12, 0.16, 0.2, 0.24, 0.2])),
            }
        )
    return plan


def simulate_fresh_references(seed, *, counts, visibility, fault="none", k=4):
    """k extra reference frames acquired independently (e.g. re-centred in
    vacuum after the object series). Uses its own random stream, so the
    original replay frames are unchanged. Assumption under test: an
    independent reference does NOT share a persistent bias of the original
    references; a bias common to both remains unidentifiable."""
    rng = np.random.default_rng(seed + 7_000_000)
    y, x = np.indices((SIZE, SIZE)) / SIZE
    background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * CARRIER[1] * x
    refs = np.empty((k, SIZE, SIZE), np.float32)
    for i in range(k):
        extra = 0.0
        if fault == "reference_jitter":
            ty, tx = rng.normal(0, 0.10, size=2)
            extra = tx * (x - 0.5) + ty * (y - 0.5)
        refs[i] = rng.poisson(counts * (1 + visibility * np.cos(carrier + background + extra)))
    return refs
