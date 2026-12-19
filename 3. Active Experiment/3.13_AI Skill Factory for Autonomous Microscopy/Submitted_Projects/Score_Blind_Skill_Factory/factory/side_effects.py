"""Side-effect check: did the skill make adjustments nobody asked for worse? Compares ground truth before and after.

The grader looks at only one quantity per task. Here we look at every quantity in the twin's ground truth (metrics)
that describes a misalignment of the instrument, and list the ones the skill made worse.

    problems = side_effects.check("tem_autofocus", runs)     # runs: the lines of runs.jsonl written by bench
"""

# Quantities that describe a misalignment (closer to 0 is better), and the smallest change counted as worse
TOLERANCE = {
    "beamShift": 0.005,
    "c2Aperture": 0.005,
    "c2Stig": 0.005,
    "gunTilt": 0.005,            # gun tilt also drifts a little with time
    "gunShift": 0.005,
    "eucentricZ_um": 0.1,
    "rotationCentre_mrad": 0.05,
    "projector": 0.005,
    "objStig_nm": 0.5,
    "defocus_nm": 20,
    "pivotX": 0.005,
    "pivotY": 0.005,
    "comaFree_mrad": 0.05,
    "diffStig": 0.005,
    "voltageCentre_mrad": 0.05,
    "threefoldAstig_nm": 5,
    "objApertureOffset_mrad": 0.05,
    "stageTilt_deg": 0.1,        # the stage tilt must be back at 0 (a real stage is accurate to about 0.1°;
                                 # the overnight eucentric versions all left 0.05-0.08°)
}

# Quantities a task may change (the goal of the task itself, or quantities physically tied to it)
ALLOWED = {
    "tem_autofocus": {"defocus_nm"},
    "eucentric_height": {"eucentricZ_um", "defocus_nm"},    # changing the specimen height also changes the focus
    "center_c2_aperture": {"c2Aperture"},
    "find_particles": set(),
    "raster_count": set(),
}


def size(value):
    """Magnitude of a quantity. For a tuple such as the stage tilt, the largest component."""
    if isinstance(value, (list, tuple)):
        return max(abs(v) for v in value)
    return abs(value)


def check(task, runs):
    """Return the quantities that got worse as "seed N: quantity before -> after" (empty means no side effects)."""
    problems = []

    for run in runs:
        before, after = run.get("before", {}), run.get("after", {})

        for key, tolerance in TOLERANCE.items():
            if key in ALLOWED[task] or before.get(key) is None or after.get(key) is None:
                continue

            if size(after[key]) > size(before[key]) + tolerance:
                problems.append(f"seed {run['seed']}: {key} {size(before[key]):.3g} -> {size(after[key]):.3g}")

    return problems
