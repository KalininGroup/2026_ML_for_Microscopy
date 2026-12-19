"""Use a pair of focus images at each magnification for the S1 tasks."""

from sem_s1.solvers import analytical_rose


def focus_plan(task):
    """Offsets in micrometres, pixel sizes in metres."""
    return {
        "coarse": (-6.0, 6.0),
        "fine": (-0.6, 0.6),
        "px_fine": 2e-9 if task == "S1-a" else 4e-9,
    }


def solve(twin, task):
    return analytical_rose.solve(twin, task, plan=focus_plan(task))
