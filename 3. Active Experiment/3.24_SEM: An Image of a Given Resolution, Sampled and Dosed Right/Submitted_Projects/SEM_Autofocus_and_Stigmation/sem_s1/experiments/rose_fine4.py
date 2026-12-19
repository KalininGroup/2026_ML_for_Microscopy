"""Use coarser sampling for the S1-b focus stack only, keeping final sampling unchanged."""

from sem_s1.solvers import analytical_rose


def solve(twin, task):
    plan = {"px_fine": 4e-9} if task == "S1-b" else None
    return analytical_rose.solve(twin, task, plan=plan)
