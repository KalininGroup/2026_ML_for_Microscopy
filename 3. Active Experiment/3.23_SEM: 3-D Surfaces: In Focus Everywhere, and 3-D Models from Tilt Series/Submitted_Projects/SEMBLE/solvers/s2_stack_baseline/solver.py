"""S2 baseline: the focus stack of acquisition/run_s2.py with the plain sharpest-frame fusion, as a bench solver.
It stays on the plain fusion so its score stays comparable as reconstruction/s2.py improves."""
from acquisition import run_s2


class S2StackBaseline:
    name = "s2_stack_baseline"
    tasks = ("S2",)
    params = {"step_factor": 1.0, "adaptive": False}   # WD step in units of the depth of field; fixed range = the first baseline

    def solve(self, ep, params):
        result, _meta = run_s2.run(ep.session, step_factor=float(params["step_factor"]), adaptive=bool(params["adaptive"]), method="plain")
        return result


SOLVER = S2StackBaseline()
