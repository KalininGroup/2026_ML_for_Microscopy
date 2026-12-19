"""S2: the focus stack of acquisition/run_s2.py, reconstructed by reconstruction/s2.py (Petar's method: band-pass focus
energy, sub-frame Gaussian peak fit, edge-aware smoothing of the height map). Compare with s2_stack_baseline, which
keeps the plain sharpest-frame fusion."""
from acquisition import run_s2
from reconstruction import s2


class S2SubframeFit:
    name = "s2_subframe_fit"
    tasks = ("S2",)
    params = {"step_factor": 0.5, "adaptive": True, "petar_stack": True, **{k: v for k, v in s2.PARAMS.items() if isinstance(v, (int, float))}}

    def solve(self, ep, params):
        rec = {k: params[k] for k in s2.PARAMS if k in params}
        result, _meta = run_s2.run(ep.session, step_factor=float(params["step_factor"]), adaptive=bool(params["adaptive"]), petar_stack=bool(params["petar_stack"]), params=rec)
        return result


SOLVER = S2SubframeFit()
