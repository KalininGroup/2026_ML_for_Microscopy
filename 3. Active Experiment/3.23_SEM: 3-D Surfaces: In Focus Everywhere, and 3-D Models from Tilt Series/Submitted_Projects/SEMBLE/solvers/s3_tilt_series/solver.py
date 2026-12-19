"""S3: a tilt series (acquisition/run_s3.py: re-centre and refocus at every view, a focus stack per view) and the
model of reconstruction/s3.py. The model comes from the focus stack of the view nearest to zero tilt; the tilted
views are recorded with their geometry for the stereo method and do not change the model yet."""
from acquisition import run_s3


class S3TiltSeries:
    name = "s3_tilt_series"
    tasks = ("S3",)
    params = dict(run_s3.DEFAULTS)

    def solve(self, ep, params):
        path = ep.workdir / "model.ply"
        progress = getattr(ep, "progress", None)
        meta = run_s3.run(ep.session, path, params, note=ep.log, progress=progress)
        ep.log("mesh", pixel_um=meta["pixel_um"], views=meta["views"], frames=len(meta["frames"]))
        return {"model_path": str(path)}


SOLVER = S3TiltSeries()
