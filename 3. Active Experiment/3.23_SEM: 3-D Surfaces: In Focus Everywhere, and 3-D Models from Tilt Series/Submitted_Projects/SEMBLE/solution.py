"""Hand-in entry point for challenge 3.23 (GeminiSEM 3-D surfaces). S2 is classical image processing
(no learning, no weights); S3 uses a pretrained image matcher (RoMa); no language model.

    from solution import solve_s2, solve_s3
    out = solve_s2(session)            # {"image", "focus_wd_mm", "height_um"}, arrays of the task frame
    solve_s3(session, "model.ply")     # writes the 3-D model

Both use only the session and its SmartSEM calls (session.twin Get / Set / Execute / Grab / stage moves).
Each task runs one fixed solver, the same as the app (server/app/presets.json):
- S2-a, S2-b: S2 Tin Balls, solvers/s2_tin_fast (substrate from focus, balls as spheres from the aBSD sum);
- S2-c, S2-d: S2 Silk Paper, solvers/s2_cd_liza_diameterj (multidetector stack, DiameterJ-style pore floor fill);
- S3-a to S3-d: S3 3D, solvers/s3_unified (Teodora's tilt series: 28 views, RoMa matching, fused point cloud).
S3 3D uses the pretrained RoMa and DINOv2 weights (downloaded on the first run, about 1.5 GB; not trained here) and
needs torch, romatch and open3d: see requirements.txt and solvers/s3_unified/README.md.

S2 aperture rule (S2 scores 0 below 20 um), enforced here for every solver: the 20 um aperture goes in before the
solve if the current one is smaller (the twin starts at 7 um), session.twin refuses any setting below 20 um during
the solve, and the aperture is checked and restored after it (docs/decisions/0006).
"""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _Episode:
    """What a solver needs from the team's bench, without the bench: the session and a scratch folder."""

    def __init__(self, session):
        self.session = session
        self.task = session.task
        self.workdir = Path(tempfile.mkdtemp(prefix="mh3_"))

    def progress(self, *a, **k):
        pass

    def log(self, *a, **k):
        pass


def _solver(name):
    spec = importlib.util.spec_from_file_location("mh3_solver_" + name, ROOT / "solvers" / name / "solver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SOLVER


MIN_S2_APERTURE_UM = 20.0
APERTURES_UM = (20.0, 7.0, 10.0, 15.0, 30.0, 60.0, 120.0)   # DP_APERTURE index -> um (mlm3 CAL["apertures_um"])


class ApertureError(ValueError):
    """An S2 solve asked for an aperture below 20 um, or the 20 um aperture could not be set."""


class _ApertureGuard:
    """session.twin during S2: every call passes through, except a Set of DP_APERTURE or AP_APERTURESIZE below
    20 um, which is refused before it reaches the microscope."""

    def __init__(self, twin):
        object.__setattr__(self, "_twin", twin)

    def __getattr__(self, name):
        attr = getattr(self._twin, name)
        if name != "Set" or not callable(attr):
            return attr

        def guarded_set(key, value, *rest):
            um = (APERTURES_UM[int(value)] if key == "DP_APERTURE" and 0 <= int(value) < len(APERTURES_UM)
                  else float(value) * 1e6 if key == "AP_APERTURESIZE" else None)
            if um is not None and um < MIN_S2_APERTURE_UM - 1e-9:
                raise ApertureError("aperture %g um refused: S2 needs %g um or larger" % (um, MIN_S2_APERTURE_UM))
            return attr(key, value, *rest)
        return guarded_set

    def __setattr__(self, name, value):
        setattr(self._twin, name, value)


class _S2Session:
    """The session as given, with the guarded twin."""

    def __init__(self, session):
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "twin", _ApertureGuard(session.twin))

    def __getattr__(self, name):
        return getattr(self._session, name)


def _ensure_min_aperture(twin):
    """Put the 20 um aperture in if the current one is smaller or unknown, check it, raise if that fails."""
    read = lambda: float(twin.Get("AP_APERTURESIZE", 0)[1]) * 1e6  # noqa: E731
    if read() < MIN_S2_APERTURE_UM - 1e-6:
        twin.Set("DP_APERTURE", APERTURES_UM.index(MIN_S2_APERTURE_UM))
    um = read()
    if um < MIN_S2_APERTURE_UM - 1e-6:
        raise ApertureError("could not set the %g um aperture (reads %g um)" % (MIN_S2_APERTURE_UM, um))
    return um


# The solver each task runs, as in the app (server/app/presets.json): S2 Tin Balls, S2 Silk Paper, S3 3D.
S2_SOLVERS = {"S2-a": "s2_tin_fast", "S2-b": "s2_tin_fast",
              "S2-c": "s2_cd_liza_diameterj", "S2-d": "s2_cd_liza_diameterj"}
S3_SOLVER = "s3_unified"


def solve_s2(session) -> dict:
    solver = _solver(S2_SOLVERS[session.task])
    _ensure_min_aperture(session.twin)
    try:
        out = solver.solve(_Episode(_S2Session(session)), dict(solver.params))
    finally:
        _ensure_min_aperture(session.twin)
    return {"image": out["image"], "focus_wd_mm": out["focus_wd_mm"], "height_um": out["height_um"]}


def solve_s3(session, out_path):
    solver = _solver(S3_SOLVER)
    out = solver.solve(_Episode(session), dict(solver.params))
    if Path(out["model_path"]).resolve() != Path(out_path).resolve():
        shutil.copyfile(out["model_path"], out_path)
    return out_path
