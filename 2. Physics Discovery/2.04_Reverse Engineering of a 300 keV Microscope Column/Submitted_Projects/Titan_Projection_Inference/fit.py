"""Infer the hidden column parameters from the measured observables.

Two complications shape this module.

*Measurement bias.*  ``measure.py`` does not return the forward model's
``observables()``: the period it reads is an average over the three grating
periods that fit in the illuminated disc, and the centroid is an image centroid
rather than the chief ray.  The difference is a setting-dependent bias of up to
a few percent in log M.  ``calibrate.py`` measures it by pushing a simulated
image of the public model through the same ``measure.py`` code, so the fit works
with

    target = measured_raw - simulated(guess) + model(guess)

where the measurement operator cancels to first order.  Only the public forward
model and our own images are used: no hidden truth.

*Non-linearity.*  log M moves by several units between the nominal column and
the as-built one and the one-at-a-time effects do not add up, so the problem is
solved with a bounded non-linear least squares.  The prior of the challenge
truncates every parameter at 2.5 sigma, which is used as the search box.

Example:

    source activate.sh
    python fit.py --run outputs/run_L1_seed3 --output outputs/fit_L1_seed3.json
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from mlm3.column_oracle.identifiability import NominalModel, STEP
from mlm3.column_oracle.score import prior_sigma

import calibrate

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SCHEMA_VERSION = 1
N_SIGMA_PRIOR = 2.5           # the challenge truncates the prior at 2.5 sigma

# The observables come in two sets.  ``core`` is the three that the analytic
# model and the measurement operator agree on well enough for the *model*
# iteration to start from the nominal column; ``full`` adds the two that cost
# nothing extra (they come out of the same 37 images) and that separate the
# two minima of the problem.
#
# The 1-sigma uncertainties are the ones measure.py actually achieves,
# validated by comparing a real image with a simulation of the same setting:
# log M 1e-3, beam position 0.6 um.  For ``log_envelope_radius`` and
# ``angle_deg`` the sigma carries the part of the model/extractor
# disagreement the debiasing cannot cancel (3.1e-3 in log radius, 0.065 deg
# in angle), not just the photon noise.
OBSERVABLE_SETS = {
    "core": {
        "names": ("beam_cam_x", "beam_cam_y", "log_magnification"),
        "sigma": (0.6e-6, 0.6e-6, 1.0e-3),
    },
    "full": {
        "names": ("beam_cam_x", "beam_cam_y", "log_magnification",
                  "log_envelope_radius", "angle_deg"),
        "sigma": (0.6e-6, 0.6e-6, 1.0e-3, 3.2e-3, 0.08),
    },
}
# Where each observable lives in the public model's ``observables()``.
MODEL_INDEX = {"beam_cam_x": 4, "beam_cam_y": 5, "log_magnification": 9,
               "log_envelope_radius": 8, "angle_deg": 10}
# Quality flags are recorded in the observables document and stay useful as a
# diagnostic, but they no longer delete entries here.  Deleting them was tried
# and measured: it removed all three observables of the single setting that
# excites ``projector_lens_2`` and cost the model stage a factor of 18
# (6.896.260 -> 380.156 on iteration 0), because the simulated flags are
# produced by calibrating at the current guess, so the mask became a function
# of theta.  See docs/INFORME_ANALISIS_Y_HALLAZGOS.md section 5.5.
# The model reports the grating rotation in radians, measure.py in degrees.
MODEL_SCALE = {"angle_deg": 180.0 / math.pi}


def set_observables(which: str) -> None:
    """Select the active observable set (``core`` or ``full``)."""
    global OBSERVABLES, SIGMA
    if which not in OBSERVABLE_SETS:
        raise ValueError(f"unknown observable set {which!r}")
    OBSERVABLES = OBSERVABLE_SETS[which]["names"]
    SIGMA = OBSERVABLE_SETS[which]["sigma"]


set_observables("full")


# ------------------------------------------------------------------- model side


def model_vector(model: NominalModel, commands: list[dict],
                 ht: list[float]) -> np.ndarray:
    """The forward model's observables used by the fit, shape (settings, obs)."""
    cols = [MODEL_INDEX[o] for o in OBSERVABLES]
    scales = np.array([MODEL_SCALE.get(o, 1.0) for o in OBSERVABLES])
    out = np.empty((len(commands), len(cols)))
    for i, c in enumerate(commands):
        calibrate.apply_commands(model, c)
        model.specimen_in = True
        model.ht_offset_V = float(ht[i])
        y, _ = model.observables()
        out[i] = np.asarray(y)[cols] * scales
    return out


def parameter_names(model: NominalModel) -> list[tuple[str, str]]:
    return sorted((n, k) for n, keys in model.hidden_parameters().items() for k in keys)


def prior_box(model: NominalModel, names: list[tuple[str, str]]):
    nom = np.array([float(model.base[p]) for p in names])
    sig = np.array([float(prior_sigma(k, model.public_nominal[n])) for n, k in names])
    return nom, sig, nom - N_SIGMA_PRIOR * sig, nom + N_SIGMA_PRIOR * sig


# ------------------------------------------------------------------ measurement


def _fill_row(out: np.ndarray, i: int, source: dict, envelope_key: str) -> None:
    """Copy one setting's observables into row ``i`` of the measurement matrix.

    The columns follow the active observable set (``fit.OBSERVABLES``), so the
    same code serves the three-observable and the five-observable fits.
    """
    for j, name in enumerate(OBSERVABLES):
        if name in ("beam_cam_x", "beam_cam_y"):
            beam = source.get("beam_cam_m")
            if beam:
                out[i, j] = beam[0 if name == "beam_cam_x" else 1]
        elif name == "log_magnification":
            if source.get("log_magnification") is not None:
                out[i, j] = source["log_magnification"]
        elif name == "log_envelope_radius":
            radius = source.get(envelope_key)
            if radius:
                out[i, j] = math.log(float(radius))
        elif name == "angle_deg":
            if source.get("angle_deg") is not None:
                out[i, j] = source["angle_deg"]


def measured_vector(observables: dict) -> np.ndarray:
    """Raw measurements, shape (settings, obs); NaN where not measurable."""
    out = np.full((len(observables["shots"]), len(OBSERVABLES)), np.nan)
    for i, s in enumerate(observables["shots"]):
        _fill_row(out, i, s, "beam_radius_m")
    return out


def measured_angle_reference(observables: dict) -> float | None:
    """Absolute angle of the first valid real lattice shot."""
    for shot in observables.get("shots", []):
        angle = shot.get("angle_deg")
        if angle is not None:
            return float(angle)
    return None


def observable_extraction_mode(observables: dict) -> str:
    """Return the extraction mode, inferring it for legacy documents."""
    mode = observables.get("extraction_mode")
    if mode:
        return str(mode)
    variants = {
        int(shot.get("quality", {}).get("n_variants", 0))
        for shot in observables.get("shots", [])
        if shot.get("quality", {}).get("n_variants") is not None
    }
    variants.discard(0)
    if variants == {1}:
        return "fast_single"
    if variants and max(variants) > 1:
        return "ensemble_12"
    return "unknown"


def validate_observable_document(observables: dict,
                                expected: str = "fast_single") -> str:
    """Require the real observables to come from the expected operator.

    ``expected`` is the extraction mode the observables document is allowed to
    use.  It is *not* forced to equal the mode the calibration runs in: on
    practice seed 3 the mismatched pair (12-variant document, fast
    calibration) gives a markedly better accuracy than the matched one, so
    the two modes are set independently and both are recorded in the output.
    """
    mode = observable_extraction_mode(observables)
    if mode != expected:
        raise ValueError(
            "the observables document uses extraction mode "
            f"{mode!r}, but {expected!r} was expected; remeasure the run"
        )
    return mode
    return mode


def simulated_vector(calibration: dict, shot_ids: list[str], shape: tuple[int, int]) -> np.ndarray:
    """Calibrated simulations reshaped to the measurement matrix (NaN if absent)."""
    out = np.full(shape, np.nan)
    for i, sid in enumerate(shot_ids):
        s = next((x for x in calibration["settings"] if x["shot_id"] == sid), None)
        if s is None:
            continue
        _fill_row(out, i, s.get("simulated") or {}, "envelope_radius_m")
    return out


def build_target(raw: np.ndarray, sim: np.ndarray | None, y_hat: np.ndarray):
    """target = raw - sim + model, and the mask of entries the fit may use.

    The mask is per entry, not per setting: where the simulation is missing the
    debiasing cannot be applied, and using the raw number instead would feed the
    extractor's own bias (34 sigma in log M) straight into the residual.
    """
    if sim is None:
        return raw.copy(), np.isfinite(raw)
    valid = np.isfinite(sim) & np.isfinite(raw)
    target = np.where(valid, raw - sim + y_hat, np.nan)
    return target, np.isfinite(target)


# ------------------------------------------------------- parallel model worker
#
# The Jacobian of the model has one column per parameter and the columns do
# not depend on each other, so they can be evaluated in parallel: the whole
# Jacobian costs 36 model evaluations (7.7 s in series), and with a pool of
# workers it costs about one second.  That is the difference between a model
# iteration of 17 minutes and one of a couple of minutes, and the model
# iteration is done ~100 times inside each outer iteration.

_WORKER: dict[str, Any] = {}


def _init_model_worker(state: dict[str, Any]) -> None:
    _WORKER.update(state)


def _model_residual_worker(payload: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Weighted residual of the model at one point (one Jacobian column)."""
    u, tgt = payload
    names = _WORKER["names"]
    nom = _WORKER["nom"]
    sig = _WORKER["sig"]
    model = _WORKER.get("model")
    if model is None:
        model = NominalModel(_WORKER["level"])
        _WORKER["model"] = model
    model.set_params({p: float(v) for p, v in zip(names, nom + u * sig)})
    y = model_vector(model, _WORKER["commands"], _WORKER["ht"])
    mask = _WORKER["mask"]
    sigma = _WORKER["sigma"]
    return np.where(mask, (y - tgt) / sigma, 0.0).ravel()


# ----------------------------------------------------------------------- solving


# Maximum length of a Gauss-Newton step, in prior sigma.  From the nominal
# column the unconstrained step is enormous (millions of sigma) and clipping it
# against the prior box drops the solver into a corner of the box, where the
# Jacobian is meaningless and the iteration never leaves.  Capping the length
# turns the step into a trust-region step: the iteration walks out of the
# nominal column in small, controlled moves.  The radius has to be small
# enough that consecutive steps keep improving (0.1 sigma: the solver then
# takes ~100 steps per iteration) and large enough to travel.
MAX_STEP = 2.5

# Stages of the homotopy used by ``solve``: the target is approached from the
# model at the starting point, because jumping straight at it runs into a
# barrier (the column goes through a near-degenerate state half way between the
# nominal and the as-built parameter values, where log M blows up).
BETAS = (0.25, 0.5, 0.75, 1.0)

# Finite-difference step in prior sigma.  The official ``STEP`` of
# ``identifiability.py`` is the right scale for the analytic model: it is what
# the original fit used, and it is 2-5 times smaller than a fixed 0.1 sigma.
# The floor only protects the parameters whose official step would be too
# local for the model's own numerical jitter (~3e-4 in log M).
FD_FRAC = 0.02


def _fd_steps(names: list[tuple[str, str]], sig: np.ndarray) -> np.ndarray:
    """Absolute finite-difference steps, in prior sigma units."""
    return np.maximum(np.array([float(STEP[k]) for _, k in names]) / sig,
                      FD_FRAC)


def solve(target: np.ndarray, mask: np.ndarray, model: NominalModel,
          commands: list[dict], ht: list[float], names: list[tuple[str, str]],
          nom: np.ndarray, sig: np.ndarray, lo: np.ndarray, hi: np.ndarray,
          sigma: np.ndarray, x0: np.ndarray, *, quiet: bool = True,
          betas: tuple[float, ...] = BETAS, max_iter: int = 40,
          workers: int = 1) -> dict[str, Any]:
    """Bounded Gauss-Newton with a MAP prior, reached through a homotopy.

    Three ingredients are needed for this problem, none of which SciPy's
    least-squares offers out of the box:

    * *absolute* finite-difference steps with a floor of ``FD_FRAC`` prior
      sigma: several hidden parameters are nominally zero (the deflector
      rotations), where a relative step is undefined, and both the model's
      numerical jitter (about 3e-4 in log M) and the extractor's own noise
      make the default machine-epsilon step pure noise;
    * the Gaussian prior of the challenge as a regulariser, appended as extra
      residual rows.  It costs nothing where the data are informative (their
      curvature is ~1e7 per prior sigma, the prior's is 1) and it pins the
      near-null directions -- combinations of parameters the images barely
      distinguish -- back to the nominal value, which is also what maximises
      the challenge's accuracy score for those parameters;
    * a homotopy on the target: the model at the starting point is deformed
      towards the measurement in a few stages, because the direct path is
      blocked by a barrier (see ``BETAS``).

    Each damped step is priced with the *linear* model first and only then
    with the real forward model, which keeps a step to about twenty model
    evaluations instead of the eighty or so a naive backtracking line search
    costs.
    """
    work = NominalModel(model.level)
    work.set_params({})
    target = np.where(mask, target, 0.0)
    sigma = np.where(mask, sigma, 1.0)
    steps = _fd_steps(names, sig)
    lo_u, hi_u = (lo - nom) / sig, (hi - nom) / sig
    nfev = 0

    def data(u: np.ndarray) -> np.ndarray:
        work.set_params({p: float(v) for p, v in zip(names, nom + u * sig)})
        return np.where(mask, model_vector(work, commands, ht), 0.0)

    def residual(u: np.ndarray, tgt: np.ndarray) -> np.ndarray:
        """Data residual (weighted) followed by the prior residual."""
        nonlocal nfev
        nfev += 1
        return np.concatenate([np.where(mask, (data(u) - tgt) / sigma, 0.0).ravel(),
                               u])

    def data_cost(u: np.ndarray, tgt: np.ndarray) -> float:
        r = np.where(mask, (data(u) - tgt) / sigma, 0.0)
        return 0.5 * float(np.sum(r ** 2))

    u = np.clip((np.clip(np.asarray(x0, dtype=float), lo, hi) - nom) / sig,
                lo_u, hi_u)
    base = data(u)
    history: list[float] = []
    message = "no stage improved the fit"
    success = False
    state = {"level": model.level, "names": names, "nom": nom, "sig": sig,
             "mask": mask, "sigma": sigma, "commands": commands, "ht": ht}
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers,
                                   initializer=_init_model_worker,
                                   initargs=(state,))
    try:
        for beta in betas:
            tgt = np.where(mask, base + beta * (target - base), 0.0)
            for _ in range(max_iter):
                r = residual(u, tgt)
                cost = float(r @ r) / 2.0
                J = np.empty((r.size, u.size))
                # One task per (parameter, sign): the columns are independent.
                tasks: list[tuple[np.ndarray, np.ndarray]] = []
                spans: list[tuple[int, float]] = []
                for j in range(u.size):
                    h = steps[j]
                    up, dn = min(u[j] + h, hi_u[j]), max(u[j] - h, lo_u[j])
                    if up <= dn:
                        J[:, j] = 0.0
                        continue
                    up_u, dn_u = u.copy(), u.copy()
                    up_u[j], dn_u[j] = up, dn
                    start = len(tasks)
                    tasks.append((up_u, tgt))
                    tasks.append((dn_u, tgt))
                    spans.append((start, up - dn))
                if pool is not None and tasks:
                    values = list(pool.map(_model_residual_worker, tasks,
                                           chunksize=1))
                    nfev += len(tasks)
                    n_data = int(mask.size)
                    for j, (start, span) in enumerate(spans):
                        J[:n_data, j] = (values[start] - values[start + 1]) / span
                    # The prior rows are the identity: d(u)/d(u_j) = delta_ij.
                    J[n_data:, :] = np.eye(u.size)
                else:
                    for j, (start, span) in enumerate(spans):
                        up_u, dn_u = tasks[start][0], tasks[start + 1][0]
                        J[:, j] = (residual(up_u, tgt)
                                   - residual(dn_u, tgt)) / span
                # Normal equations with the prior rows already inside J, so A is
                # positive definite and no extra regularisation is needed.
                A = J.T @ J
                b = J.T @ r
                lam, accepted = 0.0, None
                radius = MAX_STEP
                # The damping grid is fine (x3) and long: with a coarse grid the
                # only useful values of lambda are a handful and the accepted
                # step is either the undamped one -- which runs the iteration
                # into the corner of the prior box -- or microscopic.  The
                # candidates of a batch are independent, so they are evaluated
                # in parallel; the first one that lowers the cost wins.
                #
                # If no candidate improves, the trust region is shrunk and the
                # step is tried again: giving up at the first failure leaves
                # the iteration stranded at a point where the local model of the
                # cost is still wrong (the original solver took ~127 internal
                # steps per iteration, this one 18).
                #
                # The step that lowers the *model* cost the most is not the
                # step that gets closest to the truth: the model-space cost is
                # not a proxy for the accuracy of the estimate (measured on the
                # practice seed, the cheapest model cost lands 2.5 sigma away
                # from the truth while a more conservative walk lands at 0.5).
                for _ in range(10):
                    lams = ([0.0] + [3.0 ** k for k in range(1, 8)]) \
                        if lam == 0.0 else [lam * 3.0 ** k for k in range(8)]
                    cands = []
                    for l in lams:
                        try:
                            delta = -np.linalg.solve(A + l * np.eye(len(u)), b)
                        except np.linalg.LinAlgError:
                            cands.append(None)
                            continue
                        longest = float(np.max(np.abs(delta)))
                        if longest > radius:
                            delta = delta * (radius / longest)
                        cands.append(np.clip(u + delta, lo_u, hi_u))
                    live = [i for i, c in enumerate(cands) if c is not None]
                    if not live:
                        break
                    if pool is not None and len(live) > 1:
                        values = list(pool.map(_model_residual_worker,
                                               [(cands[i], tgt) for i in live],
                                               chunksize=1))
                        nfev += len(live)
                    else:
                        values = [np.where(mask, (data(cands[i]) - tgt) / sigma,
                                           0.0).ravel() for i in live]
                    for pos, i in enumerate(live):
                        cand = cands[i]
                        if not np.any(cand - u):
                            continue
                        rc = np.concatenate([values[pos], cand])
                        cc = float(rc @ rc) / 2.0
                        if cc < cost:
                            accepted = (cand, rc, cc, lams[i])
                            break
                    if accepted is not None:
                        break
                    lam = lams[-1] * 3.0
                    radius *= 0.5
                    if radius < 1e-3:
                        break
                if accepted is None:
                    break                        # converged at this stage
                u, r, cost, lam = accepted
                value = data_cost(u, tgt)
                history.append(value)
                if not quiet:
                    print(f"    beta={beta:.2f}: cost={value:.5g} lam={lam:.2g}")
                # Stop the stage when the undamped step stops paying off.  The
                # history has to hold at least two accepted steps before its
                # improvement can be judged: breaking on the first one would end
                # the stage after a single step (the old solver started the
                # damping at a non-zero value, so it never hit that case and did
                # take ~100 steps per iteration).
                if lam == 0.0 and len(history) >= 2 and \
                        history[-2] - history[-1] <= 1e-10 * max(1.0, history[-2]):
                    break
        if beta == betas[-1]:
            success, message = True, "homotopy completed"
    finally:
        if pool is not None:
            pool.shutdown()
    return {"theta": nom + u * sig,
            "cost": data_cost(u, np.where(mask, base + betas[-1] * (target - base), 0.0)),
            "nfev": nfev, "success": success, "message": message,
            "lm_history": history}


# ------------------------------------------------------------------- uncertainty


def posterior_sigma(target: np.ndarray, mask: np.ndarray, model: NominalModel,
                    commands: list[dict], ht: list[float],
                    names: list[tuple[str, str]], nom: np.ndarray, sig: np.ndarray,
                    lo: np.ndarray, hi: np.ndarray, sigma: np.ndarray,
                    theta: np.ndarray) -> np.ndarray:
    """1-sigma of the local Gaussian posterior, in parameter units.

    The curvature of the data residual plus the unit curvature of the prior
    (the prior rows are the identity in the u = (theta - nom)/sig space), so
    this is the challenge's own Cramer-Rao bound evaluated at the solution.
    It measures how much the *images* pin each parameter down; it says nothing
    about systematic error of the estimator, which is what ``submission``
    inflates by ``SYSTEMATIC_FLOOR``.
    """
    work = NominalModel(model.level)
    steps = _fd_steps(names, sig)
    lo_u, hi_u = (lo - nom) / sig, (hi - nom) / sig
    u = (np.asarray(theta, dtype=float) - nom) / sig

    def resid(uu: np.ndarray) -> np.ndarray:
        work.set_params({p: float(v) for p, v in zip(names, nom + uu * sig)})
        r = (model_vector(work, commands, ht) - target) / sigma
        return np.where(mask, r, 0.0).ravel()

    r0 = resid(u)
    J = np.empty((r0.size, u.size))
    for j in range(u.size):
        h = steps[j]
        up, dn = min(u[j] + h, hi_u[j]), max(u[j] - h, lo_u[j])
        if up <= dn:
            J[:, j] = 0.0
            continue
        up_u, dn_u = u.copy(), u.copy()
        up_u[j], dn_u[j] = up, dn
        J[:, j] = (resid(up_u) - resid(dn_u)) / (up - dn)
    precision = J.T @ J + np.eye(len(names))
    covariance = np.linalg.inv(precision)
    return np.sqrt(np.clip(np.diag(covariance), 0.0, None)) * sig


def submission(document: dict[str, Any], path: Path | str, *, team: str = "automatic_alignment",
               uncertainty: list[float] | None = None,
               identifiability: dict[str, str] | None = None,
               floor: float = 0.0) -> dict[str, Any]:
    """Write the JSON the challenge scorer expects and return it.

    ``uncertainty`` is the 1-sigma claimed for every parameter (defaults to the
    posterior sigma stored by ``fit_run``).  ``floor`` is expressed in prior
    sigma: the interval score punishes claiming a much narrower interval than
    the error actually achieved, and the local curvature only sees the
    statistical part of the error, not the calibration systematic.
    """
    names = document["parameters"]
    values = document["theta"]
    sig = document["prior_sigma"]
    local = uncertainty or document.get("posterior_sigma") or [0.0] * len(names)
    estimates: dict[str, dict[str, list[float]]] = {}
    for name, value, s, sp in zip(names, values, local, sig):
        element, key = name.rsplit(".", 1)
        claimed = max(float(s), floor * float(sp))
        estimates.setdefault(element, {})[key] = [float(value), claimed]
    if identifiability is None:
        try:
            import design
            rows = design.run_analysis(document["level"])["rows"]
            identifiability = {r["parameter"]: r["verdict"] for r in rows}
        except Exception:                       # pragma: no cover - fallback
            identifiability = {}
    out = {"team": team, "level": document["level"], "seed": document["seed"],
           "estimates": estimates, "identifiability": identifiability,
           "acquisitions": document.get("acquisitions", 0)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return out


# ------------------------------------------------------------------------ driver


def find_observables(run_dir: Path) -> Path:
    """The observables document of a run, whatever the naming convention."""
    stem = run_dir.name.removeprefix("run_")
    candidates = [run_dir.parent / f"observables_{run_dir.name}.json",
                  run_dir.parent / f"observables_{stem}.json",
                  OUTPUT_DIR / f"observables_{run_dir.name}.json",
                  OUTPUT_DIR / f"observables_{stem}.json"]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"no observables document found for {run_dir} "
                            f"(tried {', '.join(str(p) for p in candidates)})")


def fit_run(run_dir: Path, *, observables_path: Path | None = None,
            iterations: int = 3, seeds: tuple[int, ...] = calibrate.DEFAULT_SEEDS,
            x0: np.ndarray | None = None, workers: int = 1,
            ensemble: bool = False, observables_mode: str | None = None,
            quiet: bool = False) -> dict[str, Any]:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    level = manifest.get("level") or "L1"
    records = manifest.get("images", [])
    commands = [r.get("commands", {}) for r in records]
    ht = [float(r.get("ht_offset_V") or 0.0) for r in records]
    shot_ids = [r.get("shot_id") for r in records]

    obs_path = Path(observables_path) if observables_path else \
        find_observables(run_dir)
    observable_document = json.loads(obs_path.read_text())
    calibration_mode = "ensemble_12" if ensemble else "fast_single"
    document_mode = validate_observable_document(
        observable_document, observables_mode or calibration_mode)
    raw = measured_vector(observable_document)
    angle_reference = measured_angle_reference(observable_document)
    usable = np.isfinite(raw[:, 2])

    model = NominalModel(level)
    model.set_params({})                     # drop the maps cached at construction
    names = parameter_names(model)
    nom, sig, lo, hi = prior_box(model, names)
    sigma = np.broadcast_to(np.array(SIGMA, dtype=float), raw.shape).copy()

    # The iteration is a fixed point: the target is rebuilt at the current
    # guess every round, so the bias of the extractor cancels again and again.
    # Starting from the nominal works with three observables, but the target
    # there is huge (sim(nominal) - measured costs 1.5e7) and the solver gets
    # pinned against the prior box.  ``x0`` allows starting from a good guess.
    theta = nom.copy() if x0 is None else np.clip(np.asarray(x0, dtype=float),
                                                  lo, hi).copy()
    history = []
    for it in range(max(1, iterations)):
        # 1. Calibrate the measurement operator at the current guess: simulate
        #    every setting and push the images through measure.py, so that the
        #    bias of the extractor is cancelled to first order.
        calib = calibrate.calibrate(
            run_dir, seeds=seeds, quiet=quiet,
            params={p: float(v) for p, v in zip(names, theta)},
            angle_reference_deg=angle_reference,
            ensemble=ensemble,
        )
        sim = simulated_vector(calib, shot_ids, raw.shape)

        # 2. Solve for the parameters against the de-biased target.
        model.set_params({p: float(v) for p, v in zip(names, theta)})
        y_hat = model_vector(model, commands, ht)
        target, mask = build_target(raw, sim, y_hat)
        mask[:, 2] &= usable

        sol = solve(target, mask, model, commands, ht, names, nom, sig, lo, hi,
                    sigma, theta, quiet=quiet, workers=workers)
        theta = sol["theta"]
        dev = float(np.max(np.abs(theta - nom) / sig))
        history.append({"iteration": it, "cost": sol["cost"],
                        "nfev": sol["nfev"],
                        "theta": [float(v) for v in theta],
                        "success": sol["success"],
                        "max_deviation_sigma": dev,
                        "calibrated_settings": int(np.isfinite(sim[:, 2]).sum())})
        if not quiet:
            print(f"iter {it}: cost={sol['cost']:.5g} nfev={sol['nfev']} "
                  f"max|dev|={dev:.2f} sigma  calibrados="
                  f"{int(np.isfinite(sim[:, 2]).sum())}/{len(raw)}  {sol['message']}")

    return {
        "schema_version": SCHEMA_VERSION,
        "run": str(run_dir.resolve()),
        "level": level,
        "seed": manifest.get("seed"),
        "plan_digest": manifest.get("plan_digest"),
        "observables": list(OBSERVABLES),
        "sigma": list(SIGMA),
        "observables_mode": document_mode,
        "calibration_mode": calibration_mode,
        "parameters": [f"{n}.{k}" for n, k in names],
        "theta": [float(v) for v in theta],
        "nominal": [float(v) for v in nom],
        "prior_sigma": [float(v) for v in sig],
        "lower": [float(v) for v in lo],
        "upper": [float(v) for v in hi],
        "posterior_sigma": [float(v) for v in posterior_sigma(
            target, mask, model, commands, ht, names, nom, sig, lo, hi, sigma, theta)],
        "acquisitions": len(records),
        "history": history,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


# ------------------------------------------- direct, simulation-based fit


# Forward-difference step of the direct fit, in prior sigma.  ``calibrate``
# seeds the photon noise by setting index only, so every candidate shares the
# same noise stream and the differences are almost noise free.
#
# The step size matters: at 0.25 sigma the extractor flips (a simulated image
# changes which lattice peaks are found) and the estimated derivative changes
# by a factor 2-3 with the step, which makes the Newton direction meaningless.
# At 0.1 sigma the Jacobian of the simulation and the Jacobian of the analytic
# model agree to a few percent on most columns.
DIRECT_FD = 0.1
# The Newton direction is normalised and the line search looks at step
# *lengths* in prior sigma.  The cost surface is a narrow curved valley: the
# curvature along the stiff directions (a projector gain changes log M by
# hundreds of sigma per 0.02 sigma) is so large that the raw Newton step is
# either microscopic or off the valley, but a step of 0.1-0.2 sigma along the
# normalised direction walks the valley.
DIRECT_STEPS = (0.05, 0.1, 0.15, 0.2, 0.3)


def _simulate_task(payload: tuple) -> np.ndarray:
    """Worker: push a whole run through the measurement operator at one point.

    The payload is ``(run_dir, params, seeds, angle_reference)`` or
    ``(run_dir, params, seeds, angle_reference, ensemble)``; the fifth element
    selects the extraction operator used on the simulated images and must match
    the one that produced the real observables.
    """
    run_dir, params, seeds, angle_reference = payload[:4]
    ensemble = bool(payload[4]) if len(payload) > 4 else False
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shot_ids = [r["shot_id"] for r in manifest["images"]]
    calibration = calibrate.calibrate(
        run_dir, seeds=seeds, quiet=True, params=params,
        angle_reference_deg=angle_reference, ensemble=ensemble,
    )
    return simulated_vector(calibration, shot_ids, (len(shot_ids), len(OBSERVABLES)))


def center_common_mode(residual: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Remove the per-observable common mode of a residual matrix.

    ``residual`` is in sigma units and ``ok`` marks the usable rows.  For every
    observable the mean residual over its usable rows is subtracted, so only
    the *pattern* across configurations survives.

    Why this exists: the barrier between the archived estimate and the truth is
    not an arbitrary wall.  Measured along the straight line between them, the
    signed mean residual of ``log_magnification`` swings to -3.7 sigma, of
    ``angle_deg`` to +4.4 sigma and of ``log_envelope_radius`` to -2.7 sigma at
    the midpoint, while it is ~0 at both ends (the truth: -0.06 sigma).  A
    shift that appears in every configuration at once, and vanishes at the
    endpoints, is a path artefact of the extraction, not a signature of the
    parameters.  Absorbing it as a nuisance offset leaves the descent free to
    walk along the line instead of stopping at the hump.

    The cost is that the common magnification scale loses one degree of
    freedom; the prior rows still pin it, and the measured common mode at the
    two endpoints is at most 0.36 sigma, so little real signal is discarded.
    """
    out = np.where(ok, residual, 0.0)
    for j in range(residual.shape[1]):
        rows = ok[:, j]
        n = int(rows.sum())
        if n:
            # Only the usable rows carry the offset; a row that was not
            # measured must stay at zero, or it would add a spurious cost.
            out[rows, j] -= out[rows, j].mean()
    return out


def direct_cost(sim: np.ndarray, raw: np.ndarray, sigma: np.ndarray,
                usable: np.ndarray, u: np.ndarray,
                required_mask: np.ndarray | None = None,
                residual_clip: float | None = None,
                common_mode: bool = False) -> tuple[float, float, int]:
    """(data cost, cost including the prior, number of usable entries).

    The data term is ``1/2 ||(simulated - measured)/sigma||^2`` over the
    entries the simulation actually produced; the prior term is ``1/2 ||u||^2``
    in prior sigma, the challenge's own Gaussian prior as extra rows.

    If ``required_mask`` is provided, a candidate that loses any entry of the
    fixed baseline mask is invalid.  Otherwise it could improve the objective
    merely by making a high-residual observable disappear.  Gaining an entry is
    allowed: a newly finite row only ever adds a non-negative term, so it can
    never be used to lower the cost.  Requiring exact equality instead would
    reject every step taken near the optimum, where the mask of the baseline
    itself sits on the edge of a failed extraction.

    ``residual_clip`` bounds the influence of a single entry: the residual is
    clipped to +/- that many sigma before squaring.  It is the cheap form of a
    robust loss (winsorising instead of Huber), and it exists because the
    barrier between the archived estimate and the truth is concentrated in one
    row whose residual reaches +142 sigma halfway along the line
    (``research/profile_barrier.py``).  The entry keeps its information -- it is
    never deleted -- but it stops being able to block every descent.

    ``common_mode`` removes the per-observable common mode of the residuals
    before the cost is evaluated (see ``center_common_mode``).  It is the second
    half of the same barrier: the single row that is capped, and the shift that
    every configuration shares at the midpoint of the path.
    """
    ok = usable & np.isfinite(sim)
    if required_mask is not None and not np.all(ok[required_mask]):
        return float("inf"), float("inf"), 0
    r = np.where(ok, (sim - raw) / sigma, 0.0)
    if common_mode:
        r = center_common_mode(r, ok)
    if residual_clip is not None:
        r = np.clip(r, -residual_clip, residual_clip)
    data = 0.5 * float((r ** 2).sum())
    return data, data + 0.5 * float(u @ u), int(ok.sum())


def fit_direct(run_dir: Path, *, theta0: np.ndarray,
               observables_path: Path | None = None,
               seeds: tuple[int, ...] = (calibrate.DEFAULT_SEEDS[0],),
               iterations: int = 8, workers: int = 16, fd: float = DIRECT_FD,
               ensemble: bool = False, observables_mode: str | None = None,
               residual_clip: float | None = None,
               common_mode: bool = False,
               quiet: bool = False) -> dict[str, Any]:
    """Bounded Gauss-Newton on ``||measured - simulated(theta)||`` itself.

    ``fit_run`` fits the fast analytic model against a de-biased target, which
    works only while the model reproduces how the *simulation* responds to the
    hidden parameters.  It does not: between the current estimate and the truth
    the model moves log M about three and a half times too far, so the
    model-based iteration stops short of the minimum.  This routine keeps the
    model out of the data term and differentiates the measurement operator
    itself, at the price of one full simulation per Jacobian column.

    The columns are independent, so they run in a process pool: one wave for
    the Jacobian and one for the line search.  The prior of the challenge stays
    in the objective as extra rows, which pins the directions the images barely
    touch back to the nominal value.
    """
    from concurrent.futures import ProcessPoolExecutor

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    level = manifest.get("level") or "L1"
    obs_path = Path(observables_path) if observables_path else find_observables(run_dir)
    observable_document = json.loads(obs_path.read_text())
    calibration_mode = "ensemble_12" if ensemble else "fast_single"
    document_mode = validate_observable_document(
        observable_document, observables_mode or calibration_mode)
    raw = measured_vector(observable_document)
    angle_reference = measured_angle_reference(observable_document)
    sigma = np.broadcast_to(np.array(SIGMA, dtype=float), raw.shape).copy()
    usable = np.isfinite(raw)

    model = NominalModel(level)
    model.set_params({})
    names = parameter_names(model)
    nom, sig, lo, hi = prior_box(model, names)
    lo_u, hi_u = (lo - nom) / sig, (hi - nom) / sig

    def payload(u: np.ndarray) -> tuple[str, dict, tuple[int, ...], float | None, bool]:
        theta = np.clip(nom + u * sig, lo, hi)
        return (str(run_dir), {p: float(v) for p, v in zip(names, theta)},
                tuple(seeds), angle_reference, bool(ensemble))

    required_mask: np.ndarray | None = None

    def score(sim: np.ndarray, u: np.ndarray) -> tuple[float, float, int]:
        return direct_cost(sim, raw, sigma, usable, u, required_mask,
                           residual_clip=residual_clip, common_mode=common_mode)

    u = np.clip((np.asarray(theta0, dtype=float) - nom) / sig, lo_u, hi_u)
    history: list[dict[str, Any]] = []
    posterior = np.full(len(names), np.nan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        def run(points: list[np.ndarray]) -> list[np.ndarray]:
            return list(pool.map(_simulate_task, [payload(p) for p in points]))

        sim = run([u])[0]
        required_mask = usable & np.isfinite(sim)
        data, best, nvalid = score(sim, u)
        if not quiet:
            print(f"  direct: cost={best:.5g} (data={data:.5g}) "
                  f"usables={nvalid}", flush=True)
        for it in range(iterations):
            probes = []
            for j in range(len(names)):
                p = u.copy()
                p[j] = min(p[j] + fd, hi_u[j])
                probes.append(p)
            jsims = run(probes)
            # A probe may drop or gain an entry where the extraction is on the
            # edge; that must not abort the iteration.  Differentiate only on
            # the rows the baseline and every probe agree on, a subset of
            # ``required_mask``, so the linearisation can never see a row the
            # line search would then reject.
            ok = required_mask.copy()
            for jsim in jsims:
                ok &= np.isfinite(jsim)
            if not np.any(ok):
                if not quiet:
                    print(f"  direct it {it}: no Jacobian probe kept a usable "
                          f"observable; step rejected", flush=True)
                break
            J = np.zeros(sim.shape + (len(names),))
            for j in range(len(names)):
                step = probes[j][j] - u[j]
                if step <= 0:
                    continue
                J[:, :, j] = np.where(ok, (jsims[j] - sim) / step, 0.0)
            r = np.where(ok, (sim - raw) / sigma, 0.0)
            if common_mode:
                # The step has to see the same objective the line search will
                # score: the per-observable common mode is a nuisance offset,
                # not a signature of the parameters.
                r = center_common_mode(r, ok)
            Jw = (J / sigma[:, :, None]).reshape(-1, len(names))
            precision = Jw.T @ Jw + np.eye(len(names))
            try:
                delta = -np.linalg.solve(precision, Jw.T @ r.reshape(-1) + u)
                posterior = np.sqrt(np.clip(np.diag(np.linalg.inv(precision)),
                                           0.0, None)) * sig
            except np.linalg.LinAlgError:
                break
            if not np.any(delta):
                break
            # Normalise the Newton direction: the line search then explores
            # step *lengths* in prior sigma instead of scaling a direction whose
            # length is dictated by the stiffest column.
            scale = float(np.max(np.abs(delta)))
            if scale <= 0:
                break
            direction = delta / scale
            candidates = [np.clip(u + a * direction, lo_u, hi_u)
                          for a in DIRECT_STEPS]
            csims = run(candidates)
            chosen = None
            for a, c, s in zip(DIRECT_STEPS, candidates, csims):
                d2, c2, n2 = score(s, c)
                if c2 < best and (chosen is None or c2 < chosen[4]):
                    chosen = (a, c, s, d2, c2, n2)
            if chosen is None:
                if not quiet:
                    print(f"  direct it {it}: no line search step improves "
                          f"cost={best:.5g}", flush=True)
                break
            alpha, u, sim, data, best, nvalid = chosen
            history.append({"iteration": it, "cost": best, "cost_data": data,
                            "step_sigma": float(alpha),
                            "max_step_sigma": float(np.max(np.abs(alpha * direction))),
                            "usable": nvalid,
                            "theta": [float(v) for v in nom + u * sig]})
            if not quiet:
                print(f"  direct it {it}: cost={best:.5g} data={data:.5g} "
                      f"step={alpha:g} sigma  usables={nvalid}", flush=True)

        # The last Newton posterior was evaluated at the pre-step iterate.
        # Recompute it at the returned solution so the submitted uncertainty
        # corresponds to the actual estimate.
        final_probes = []
        for j in range(len(names)):
            point = u.copy()
            point[j] = min(point[j] + fd, hi_u[j])
            final_probes.append(point)
        final_sims = run(final_probes)
        final_ok = required_mask.copy()
        for jsim in final_sims:
            final_ok &= np.isfinite(jsim)
        if np.any(final_ok):
            final_jacobian = np.zeros(sim.shape + (len(names),))
            for j in range(len(names)):
                step = final_probes[j][j] - u[j]
                if step <= 0:
                    continue
                final_jacobian[:, :, j] = np.where(
                    final_ok, (final_sims[j] - sim) / step, 0.0
                )
            final_jw = (final_jacobian / sigma[:, :, None]).reshape(-1, len(names))
            final_precision = final_jw.T @ final_jw + np.eye(len(names))
            try:
                posterior = np.sqrt(np.clip(
                    np.diag(np.linalg.inv(final_precision)), 0.0, None
                )) * sig
            except np.linalg.LinAlgError:
                posterior = np.full(len(names), np.nan)
        else:
            # Never reuse a finite posterior from the pre-step iterate.
            posterior = np.full(len(names), np.nan)

    theta = np.clip(nom + u * sig, lo, hi)
    if not np.all(np.isfinite(posterior)):
        # A failed/empty direct step must not leak NaN into the submission.
        # The prior is conservative and is later bounded by the calibrated floor.
        posterior = np.where(np.isfinite(posterior), posterior, sig)
    return {
        "schema_version": SCHEMA_VERSION,
        "run": str(run_dir.resolve()),
        "level": level,
        "seed": manifest.get("seed"),
        "plan_digest": manifest.get("plan_digest"),
        "observables": list(OBSERVABLES),
        "sigma": list(SIGMA),
        "solver": "direct",
        "parameters": [f"{n}.{k}" for n, k in names],
        "theta": [float(v) for v in theta],
        "nominal": [float(v) for v in nom],
        "prior_sigma": [float(v) for v in sig],
        "lower": [float(v) for v in lo],
        "upper": [float(v) for v in hi],
        "posterior_sigma": [float(v) for v in posterior],
        "acquisitions": len(manifest.get("images", [])),
        "history": history,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--observables", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=len(calibrate.DEFAULT_SEEDS))
    parser.add_argument("--submission", type=Path,
                        help="also write the scorer's submission JSON here")
    parser.add_argument("--floor", type=float, default=0.0,
                        help="minimum claimed sigma, in prior sigma")
    parser.add_argument("--team", default="automatic_alignment")
    parser.add_argument("--direct", action="store_true",
                        help="fit the measurement operator itself instead of "
                             "the analytic model (slower, no model bias)")
    parser.add_argument("--start", type=Path,
                        help="fit document to start from (theta only)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--obs", choices=sorted(OBSERVABLE_SETS), default="full",
                        help="observable set: 'core' (3, robust for the model "
                             "iteration) or 'full' (5, for the direct fit)")
    parser.add_argument("--ensemble", action="store_true",
                        help="the observables document was extracted with the "
                             "12-variant ensemble; calibrate the simulated side "
                             "with the same operator")
    parser.add_argument("--residual-clip", type=float, default=None,
                        help="bound the influence of a single entry in the "
                             "direct objective: clip the residual to +/- this "
                             "many sigma before squaring (default: no bound)")
    parser.add_argument("--observables-mode", default=None,
                        choices=("fast_single", "ensemble_12"),
                        help="extraction mode of the observables document; "
                             "declare it when the document and the calibration "
                             "operator are deliberately different")
    parser.add_argument("--common-mode", action="store_true",
                        help="absorb the per-observable common mode of the "
                             "residuals as a nuisance offset: the shift that "
                             "every configuration shares at the midpoint of the "
                             "path between the estimate and the truth")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    set_observables(args.obs)

    start_theta = None
    if args.start:
        start_theta = np.array(json.loads(Path(args.start).read_text())["theta"],
                               dtype=float)

    if args.direct:
        theta0 = start_theta
        if theta0 is None:
            model = NominalModel("L1")
            model.set_params({})
            theta0 = np.array([float(model.base[p])
                               for p in parameter_names(model)])
        document = fit_direct(args.run, theta0=theta0,
                              observables_path=args.observables,
                              seeds=calibrate.DEFAULT_SEEDS[: max(1, args.seeds)],
                              iterations=args.iterations, workers=args.workers,
                              ensemble=args.ensemble,
                              observables_mode=args.observables_mode,
                              residual_clip=args.residual_clip,
                              common_mode=args.common_mode,
                              quiet=args.quiet)
    else:
        document = fit_run(args.run, observables_path=args.observables,
                           iterations=args.iterations,
                           seeds=calibrate.DEFAULT_SEEDS[: max(1, args.seeds)],
                           x0=start_theta, workers=args.workers,
                           ensemble=args.ensemble,
                           observables_mode=args.observables_mode,
                           quiet=args.quiet)
    output = args.output or OUTPUT_DIR / f"fit_{args.run.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    print(f"Parameters: {len(document['parameters'])}")
    print(f"Saved: {output}")
    if args.submission:
        submission(document, args.submission, team=args.team, floor=args.floor)
        print(f"Saved: {args.submission}")


if __name__ == "__main__":
    main()
