"""Closed loop with measured feedback. It knows an interface, not a microscope.

Local theory: residual e (displacement of the pole), true response J, assumed response Jh, damping L:
    e' = (I - L J Jh^-1) e
    rotation error d and scale ratio s:  eigenvalues 1 - L s exp(+-i d)  ->  converges if L < 2 cos(d) / s and |d| < 90 deg
    wrong mirror:                        eigenvalues 1 - L s, 1 + L s    ->  one direction ALWAYS grows, for every L > 0
Damping can therefore not repair a mirrored calibration. The controller compares each step with its prediction, takes a
harmful step back, and re-estimates J from the movements it has seen (Broyden, then least squares).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from kikuchialign.mechanics.inverse_kinematics import solve
from kikuchialign.mechanics.rotation_model import StageRotation
from kikuchialign.optics.detector_projection import Camera

from .safety_constraints import MovementRefused, Safety


@dataclass
class Observation:
    d: np.ndarray | None               # pole minus beam, (right, up), px
    sigma: float = 1.0                 # px
    quality: float = 1.0               # 0 to 1
    problem: str = ""


class Microscope(Protocol):
    def stage(self) -> tuple[float, float]: ...                              # (alpha, beta) rad
    def move(self, alpha: float, beta: float) -> None: ...
    def observe(self) -> Observation: ...


@dataclass
class Settings:
    tolerance: float = np.radians(0.15)
    max_iterations: int = 10
    min_quality: float = 0.25
    damping: float = 1.0
    min_damping: float = 0.15
    worse: float = 1.10                # a step that leaves more than this share of the residual is taken back
    max_bad_observations: int = 3
    dry_run: bool = True               # propose only


@dataclass
class Outcome:
    status: str                        # aligned, failed, proposal
    reason: str
    iterations: int
    residuals: list = field(default_factory=list)      # rad, as measured
    log: list = field(default_factory=list)
    recalibrated: bool = False
    proposal: tuple | None = None


def align(mic: Microscope, cam: Camera, stage: StageRotation = StageRotation(), safety: Safety | None = None, cfg: Settings | None = None) -> Outcome:
    safety, cfg = safety or Safety(), cfg or Settings()
    out = Outcome("failed", "", 0)
    say = out.log.append
    k = cam.wavelength * cam.per_px                       # px -> rad, small angle
    lam, Jh, hist, bad, model_ok, prev = cfg.damping, None, [], 0, True, None
    back = 0
    for it in range(cfg.max_iterations + 1):
        obs = mic.observe()
        while obs.d is None or obs.quality < cfg.min_quality:                  # never act on an unreliable pole
            bad += 1
            say(f"pattern rejected: {obs.problem or 'quality %.2f' % obs.quality}")
            if bad >= cfg.max_bad_observations:
                out.reason, out.iterations = "No reliable pole in repeated patterns.", it
                return out
            obs = mic.observe()
        bad = 0
        Y = np.array(mic.stage())
        n = cam.vector(obs.d)
        e = np.asarray(obs.d, float) * k
        r = float(np.arctan2(np.hypot(*n[:2]), n[2]))
        out.residuals.append(r)
        out.iterations = it
        hist.append((Y, e))
        say(f"{it}: {np.degrees(r):.3f} deg off, alpha {np.degrees(Y[0]):+.2f}, beta {np.degrees(Y[1]):+.2f}")
        if r <= cfg.tolerance:
            out.status, out.reason = "aligned", f"Pole within {np.degrees(cfg.tolerance):.2f} deg of the beam."
            return out
        if it == cfg.max_iterations:
            out.reason = "Iteration limit reached."
            return out
        if Jh is None:                                    # first guess: calibrated camera and nominal stage
            Jh = np.linalg.inv(cam.C) @ stage.jacobian(*Y, n)
        if prev is not None:
            dY, pe, expect = Y - prev[0], prev[1], prev[2]
            de = e - pe
            miss = np.linalg.norm(de - expect)
            if np.linalg.norm(dY) > np.radians(0.05) and miss > 0.35 * np.linalg.norm(expect) + 3 * obs.sigma * k:
                model_ok = False                          # the pattern did not move as predicted: learn from it
                out.recalibrated = True
                Jh = _relearn(hist, Jh, dY, de)
                say("   the pattern moved differently than predicted: response re-estimated")
            if r > cfg.worse * prev[3]:
                back += 1
                lam = max(cfg.min_damping, 0.5 * lam)
                if back > 4:
                    out.reason = "Corrections keep making it worse. Recalibrate the camera and the stage."
                    return out
            elif r < 0.5 * prev[3]:
                lam = min(cfg.damping, 1.5 * lam)
        s = np.linalg.svd(Jh, compute_uv=False)
        if s[1] < 0.2 * s[0]:
            out.reason = "The estimated response is singular: one tilt seems to have no effect."
            return out
        if model_ok:                                      # exact inverse kinematics with the calibrated model
            q = solve(stage.R(*Y).T @ n, stage, safety.tilt, Y)
            if q.status != "ok":
                out.reason = q.note
                return out
            step = np.array([q.alpha, q.beta]) - Y
        else:
            step = -np.linalg.solve(Jh, e)
        step = step * lam * (1.0 if obs.quality > 0.5 else 0.7)
        size = np.linalg.norm(step)
        if size > safety.max_tilt_step:
            step *= safety.max_tilt_step / size
        new = Y + step
        try:
            safety.check(Y, new)
        except MovementRefused as exc:
            out.reason = f"Movement refused: {exc}."
            return out
        say(f"   move by alpha {np.degrees(step[0]):+.2f}, beta {np.degrees(step[1]):+.2f} deg, damping {lam:.2f}")
        out.proposal = tuple(new)
        if cfg.dry_run:
            out.status, out.reason = "proposal", "Dry run: nothing was moved."
            return out
        prev = (Y, e, Jh @ step, r)
        mic.move(*new)
    return out


def _relearn(hist, J, dY, de):
    """Secant update for the last step, least squares once two independent steps are known."""
    J = J + np.outer(de - J @ dY, dY) / (dY @ dY)
    A = np.array([h[0] for h in hist[-5:]])
    E = np.array([h[1] for h in hist[-5:]])
    A, E = np.diff(A, axis=0), np.diff(E, axis=0)
    if len(A) >= 2:
        s = np.linalg.svd(A, compute_uv=False)
        if s[-1] > 0.15 * s[0]:
            return np.linalg.lstsq(A, E, rcond=None)[0].T
    if abs(np.linalg.det(J)) < 0.15 * np.linalg.norm(J) ** 2 / 2:      # the secant alone can make J singular: assume a reflection
        u = dY / np.linalg.norm(dY)
        v = np.array([-u[1], u[0]])
        a, g = de / np.linalg.norm(dY), np.linalg.norm(de) / np.linalg.norm(dY)
        p = np.array([-a[1], a[0]])
        Jv = J @ v
        J = np.outer(a, u) + np.outer(np.sign(p @ Jv or 1.0) * p / max(np.linalg.norm(p), 1e-12) * g, v)
    return J
