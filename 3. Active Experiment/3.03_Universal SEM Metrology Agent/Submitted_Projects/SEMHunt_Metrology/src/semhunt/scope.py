"""The shared front end: one batched set-up, column alignment from read-outs, frames with a specimen map.

Coordinates. With the stage untilted and unrotated, scan rotation and beam shift zero, the specimen
point under image pixel (u, v) is::

    x = -stageX + (u - CU) * p        z = -stageY + (v - CV) * p        p = pixel * field_scale,  CU = W/2 - 1/2, CV = H/2 - 1/2

(x to the right, z down the image; the guide: "to centre a feature at pixel (u, v), change the stage
by (-(u - 512) * pixel, -(v - 384) * pixel)"). A locate answer is the stage position that centers the
target: (-x, -z).

Alignment uses read-outs only, no image:

* ``xover`` (crossover mode on) reports the source-tilt residual ``gt + G0`` directly.
* ``gunTransmission`` = exp(-|gt + G0|^2 / 0.06) * exp(-|gs + GS0|^2 / 0.10): with the tilt known, two
  readings at different ``gs`` give GS0 up to the sign of one component; a third reading settles it.
* the panel meters ``apMeta`` (wobble swing, px) and ``scMeta`` (shift per modulation, px) are
  proportional to the distance of the aperture and of the stigmator center from their aligned points:
  three readings each give the point.

All of it rides on three writes, the first of which also undoes the geometry and sets up imaging.
The constants were fitted to practice read-outs of the competition server (scripts/exp1_gun.py) and
agree with the public simulator page.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import physics as ph
from .instrument import Tracked

CU, CV = 511.5, 383.5         # of a full 1024 x 768 frame; Frame.cu / Frame.cv follow the image size
T_MIN = 0.5                # gun transmission below this after alignment: the column lost its alignment
SURFACE_UM = 82.0            # height of the specimen's y = 0 plane above the stage reference plane
AP_K = 9 * 0.015             # apMeta [px] = AP_K * |ap + P0| / alpha
SC_K = 0.25 * 3.0            # scMeta [px] = SC_K * |sc + SC0| / pixel[um]
PANEL_WAIT_S = 0.15          # the panel texts refresh at most every 100 ms of instrument time
DRIFT_MAX_UM = 0.005         # charge drift above this is cleared before a frame is used (Scope.drift_max_um; None = never)
_DRIFT_RX = re.compile(r"charge drift\s*([0-9.]+)\s*(nm|µm|um|mm)")


def charge_drift_um(ro: dict) -> float:
    """The instrument's own figure for how far the image has crept from charging [um] (panel text under Stage;
    absent when there is none)."""
    m = _DRIFT_RX.search((ro.get("panel") or {}).get("stageMeta", "") or "")
    return float(m.group(1)) * {"nm": 1e-3, "µm": 1.0, "um": 1.0, "mm": 1e3}[m.group(2)] if m else 0.0


def _meter(ro: dict, key: str) -> float:
    m = re.search(r"≈\s*([-0-9.]+)", (ro.get("panel") or {}).get(key, ""))
    return float(m.group(1)) if m else float("nan")


def _trilat(d0: float, d1: float, d2: float, a: float) -> tuple[float, float]:
    """Hidden offset H from |H|, |H + (a, 0)|, |H + (0, a)|."""
    return (d1 * d1 - d0 * d0 - a * a) / (2 * a), (d2 * d2 - d0 * d0 - a * a) / (2 * a)


def _bilat(d0: float, d1: float, d2: float, a: float, tol0: float) -> tuple[float, float]:
    """Hidden offset H from two fine readings |H + (a, 0)| = d1 and |H + (0, a)| = d2; the coarse reading
    |H| = d0 (known to +-tol0) only chooses between the two intersections of those circles.

    ``_trilat`` uses d0 on equal terms. The start reading of the stigmator-center meter is taken at the start
    magnification, where one display step is 0.015 or more in |H|; that error went straight into the center
    (residuals to 0.02, which shift every stigmated frame by stig x residual x 3 um)."""
    k = (d1 * d1 - d2 * d2) / (2 * a)                    # = hx - hy
    b = k + a
    disc = 2 * d1 * d1 - b * b
    if not np.isfinite(disc):
        return float("nan"), float("nan")
    r = math.sqrt(max(disc, 0.0))
    sols = [((-b + sg * r) / 2 + k, (-b + sg * r) / 2) for sg in (1.0, -1.0)]
    n = [math.hypot(*h) for h in sols]
    if abs(n[0] - n[1]) <= 2 * tol0:                     # d0 cannot tell them apart: they are close, take the middle
        if abs(n[0] - d0) <= 3 * tol0 and abs(n[1] - d0) <= 3 * tol0:
            return (sols[0][0] + sols[1][0]) / 2, (sols[0][1] + sols[1][1]) / 2
    return sols[0] if abs(n[0] - d0) <= abs(n[1] - d0) else sols[1]


@dataclass
class Frame:
    img: np.ndarray               # (768, 1024) float32, detector units 0..65535
    sx: float                     # stage X [um]
    sy: float                     # stage Y [um]
    pix: float                    # pixel size on the specimen [um], field scale included
    mag: float
    meta: dict = field(default_factory=dict)

    # Pixel (i, j) holds the sample taken at the center of its cell, so the optical axis is at index W/2 - 1/2
    # (measured: particle centers came out half a pixel low in x and z with W/2, at two magnifications).
    @property
    def cu(self) -> float:
        return self.img.shape[1] / 2.0 - 0.5

    @property
    def cv(self) -> float:
        return self.img.shape[0] / 2.0 - 0.5

    def xz(self, u, v):
        """Specimen coordinates [um] of image pixel (u = column, v = row)."""
        return -self.sx + (np.asarray(u, float) - self.cu) * self.pix, -self.sy + (np.asarray(v, float) - self.cv) * self.pix

    def uv(self, x, z):
        return (np.asarray(x, float) + self.sx) / self.pix + self.cu, (np.asarray(z, float) + self.sy) / self.pix + self.cv

    @property
    def center(self):
        return -self.sx, -self.sy

    def contains(self, x, z, margin_px: float = 20.0) -> bool:
        u, v = self.uv(x, z)
        return bool(margin_px <= u <= self.img.shape[1] - margin_px and margin_px <= v <= self.img.shape[0] - margin_px)


STIG_EDGE = 0.69       # an astigmatism estimate this large is at the edge of vision.astig_fit's range (0.75) ...
STIG_WIDE = 1.2        # ... and is fitted again over this one (the stigmators reach 1.0 on each axis)
STIG_COST = 40.0       # ... as is one whose misfit is this large: a false minimum inside the range (cone lattice, local
                       # seeds at a hidden 0.86 to 0.99: estimates of 0.60 to 0.68, 0.23 to 0.47 off, misfit 110 to 640;
                       # every good fit 4 to 24 locally and 5.3 to 14.6 in 816 first passes on the server)


def stig_steps(s0, h: float) -> tuple[float, float]:
    """Signs of the two probe steps of a stigmation: +h, or -h where +h would leave the stigmators' range (-1 to 1;
    a setting beyond it is clipped by the instrument and the fit would be told a setting that was never applied)."""
    return (h if s0[0] + h <= 1.0 else -h), (h if s0[1] + h <= 1.0 else -h)


class Scope:
    """The instrument as the task solvers see it: specimen coordinates in micrometers, frames with a map."""

    def __init__(self, t: Tracked, insulation: float = 1.0):
        self.t = t
        self.info: dict[str, Any] = {}
        self.insulation = insulation       # 1.0 is the worst case (metalens); see physics.INSULATION
        self.astig: dict[str, Any] = {}
        self.drift_max_um: float | None = DRIFT_MAX_UM
        self.drift_seen_um = 0.0           # the largest charge drift a frame of this run reported
        self.drift_cleared = 0
        self._actions: list[str] | None = None

    def quiet_hv(self, mag: float, spot: float | None = None, dwell: float | None = None, hv_max: float = 5000.0) -> float:
        """Highest accelerating voltage that does not charge this specimen at the given settings."""
        c = self.t.controls
        return ph.charge_free_hv(self.insulation, float(spot if spot is not None else c["spot"]),
                                 float(dwell if dwell is not None else c["dwell"]), mag, hv_max)

    # ---- set-up and alignment -------------------------------------------------------------------------------

    def prepare(self, x: float, z: float, mag: float, *, y: float = 0.0, detector: str = "bse", hv: float = 5000.0,
                spot: float = 3, dwell: float = 3e-6, contrast: float = 22.0, brightness: float = -4.0,
                wd: float | None = None, res: str = "1024x768", stig: tuple[float, float] = (0.0, 0.0),
                extra: dict | None = None) -> dict:
        """Undo the start geometry, align the column and point at specimen (x, z) [um] at ``mag``.

        ``y`` is the height [um] of the plane to focus on, above the specimen's base plane. Three writes.
        """
        t = self.t
        # The probe state (crossover mode at 20 000 x, full current once the source is aligned) is harmless for the
        # 0.15 s the read-outs need and charges every specimen but the MEMS within a second or two. With
        # overlapped writes a wait can reach the instrument before the write it follows; when that was the survey's
        # frame wait, the instrument sat 2.5 s in the probe state, and the charge then let the image creep by 3 to
        # 19 um at the survey magnification (practice, Dec 16: 21 of 224 runs with drift, 4 answers judged wrong).
        # So the alignment's LAST write is never overlapped (``_prepare`` switches it off there): the frame wait
        # that follows it can then not land in the probe state. The first two writes may be: an overtaken 0.15 s
        # wait leaves the instrument 0.15 s longer in the start state or in the first probe state (source not yet
        # aligned), which charges nothing (local page: 1 s more there, no drift on any specimen), and the stale
        # read-outs are caught by the stream's marks as for any overlapped pair. That is an option only
        # (``SEMHUNT_OVERLAP_ALIGN=1``): 48 practice runs with it against 59 without showed no gain in counted time
        # (the short panel waits are overtaken more often than frame waits, and each one overtaken costs a call).
        ov = t.overlap
        if os.environ.get("SEMHUNT_OVERLAP_ALIGN", "0") != "1":
            t.overlap = False
        try:
            return self._prepare(x, z, mag, y=y, detector=detector, hv=hv, spot=spot, dwell=dwell, contrast=contrast,
                                 brightness=brightness, wd=wd, res=res, stig=stig, extra=extra)
        finally:
            t.overlap = ov

    def _prepare(self, x: float, z: float, mag: float, *, y: float, detector: str, hv: float, spot: float, dwell: float,
                 contrast: float, brightness: float, wd: float | None, res: str, stig: tuple[float, float],
                 extra: dict | None) -> dict:
        t, tr = self.t, self.t.trace
        st = t.state() if not t.ro else {"readouts": t.ro, "controls": t.controls}
        ro0, c0 = st["readouts"], dict(st["controls"])
        wd0 = float(c0["wd"])
        wd_m = float(wd) if wd is not None else wd0
        a0 = ph.alpha_rad(float(c0["spot"]), wd0)
        T0 = float(ro0["gunTransmission"])
        d_ap0 = _meter(ro0, "apMeta") * a0 / AP_K
        d_sc0 = _meter(ro0, "scMeta") * float(ro0["pixel"]) * 1e6 / SC_K
        gt0 = np.array([float(c0.get("gtX", 0)), float(c0.get("gtY", 0))])
        gs0 = np.array([float(c0.get("gsX", 0)), float(c0.get("gsY", 0))])
        ap0 = np.array([float(c0.get("apX", 0)), float(c0.get("apY", 0))])
        sc0 = np.array([float(c0.get("scX", 0)), float(c0.get("scY", 0))])
        dg, da = 0.2, 0.4
        probe_mag = 20000.0
        a1 = ph.alpha_rad(spot, wd_m)
        p1 = ph.DISPLAY_W_M / probe_mag / ph.IMG_W * 1e6
        focus = wd_m - (SURFACE_UM + y) * 1e-6
        self.wd, self.focus_y = wd_m, y
        w1 = dict(tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, stageX=-x * 1e-6, stageY=-z * 1e-6, wd=wd_m, focus=focus,
                  hv=float(hv), spot=float(spot), detector=detector, dwell=float(dwell), contrast=float(contrast),
                  brightness=float(brightness), res=res, mag=probe_mag, stigX=float(stig[0]), stigY=float(stig[1]),
                  xover=True, gsX=float(gs0[0] + dg), apX=float(ap0[0] + da), scX=float(sc0[0] + da))
        w1.update(extra or {})
        t.set(why="geometry, imaging set-up, alignment probe 1", **w1)
        r1 = t.wait(PANEL_WAIT_S, why="panel refresh")["readouts"]
        xo = r1.get("xover")
        if not xo:
            raise RuntimeError("no crossover read-out")
        G0 = np.array(xo, float) - gt0                       # xover = gt + G0
        T1 = float(r1["gunTransmission"])
        tilt2 = float((np.array(xo) ** 2).sum())
        rho0 = max(0.0, -0.10 * (math.log(max(T0, 1e-300)) + ((gt0 + G0) ** 2).sum() / 0.06))
        rho1 = max(0.0, -0.10 * (math.log(max(T1, 1e-300)) + tilt2 / 0.06))
        hx = (rho1 - rho0 - dg * dg) / (2 * dg)              # component x of gs0 + GS0
        hy = math.sqrt(max(0.0, rho0 - hx * hx))
        d_ap1 = _meter(r1, "apMeta") * a1 / AP_K
        d_sc1 = _meter(r1, "scMeta") * p1 / SC_K
        gs_try = gs0 - np.array([hx, hy])
        t.set(why="source tilt aligned, source shift candidate, alignment probe 2", gtX=float(-G0[0]), gtY=float(-G0[1]),
              gsX=float(gs_try[0]), gsY=float(gs_try[1]), apX=float(ap0[0]), apY=float(ap0[1] + da),
              scX=float(sc0[0]), scY=float(sc0[1] + da))
        r2 = t.wait(PANEL_WAIT_S, why="panel refresh")["readouts"]
        T2 = float(r2["gunTransmission"])
        if T2 < 0.98:
            gs_fin = gs0 - np.array([hx, -hy])
        else:
            gs_fin = gs_try
        d_ap2 = _meter(r2, "apMeta") * a1 / AP_K
        d_sc2 = _meter(r2, "scMeta") * p1 / SC_K
        P = np.array(_trilat(d_ap0, d_ap1, d_ap2, da))      # = ap0 + P0
        tol_sc0 = 0.06 * float(ro0["pixel"]) * 1e6 / SC_K   # the meter shows one decimal of a pixel
        Sc = np.array(_bilat(d_sc0, d_sc1, d_sc2, da, tol_sc0)) if np.isfinite(d_sc0) else np.array(_trilat(d_sc0, d_sc1, d_sc2, da))
        if not np.all(np.isfinite(Sc)):
            Sc = np.array(_trilat(d_sc0, d_sc1, d_sc2, da))
        ok_ap, ok_sc = bool(np.all(np.isfinite(P))), bool(np.all(np.isfinite(Sc)))
        ap_fin = ap0 - P if ok_ap else ap0
        sc_fin = sc0 - Sc if ok_sc else sc0
        t.overlap = False                                    # see ``prepare``: this write must land before the next wait
        t.set(why="source, aperture and stigmator center aligned; working magnification", gsX=float(gs_fin[0]),
              gsY=float(gs_fin[1]), apX=float(np.clip(ap_fin[0], -1, 1)), apY=float(np.clip(ap_fin[1], -1, 1)),
              scX=float(np.clip(sc_fin[0], -1, 1)), scY=float(np.clip(sc_fin[1], -1, 1)), xover=False, mag=float(mag))
        self.info = dict(T0=T0, T1=T1, T2=T2, G0=G0.tolist(), GS=(gs0 - gs_fin).tolist(), P=P.tolist(), SC=Sc.tolist(),
                         d_ap=[d_ap0, d_ap1, d_ap2], d_sc=[d_sc0, d_sc1, d_sc2], flipped=bool(T2 < 0.98), wd=wd_m,
                         focus=focus, start=c0)
        tr.decision("prepare", "column aligned from read-outs", **{k: v for k, v in self.info.items() if k != "start"})
        return self.info

    # ---- moving and imaging ------------------------------------------------------------------------------------

    def goto(self, x: float | None = None, z: float | None = None, mag: float | None = None, y: float | None = None,
             why: str = "", **extra: Any) -> None:
        """Point at specimen (x, z) [um]; optionally change magnification, focus plane ``y`` [um] and other controls. One write."""
        v: dict[str, Any] = dict(extra)
        if x is not None:
            v["stageX"] = float(np.clip(-x, -600, 600)) * 1e-6
        if z is not None:
            v["stageY"] = float(np.clip(-z, -600, 600)) * 1e-6
        if mag is not None:
            v["mag"] = float(mag)
        if "wd" in v:
            self.wd = float(v["wd"])
        if y is not None or "wd" in v:
            self.focus_y = self.focus_y if y is None else y
            v["focus"] = self.wd - (SURFACE_UM + self.focus_y) * 1e-6
        self.t.set(why=why or "move", **v)

    def restore(self, why: str = "") -> bool:
        """Write every control of this run again (one write) if the gun transmission says the column lost its
        alignment. Returns True when a write was made.

        Seen on the competition server on Dec 15, twice: after a stalled call (an engine wait of 85 s, connection
        drops) the session came back with the stage, magnification and detector as set but with the gun
        transmission at its start value and a larger probe: the alignment controls had gone back to their start
        values. Frames then carry 1 % of the beam current, and an answer would be judged on a blurred view.
        """
        T = self.t.ro.get("gunTransmission")
        if T is None or float(T) >= T_MIN or not self.info:
            return False
        vals = {k: v for k, v in self.t.sent.items() if k not in ("xover",)}
        self.t.trace.decision("scope", "gun transmission dropped: all controls written again", T=float(T), why=why, n=len(vals))
        self.restores = getattr(self, "restores", 0) + 1
        self.t.set(why="controls restored after the column lost its alignment", **vals)
        return True

    def undrift(self, drift_um: float, why: str = "") -> bool:
        """Clear a charge drift: the 'home' action zeroes it, a far move at high magnification leaves the charge
        behind (the instrument forgets the charge of an area when the stage moves by several fields of view), and
        one write puts every control of this run back. One action, two writes, 0.1 s. False when the challenge
        does not allow 'home'.

        Without this the drift stays for the rest of a run (it decays by 4 % a second) and every position read
        from a frame is off by it."""
        t = self.t
        if self._actions is None:
            try:
                self._actions = list(t.schema().get("actions") or [])
            except Exception as e:
                self._actions = []
                t.trace.decision("scope", "the schema could not be read", error=repr(e)[:160])
        if "home" not in self._actions:
            t.trace.decision("scope", "charge drift, and 'home' is not allowed here: the drift stays", drift_um=drift_um, why=why)
            return False
        vals = {k: v for k, v in t.sent.items() if k not in ("xover",)}
        sx, sy = float(t.controls["stageX"]), float(t.controls["stageY"])
        far = lambda q: q - 3e-4 if q > 0 else q + 3e-4
        t.trace.decision("scope", "charge drift: cleared with home and a far move at high magnification", drift_um=drift_um, why=why)
        ov, t.overlap = t.overlap, False
        try:
            t.act("home", why="charge drift cleared")
            t.set(why="far move at high magnification: the charge stays behind", mag=20000.0, stageX=far(sx), stageY=far(sy))
            t.wait(0.1, why="one engine step for the move")
            t.set(why="controls of this run written again after home", **vals)
        finally:
            t.overlap = ov
        self.drift_cleared += 1
        return True

    def grab(self, why: str = "", frames: float = 1.0, _again: int = 0, _drift: int = 0) -> Frame:
        img, ro = self.t.frame(why=why, frames=frames)
        d = charge_drift_um(ro)
        self.drift_seen_um = max(self.drift_seen_um, d)
        if self.drift_max_um is not None and d > self.drift_max_um and _drift < 2 and self.undrift(d, why):
            return self.grab(why + " (drift cleared)", frames, _again, _drift + 1)
        if _again < 2 and self.info and float(ro.get("gunTransmission", 1.0) or 0.0) < T_MIN:
            if _again == 0:
                self.restore(why)
            else:                                    # writing the controls again was not enough: align from read-outs
                c = self.t.controls
                self.t.trace.decision("scope", "still no beam: column aligned again from read-outs")
                self.prepare(-float(c["stageX"]) * 1e6, -float(c["stageY"]) * 1e6, float(c["mag"]), y=self.focus_y,
                             detector=str(c.get("detector", "bse")), hv=float(c["hv"]), spot=float(c["spot"]),
                             dwell=float(c["dwell"]), contrast=float(c.get("contrast", 22.0)),
                             brightness=float(c.get("brightness", -4.0)), wd=float(c["wd"]), res=str(c.get("res", "1024x768")),
                             stig=(float(c.get("stigX", 0.0)), float(c.get("stigY", 0.0))))
            return self.grab(why + " (again)", frames, _again + 1, _drift)
        self._settled_at = (self.t.usage.actions, self.t.usage.waits)
        c = self.t.controls
        fs = ph.field_scale(float(c["wd"]), float(c["focus"]))
        img = np.asarray(img, np.float32)
        pix = ph.DISPLAY_W_M / float(c["mag"]) / img.shape[1] * 1e6 * fs
        return Frame(img, float(c["stageX"]) * 1e6, float(c["stageY"]) * 1e6, pix, float(c["mag"]),
                     {"why": why, "T": ro.get("gunTransmission"), "charging": ro.get("charging"), "drift_um": d,
                      "stageMeta": (ro.get("panel") or {}).get("stageMeta"), "hv": c.get("hv"), "spot": c.get("spot")})

    # ---- astigmatism ----------------------------------------------------------------------------------------------

    def stigmate(self, h: float = 0.3, why: str = "", apply: bool = True, frames: float = 1.0, first: Frame | None = None,
                 weak_modes: int = 0, wide: bool = False) -> dict:
        """Measure the column's astigmatism on the scene in view and cancel it with the stigmators.

        Three frames, at the present stigmator setting and with X and then Y moved by ``h``; the scene must be
        in focus and have some fine structure. Two writes for the probes; the third (the correction) is made
        here unless ``apply`` is false, in which case the caller adds ``result["set"]`` to its next write.

        ``weak_modes``: when the fit finds fewer Fourier modes than this (or none), two more frames are taken with
        X and Y moved by ``-h`` and all five are fitted. A fine lattice under a large astigmatism is blurred away
        in all three frames when the steps happen to lead away from the canceling setting, and the fit then works
        on noise (cone-angle, local page, pitch 0.32 um and |A0| 0.64: 40 modes, estimate off by 0.52).

        ``wide``: the fit searches |A0| <= 0.75 and stops at that edge when the astigmatism is larger. With ``wide``
        an estimate of STIG_EDGE or more is fitted again over |A0| <= STIG_WIDE (same frames), and a pass that starts
        from stigmators already that far out uses the wide range at once. For scenes with structure in every
        direction (the pillar lattice: estimates within 0.05 of a hidden 0.6 to 1.0). NOT for the particle tasks:
        on a ball's rim the estimate is poor either way and the wide range finds false minima more often (40 local
        seeds at 0.6 to 1.0: median error 0.25 at the edge, 0.33 wide; the size comes out exact with both).
        """
        t = self.t
        c = t.controls
        s0 = (float(c.get("stigX", 0.0)), float(c.get("stigY", 0.0)))
        hx, hy = stig_steps(s0, h)
        stigs = [s0, (s0[0] + hx, s0[1]), (s0[0], s0[1] + hy)]
        # ``first``: a frame of this scene already taken with the present settings (it saves one frame)
        imgs = [first if first is not None else self.grab(why or "astigmatism probe 0", frames)]
        t.set(why="astigmatism probe 1", stigX=stigs[1][0], stigY=stigs[1][1])
        imgs.append(self.grab("astigmatism probe 1", frames))
        t.set(why="astigmatism probe 2", stigX=stigs[2][0], stigY=stigs[2][1])
        imgs.append(self.grab("astigmatism probe 2", frames))
        c = t.controls
        f0 = imgs[0]
        alpha = ph.alpha_rad(float(c["spot"]), float(c["wd"]))
        c_px = 150.0 * alpha / f0.pix
        spot_px = 0.5 * ph.probe_m(float(c["spot"]), float(c["wd"]), float(c["hv"])) * 1e6 / f0.pix
        from . import vision as vi
        # a stigmator setting already this far out says the astigmatism is large: the wide range from the start
        a_max = STIG_WIDE if wide and float(np.hypot(*s0)) >= STIG_EDGE else 0.75
        r = vi.astig_fit([f.img for f in imgs], stigs, c_px, spot_px, a_max=a_max)
        if weak_modes and (not r.get("ok") or r.get("modes", 0) < weak_modes):
            weak = {k: r.get(k) for k in ("ok", "A0", "modes")}
            for j, sj in enumerate(((s0[0] - hx, s0[1]), (s0[0], s0[1] - hy))):
                sj = (float(np.clip(sj[0], -1.0, 1.0)), float(np.clip(sj[1], -1.0, 1.0)))
                stigs.append(sj)
                t.set(why=f"astigmatism probe {3 + j} (too little structure in the first three)", stigX=sj[0], stigY=sj[1])
                imgs.append(self.grab(f"astigmatism probe {3 + j}", frames))
            r = vi.astig_fit([f.img for f in imgs], stigs, c_px, spot_px, a_max=a_max)
            t.trace.decision("stigmate", "too little structure in three frames: five fitted", three=weak,
                             five={k: r.get(k) for k in ("ok", "A0", "modes")})
        if wide and r.get("ok") and a_max < STIG_WIDE and (float(np.hypot(*r["A0"])) >= STIG_EDGE
                                                           or float(r.get("cost") or 0.0) > STIG_COST):
            edge = {k: r.get(k) for k in ("A0", "cost", "modes")}
            w = vi.astig_fit([f.img for f in imgs], stigs, c_px, spot_px, a_max=STIG_WIDE)
            if w.get("ok") and (float(edge["cost"] or 0.0) <= STIG_COST or float(w.get("cost") or 1e9) < edge["cost"]):
                r = w
                r["first_cost"] = edge["cost"]
                t.trace.decision("stigmate", "estimate at the edge of the fit's range, or a large misfit: fitted again over a wider one",
                                 first=edge, wide={k: r.get(k) for k in ("A0", "cost", "modes")})
        r.update(c_px=c_px, spot_px=spot_px, stigs=stigs, frames=imgs)
        if r.get("ok"):
            a = np.clip(np.array(r["A0"]), -1, 1)
            r["set"] = {"stigX": float(-a[0]), "stigY": float(-a[1])}
        else:
            r["set"] = {"stigX": s0[0], "stigY": s0[1]}
        t.trace.decision("stigmate", "astigmatism from three frames", **{k: v for k, v in r.items() if k not in ("frames",)})
        if apply:
            t.set(why="astigmatism canceled", **r["set"])
        self.astig = {k: v for k, v in r.items() if k != "frames"}
        return r

    # ---- answers -------------------------------------------------------------------------------------------------

    def _settle(self) -> None:
        """Let the instrument take up the last write before an answer is judged.

        The judge looks at the state of the engine, which only advances during a wait: an answer sent straight
        after a move is judged on the view before the move (seen on the local page: "target not in the field of view").
        """
        u = self.t.usage
        if getattr(self, "_settled_at", None) != (u.actions, u.waits) or self.t.unseen_stall:
            self.t.wait(0.1, why="settle before the answer")
        if self.restore("before the answer"):        # the answer is judged on the view: it must be sharp and lit
            self.t.wait(0.1, why="settle before the answer")

    def submit_xz(self, x: float, z: float, why: str = "") -> dict:
        self._settle()
        return self.t.submit(why=why, x=float(-x * 1e-6), y=float(-z * 1e-6))

    def submit_value(self, value: float, why: str = "") -> dict:
        self._settle()
        return self.t.submit(why=why, value=float(value))
