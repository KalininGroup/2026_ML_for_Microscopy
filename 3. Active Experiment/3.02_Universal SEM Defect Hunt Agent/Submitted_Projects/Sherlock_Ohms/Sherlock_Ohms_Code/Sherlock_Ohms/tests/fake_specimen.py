"""Offline fake SEM for the five Defect Hunt practice tasks (dry runs of hunt_<task>.py). NEVER contacts a server.

    import sys; sys.path.insert(0, 'tests')
    from fake_specimen import make_client
    cli = make_client('pad-crack', seed=1)          # 'pad-crack' 'track-crack' 'track-short' 'gap-particle' 'cone-angle'
    summary = hunt_pad_crack.solve(cli, submit=True) # whatever the solver's entry point is
    sem = cli.last                                  # the FakeSpecimenSEM that ran (or cli.open[<id>])
    sem.submissions[-1]['result']                   # verdict dict: correct, reason, debug{dist_um, size_px, ...}
    sem.truth()                                     # stage (x, y) that centres the target / theta for cone-angle
    sem.world.target                                # dict with the hidden defect (sample coordinates, size, kind)

Client: challenges() lists 'try-hunt-<task>' (status 'available', budget 1200 s / 420 actions / 3 answers) and the
scored 'hunt-<task>' (starting the scored id raises AssertionError: tests fail loudly). challenge(id) gives the
real brief / answer_format (tolerance) / locked list. start(practice) -> session with .challenge == {'id': ...};
a second start resumes the open session. session(specimen, seed) -> sandbox (challenge None, no answers).
sessions() lists open sessions (for hunt_common.SafeSession.verify).

Session (subclass of tests/fake_live.FakeLiveSEM, same column physics): schema() in the list form
{'controls': [{'key', 'value', 'min', 'max' | 'options'}...], 'actions': [...]} with the LIVE ranges (contrast 0..100,
brightness -50..50, rot 0..2pi, tilt 0..pi/4, stage +-0.6 mm, res 1024x768..16x12, detector etd/bse/inlens/lvd,
bsX/bsY beam shift +-25 um, scX/scY stig centring, wd 3..30 mm); get, set (clamped; returns applied), act (photo,
zeroStig, beamShiftReset, home, freeze, resume; auto* raises), wait (the instrument clock; renders a fresh frame
once a full frame time has passed since the last write), readouts (t, mag, hfw, pixel, focus, frameTime, stage
{x, y, wd, tilt, rot}, probeCurrent, gunTransmission, charging, touchAlarm, scan {frame, progress, frozen, capture,
tv}, panel {gunMeta, apMeta, scMeta, ...}), state (readouts, controls, run {time_used, actions_used, ...}),
image (uint16 1024x768, low res block-repeated), acquire, submit, give_up, close.

Physics (same rules as fake_live): blur = defocus * alpha (+ astigmatism from stig error), defocus = focus -
best_focus where best_focus = wd + dz0 - surface height at the field centre (seeded slope over the stage + stage
tilt term), so the focus changes when you move far; shot noise from probe current * dwell; charging (row streaks +
offset, readouts['charging']) above 3e-4 C/m^2 per native pixel; gun tilt/shift -> transmission -> current; aperture
-> wobble px; scX/scY -> scMeta px. Geometry: stage moves rotated with the stage rotation (couple_rot), image =
srot @ diag(1, cos tilt) @ rot(rot) @ (sample + stage) - beamshift. SE edge effect (bright rims on topographic
steps, width ~ interaction range, grows with kV) on etd/inlens/lvd, weak on bse.

Verdict for a locate (submit(x=, y=)): correct iff dist <= tolerance AND target fully in view AND target size
>= 15 px AND sharp. Sharp: blur sigma (largest axis, 1024-px image pixels) <= limit, SHARP_RULE 'min' (default,
strict): min(0.12 * size_px, 1.5); 'or': max(...) like fake_live. Measure (submit(value=)): |v - truth| / truth <=
0.10. Each verdict has 'debug' (dist_um, size_px, sigma_px, sharp_limit_px, in_view, offset_px, rel_err...).
3 answers per run; a correct answer closes the run (status 'solved').

The worlds are PROCEDURAL look-alikes of the sandbox captures in hunt_runs/specimens/*.npz (layout positions
measured there), not the real simulator; the specimen origin is jittered by +-LAYOUT_JITTER per seed so a solver
cannot rely on absolute positions. See the __main__ block / tests/test_fake_specimen.py for rendering checks.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_sem import W, H, K_HFW, rot, _Listed  # noqa: E402
from fake_live import FakeLiveSEM, CHARGE_DOSE, E  # noqa: E402

SHARP_RULE = 'min'
LAYOUT_JITTER = 25e-6
TASKS = ('pad-crack', 'track-crack', 'track-short', 'gap-particle', 'cone-angle')
RES_ALL = ['1024x768', '512x384', '256x192', '128x96', '64x48', '32x24', '16x12']
UM = 1e-6

_BRIEFS = {
    'pad-crack': ('Cracked pad', 'soimems', 'locate', 1.5e-6,
                  'Find the middle of a narrow crack in a gold contact pad on the MEMS sensor. Report stage X and Y '
                  'in metres, within 1.5 \u00b5m of the centre.'),
    'track-crack': ('Open track', 'asic', 'locate', 0.6e-6,
                    'Find the centre of a complete break in a wire on the fourth metal layer (M4). Look in the '
                    'stepped window on the chip. A surface scratch does not count. Report stage X and Y in metres, '
                    'within 0.6 \u00b5m of the centre.'),
    'track-short': ('Short circuit', 'asic', 'locate', 0.6e-6,
                    'Find the centre of a metal particle that connects two neighbouring wires on the third metal '
                    'layer (M3). Look in the stepped window on the chip. Report stage X and Y in metres, within '
                    '0.6 \u00b5m of the centre.'),
    'gap-particle': ('Electrode gap', 'soimems', 'locate', 0.45e-6,
                     'Find the centre of a particle smaller than 1 \u00b5m in a gap between the fingers of the MEMS '
                     'sensor. Report stage X and Y in metres, within 0.45 \u00b5m of the centre.'),
    'cone-angle': ('Pillar taper', 'metalens', 'measure', 0.1,
                   'Measure the angle between the pillar sidewall and the vertical in radians. Use the test area '
                   'beside the metalens. The pillars are 0.6 \u00b5m tall. Maximum relative error is 10%.'),
}
_TAIL = (' Keep the target in view, magnified and sharp. The stage starts off centre, tilted and rotated. The column '
         'is misaligned and the image is out of focus. Watch for dust and other defects. Automatic corrections are '
         'off. Practice only. You have 1,200 simulated seconds, 420 actions and three answers per run. Restart for a '
         'new sample. Check the verdict. Practice always gives zero points.')
# real start controls of the practice runs (hunt_runs/specimens/try-hunt-<task>.npz meta brief.start.controls)
_START = {
    'pad-crack': dict(stageX=0.000163144546, stageY=0.000334115966, rot=5.257630620858, tilt=0.467929310442,
                      srot=-1.130517826007, wd=0.011087153599, focus=0.011427725818, bsX=1.503585e-05,
                      bsY=-8.303815e-06, stigX=0.020005813719, stigY=0.003654213301, mag=1350, spot=5, hv=6000,
                      dwell=1.5e-06, brightness=4, contrast=60, detector='bse', res='1024x768'),
    'gap-particle': dict(stageX=-0.000145030925, stageY=0.000331404764, rot=4.893572093998, tilt=0.48931676756,
                         srot=0.445452436318, wd=0.010962969478, focus=0.010482156044, bsX=-1.2782737e-05,
                         bsY=-9.316947e-06, stigX=-0.017186632822, stigY=0.014119129002, mag=880, spot=7, hv=7000,
                         dwell=1e-06, brightness=4, contrast=52, detector='etd', res='512x384'),
    'track-crack': dict(stageX=0.000215834213, stageY=0.000358401322, rot=4.502038715803, tilt=0.581285256616,
                        srot=-0.789926224418, wd=0.009363014167, focus=0.009655708282, bsX=1.4571332e-05,
                        bsY=-1.5237071e-05, stigX=0.004371090623, stigY=0.006258565066, mag=1060, spot=6, hv=3500,
                        dwell=1.5e-06, brightness=9, contrast=50, detector='bse', res='512x384'),
    'track-short': dict(stageX=-0.000297852142, stageY=-0.000273575131, rot=5.860312582505, tilt=0.38832258092,
                        srot=1.247479607604, wd=0.009488379279, focus=0.008906705397, bsX=1.0847761e-05,
                        bsY=9.928941e-06, stigX=-0.004299951194, stigY=-0.030381743678, mag=1120, spot=7, hv=6000,
                        dwell=1.5e-06, brightness=11, contrast=55, detector='etd', res='1024x768'),
    'cone-angle': dict(stageX=-0.000126916774, stageY=-0.000342047048, rot=5.794145271938, tilt=0.443253972071,
                       srot=-0.723866111871, wd=0.010729069248, focus=0.010127762439, bsX=-1.1182587e-05,
                       bsY=1.2311543e-05, stigX=0.013617943929, stigY=-0.002868933943, mag=1180, spot=7, hv=4500,
                       dwell=1e-06, brightness=10, contrast=52, detector='etd', res='1024x768'),
}
_LOCKED = ['autoBrightness', 'autoCB', 'autoContrast', 'autoFocus', 'autoLens', 'autoSource', 'autoStig',
           'autoStigCentre', 'clearHistory', 'load', 'misalign', 'seed', 'specimen', 'unload']


class FakeTwinError(RuntimeError):
    """Like semtwin.TwinError (status, code, detail)."""

    def __init__(self, status, code, detail):
        super().__init__(f'{status} {code}: {detail}')
        self.status, self.code, self.detail = status, code, detail


def brief(task):
    title, spec, kind, tol, text = _BRIEFS[task]
    cid = f'try-hunt-{task}'
    if kind == 'locate':
        fmt = {'type': 'locate', 'fields': [{'name': 'x', 'unit': 'm', 'description': 'stage X that centres the target'},
                                            {'name': 'y', 'unit': 'm', 'description': 'stage Y that centres the target'}],
               'tolerance': tol, 'tolerance_unit': 'm',
               'accepted_when': 'the position is within the tolerance of the target, and at submission the target is '
                                'in the field of view, at least 15 px across and sharp'}
    else:
        fmt = {'type': 'measure', 'fields': [{'name': 'value', 'unit': 'SI', 'description': 'the measured quantity, '
                                                                                            'see the brief'}],
               'tolerance': tol, 'tolerance_unit': 'relative',
               'accepted_when': 'the relative error of the value is within the tolerance'}
    return {'id': cid, 'title': f'Practice (0 points) \u00b7 {title}', 'brief': text + _TAIL, 'specimen': spec,
            'budget': {'time': 1200.0, 'dose': None, 'actions': 420, 'attempts': 3}, 'timing': 'wall',
            'answer': kind, 'clock': {'mode': 'simulated', 'scale': 1.0}, 'restart': True, 'answer_format': fmt,
            'scoring': {'formula': '0'}, 'locked': list(_LOCKED) + (['coat'] if spec == 'metalens' else []),
            'start': {'controls': dict(_START[task])}}


# =====================================================================================================================
# world: features in sample coordinates [m]; each feature paints (coverage, value, height) inside its bbox
# =====================================================================================================================

def _aa(sd, pix):
    """Anti-aliased coverage from a signed distance (positive inside)."""
    return np.clip(sd / pix + 0.5, 0.0, 1.0)


def _fold(pix, per):
    """0 when the period is well resolved, 1 when it is far below a pixel (use the area mean)."""
    return float(np.clip((pix / per - 0.25) / 0.35, 0.0, 1.0))


def _seg_dist(X, Y, pts):
    """Distance from (X, Y) to a polyline pts [(x, y), ...]."""
    d = np.full(X.shape, np.inf)
    for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0.0, 1.0)
        d = np.minimum(d, np.hypot(X - ax - t * vx, Y - ay - t * vy))
    return d


class SpecWorld:
    """Base: background + list of features. Subclasses build the layout and set self.target."""

    sub_val = 0.15
    charge_dose = CHARGE_DOSE      # [C/m^2 per native pixel] above this the sample charges

    def __init__(self, seed=0, jitter=LAYOUT_JITTER):
        self.rng = np.random.default_rng(seed)
        self.feats = []
        self.o = self.rng.uniform(-jitter, jitter, 2) if jitter else np.zeros(2)
        self.target = None
        self.decoys = []

    def P(self, x_um, y_um):
        """Layout point in um -> sample metres (with the seed's specimen offset)."""
        return self.o[0] + x_um * UM, self.o[1] + y_um * UM

    # ---- builders ---------------------------------------------------------------------------------------------------
    def add(self, bbox, fn):
        self.feats.append((bbox, fn))

    def rect(self, x0, y0, x1, y1, val, h=None, alpha=1.0):
        def fn(X, Y, pix):
            c = _aa(np.minimum(X - x0, x1 - X), pix) * _aa(np.minimum(Y - y0, y1 - Y), pix)
            return c * alpha, val, h
        self.add((x0, y0, x1, y1), fn)

    def disk(self, x, y, r, val, h=None, dome=0.0):
        def fn(X, Y, pix):
            d = np.hypot(X - x, Y - y)
            v = val if not dome else val + dome * (d / r) ** 4
            return _aa(r - d, pix), v, h
        self.add((x - r, y - r, x + r, y + r), fn)

    def polyline(self, pts, w, val, h=None, alpha=1.0):
        pts = [tuple(p) for p in pts]
        for a, b in zip(pts[:-1], pts[1:]):         # one capsule per segment: tight bboxes (fast at high mag)
            seg = [a, b]

            def fn(X, Y, pix, seg=seg):
                d = _seg_dist(X, Y, seg)
                c = _aa(w / 2 - d, pix) * min(1.0, w / pix + 0.15)
                return c * alpha, val, h
            self.add((min(a[0], b[0]) - w, min(a[1], b[1]) - w, max(a[0], b[0]) + w, max(a[1], b[1]) + w), fn)

    def cross(self, x, y, L, w, val, h=None):
        self.rect(x - L, y - w / 2, x + L, y + w / 2, val, h)
        self.rect(x - w / 2, y - L, x + w / 2, y + L, val, h)

    def grating(self, x0, y0, x1, y1, per, w, val, h=None, vertical=True, phase=0.0):
        """Lines of width w, period per, along y (vertical=True) or x, clipped to the rect."""
        def fn(X, Y, pix):
            t = (X - x0 - phase) if vertical else (Y - y0 - phase)
            dd = np.abs(np.mod(t, per) - per / 2)          # line centred at per/2 within each period
            c = _aa(w / 2 - dd, pix)
            f = _fold(pix, per)
            if f > 0:
                c = c * (1 - f) + (w / per) * f
            inside = _aa(np.minimum(X - x0, x1 - X), pix) * _aa(np.minimum(Y - y0, y1 - Y), pix)
            return c * inside, val, h
        self.add((x0, y0, x1, y1), fn)

    def hole_array(self, x0, y0, x1, y1, per, a, val, h=None):
        """Square holes of side a on a square lattice (proof-mass release holes)."""
        def fn(X, Y, pix):
            dx = np.abs(np.mod(X - x0, per) - per / 2)
            dy = np.abs(np.mod(Y - y0, per) - per / 2)
            c = _aa(a / 2 - dx, pix) * _aa(a / 2 - dy, pix)
            f = _fold(pix, per)
            if f > 0:
                c = c * (1 - f) + (a / per) ** 2 * f
            inside = _aa(np.minimum(X - x0 - per * 0.3, x1 - per * 0.3 - X), pix) * \
                _aa(np.minimum(Y - y0 - per * 0.3, y1 - per * 0.3 - Y), pix)
            return c * inside, val, h
        self.add((x0, y0, x1, y1), fn)

    def pillars(self, x0, y0, x1, y1, per, rt_fn, rb_fn, v_top, v_ring_in, v_ring_out, v_film, circle=None):
        """Truncated cones on a square lattice: top disc r < r_t (v_top), sidewall ring r_t..r_b (v_ring_in ->
        v_ring_out, linear), film elsewhere. rt_fn / rb_fn(cx, cy) give the radii per cell centre (arrays).
        ``circle`` = (cx, cy, R) clips to a disc instead of the rect."""
        def fn(X, Y, pix):
            ix = np.floor((X - x0) / per)
            iy = np.floor((Y - y0) / per)
            cx = x0 + (ix + 0.5) * per
            cy = y0 + (iy + 0.5) * per
            r = np.hypot(X - cx, Y - cy)
            rt, rb = rt_fn(cx, cy), rb_fn(cx, cy)
            ring_w = np.maximum(rb - rt, 1e-12)
            u = np.clip((r - rt) / ring_w, 0, 1)
            v_ring = v_ring_in + (v_ring_out - v_ring_in) * u
            c_top = _aa(rt - r, pix)
            c_all = _aa(rb - r, pix)
            v = v_film + (v_ring - v_film) * c_all
            v = v + (v_top - v) * c_top
            f = _fold(pix, per)
            if f > 0:
                a = per * per
                m_top = math.pi * rt ** 2 / a
                m_ring = math.pi * (rb ** 2 - rt ** 2) / a
                vm = v_film * (1 - m_top - m_ring) + v_top * m_top + 0.5 * (v_ring_in + v_ring_out) * m_ring
                v = v * (1 - f) + vm * f
            if circle is not None:
                inside = _aa(circle[2] - np.hypot(X - circle[0], Y - circle[1]), pix)
            else:
                inside = _aa(np.minimum(X - x0, x1 - X), pix) * _aa(np.minimum(Y - y0, y1 - Y), pix)
            return inside, v, None
        self.add((x0, y0, x1, y1), fn)

    def dust(self, n, region, rmin, rmax, vmin, vmax, h=0.4):
        x0, y0, x1, y1 = region
        for _ in range(n):
            x, y = self.rng.uniform(x0, x1), self.rng.uniform(y0, y1)
            self.disk(x, y, self.rng.uniform(rmin, rmax), self.rng.uniform(vmin, vmax), h)

    # ---- rendering --------------------------------------------------------------------------------------------------
    def render(self, A, t, k0, l0, nk, nl, pix):
        """(intensity, height) on grid k = k0..k0+nk-1 (columns), l = l0..+nl-1 (rows); sample = A @ (k, l) + t."""
        kk = np.arange(k0, k0 + nk, dtype=float)
        ll = np.arange(l0, l0 + nl, dtype=float)
        X = A[0, 0] * kk[None, :] + A[0, 1] * ll[:, None] + t[0]
        Y = A[1, 0] * kk[None, :] + A[1, 1] * ll[:, None] + t[1]
        out = np.full(X.shape, self.sub_val)
        T = np.zeros(X.shape)
        Ai = np.linalg.inv(A)
        for (x0, y0, x1, y1), fn in self.feats:
            cs = Ai @ (np.array([[x0, x1, x0, x1], [y0, y0, y1, y1]]) - t[:, None])
            a0 = max(int(math.floor(cs[0].min())) - 1 - k0, 0)
            a1 = min(int(math.ceil(cs[0].max())) + 2 - k0, nk)
            b0 = max(int(math.floor(cs[1].min())) - 1 - l0, 0)
            b1 = min(int(math.ceil(cs[1].max())) + 2 - l0, nl)
            if a0 >= a1 or b0 >= b1:
                continue
            c, v, h = fn(X[b0:b1, a0:a1], Y[b0:b1, a0:a1], pix)
            o = out[b0:b1, a0:a1]
            out[b0:b1, a0:a1] = o * (1 - c) + v * c
            if h is not None:
                To = T[b0:b1, a0:a1]
                T[b0:b1, a0:a1] = To * (1 - c) + h * c
        return out, T


# ---------------------------------------------------------------------------------------------------- soimems (MEMS)
class SoiMemsWorld(SpecWorld):
    """Layout from the sandbox capture (um, y down): die +-600, cavity x -206..260 y -191..238, proof mass with
    20-um release holes, comb fingers left/right, serpentine springs, 6 gold pads in a column at x=-520 plus one at
    (525, 22), traces, a fiducial cross."""

    sub_val = 0.16
    charge_dose = 3e-2             # conductive (sandbox: no charging even at 10000x, spot 3, 1 us)

    def __init__(self, seed=0, task='pad-crack', jitter=LAYOUT_JITTER):
        super().__init__(seed, jitter)
        rng, P = self.rng, self.P
        die = P(-600, -600) + P(600, 600)
        self.rect(*die, 0.27, 1.0)
        # gold pads (+ trace rings) and traces
        self.pads = [P(-520, -250 + 100 * k) for k in range(6)] + [P(525, 22)]
        half = 30 * UM
        x0, y0 = P(-520, -250)
        self.polyline([(x0, y0), P(-390, -250), P(-390, 22), P(-215, 22)], 8 * UM, 0.33, 1.2)
        self.polyline([P(525, 22), P(268, 22)], 8 * UM, 0.33, 1.2)
        for px, py in self.pads:
            self.rect(px - half - 4 * UM, py - half - 4 * UM, px + half + 4 * UM, py + half + 4 * UM, 0.30, 1.1)
            self.rect(px - half, py - half, px + half, py + half, 0.35, 1.4)
        # cavity and MEMS
        cav = P(-206, -191) + P(260, 238)
        self.rect(*cav, 0.10, -1.0)
        mx0, my0, mx1, my1 = P(-74, -92) + P(124, 139)
        self.rect(mx0, my0, mx1, my1, 0.30, 0.9)
        self.hole_array(mx0, my0, mx1, my1, 20 * UM, 7.5 * UM, 0.09, -1.0)
        # comb drives: rotor fingers from the mass, stator fingers from anchor bars; pitch 10 um, width 3 um, gap 2
        self.fingers = []                    # (x0, x1, yc, w) for rotor and stator fingers
        self.gaps = []                       # (x0, x1, yc, gap_w): overlap region between neighbouring fingers
        pitch, fw, ov = 10 * UM, 3 * UM, 50 * UM
        ys = np.arange(my0 + 8 * UM, my1 - 8 * UM, pitch)
        for side in (-1, 1):
            if side < 0:
                bar_x0, bar_x1 = P(-190, 0)[0], P(-178, 0)[0]
                rot_x0, rot_x1 = mx0 - ov - 15 * UM, mx0
                sta_x0, sta_x1 = bar_x1, mx0 - 12 * UM
            else:
                bar_x0, bar_x1 = P(232, 0)[0], P(244, 0)[0]
                rot_x0, rot_x1 = mx1, mx1 + ov + 15 * UM
                sta_x0, sta_x1 = mx1 + 12 * UM, bar_x0
            self.rect(bar_x0, my0 - 10 * UM, bar_x1, my1 + 10 * UM, 0.30, 0.9)
            for y in ys:
                self.rect(rot_x0, y - fw / 2, rot_x1, y + fw / 2, 0.31, 0.9)
                ys2 = y + pitch / 2
                if ys2 + fw / 2 < my1 - 4 * UM:
                    self.rect(sta_x0, ys2 - fw / 2, sta_x1, ys2 + fw / 2, 0.31, 0.9)
                    self.fingers += [(rot_x0, rot_x1, y, fw), (sta_x0, sta_x1, ys2, fw)]
                    gx0, gx1 = max(rot_x0, sta_x0), min(rot_x1, sta_x1)
                    self.gaps.append((gx0, gx1, y + pitch / 4, pitch / 2 - fw))
                    if ys2 + pitch < my1:
                        self.gaps.append((gx0, gx1, ys2 + pitch / 4, pitch / 2 - fw))
        # serpentine springs + anchors above / below the mass
        cxm = 0.5 * (mx0 + mx1)
        for sgn, yb in ((-1, my0), (1, my1)):
            for k in range(3):
                yy = yb + sgn * (12 + 9 * k) * UM
                self.polyline([(cxm - 75 * UM, yy), (cxm + 75 * UM, yy)], 3 * UM, 0.31, 0.9)
            self.rect(cxm - 4 * UM, yb + sgn * 40 * UM - 8 * UM, cxm + 4 * UM, yb + sgn * 40 * UM + 8 * UM, 0.31, 0.9)
            self.rect(cxm - 3 * UM, min(yb, yb + sgn * 12 * UM), cxm + 3 * UM, max(yb, yb + sgn * 12 * UM), 0.31, 0.9)
        self.cross(*P(436, -526), 12 * UM, 2.5 * UM, 0.4, 1.2)
        # dust everywhere (dim, 0.5-3 um) + some brighter specks
        self.dust(140, die, 0.4 * UM, 2.0 * UM, 0.30, 0.42)
        self.dust(25, die, 0.2 * UM, 0.6 * UM, 0.5, 0.7)
        getattr(self, '_' + task.replace('-', '_'), lambda: None)()

    def _pad_crack(self):
        rng = self.rng
        k = int(rng.integers(0, len(self.pads)))
        px, py = self.pads[k]
        L = rng.uniform(8, 18) * UM
        w = rng.uniform(0.25, 0.55) * UM
        ang = rng.uniform(0, math.pi)
        lim = 30 * UM - 0.5 * L * max(abs(math.cos(ang)), abs(math.sin(ang))) - 4 * UM
        cx, cy = px + rng.uniform(-lim, lim), py + rng.uniform(-lim, lim)
        n = 9
        s = np.linspace(-0.5, 0.5, n) * L
        jit = rng.normal(0, 0.25 * UM, n)
        jit[[0, -1]] = 0
        ux, uy = math.cos(ang), math.sin(ang)
        pts = [(cx + a * ux - j * uy, cy + a * uy + j * ux) for a, j in zip(s, jit)]
        self.polyline(pts, w, 0.06, 0.2)
        mid = (cx, cy)                                   # midpoint of the end points (= of the crack line)
        self.target = dict(kind='pad crack', xy=mid, size=L, length=L, width=w, angle=ang, pad=k, pts=pts)
        # decoys: a crack-like scratch on the die (not in a pad), particles on other pads, a pit
        dx, dy = self.P(-470, rng.uniform(-200, 200))
        self.polyline([(dx - 7 * UM, dy - 3 * UM), (dx + 7 * UM, dy + 2 * UM)], 0.4 * UM, 0.08, 0.6)
        self.decoys.append(dict(kind='die scratch', xy=(dx, dy)))
        for j in rng.choice([i for i in range(len(self.pads)) if i != k], 3, replace=False):
            qx, qy = self.pads[j]
            self.disk(qx + rng.uniform(-20, 20) * UM, qy + rng.uniform(-20, 20) * UM, rng.uniform(0.6, 2) * UM, 0.7,
                      1.8)
            self.decoys.append(dict(kind='particle on pad', pad=int(j)))
        j = int(rng.choice([i for i in range(len(self.pads)) if i != k]))
        qx, qy = self.pads[j]
        self.disk(qx + rng.uniform(-15, 15) * UM, qy + rng.uniform(-15, 15) * UM, 1.2 * UM, 0.12, 0.8)
        self.decoys.append(dict(kind='pit on pad', pad=j))

    def _gap_particle(self):
        rng = self.rng
        g = self.gaps[int(rng.integers(0, len(self.gaps)))]
        gx0, gx1, yc, gw = g
        d = rng.uniform(0.35, 0.9) * UM
        x = rng.uniform(gx0 + 3 * UM, gx1 - 3 * UM)
        y = yc + rng.uniform(-1, 1) * max(0.0, gw / 2 - d / 2 - 0.15 * UM)
        self.disk(x, y, d / 2, 0.80, 1.5, dome=0.1)
        self.target = dict(kind='gap particle', xy=(x, y), size=d, diameter=d, gap=g)
        # decoys: particles ON fingers (same size), a bigger one on the mass, one in an empty part of the cavity
        for _ in range(4):
            f = self.fingers[int(rng.integers(0, len(self.fingers)))]
            fx = rng.uniform(f[0] + 2 * UM, f[1] - 2 * UM)
            self.disk(fx, f[2] + rng.uniform(-0.6, 0.6) * UM, rng.uniform(0.2, 0.45) * UM, 0.78, 1.6)
            self.decoys.append(dict(kind='particle on finger', xy=(fx, f[2])))
        mx, my = self.P(25, 20)
        self.disk(mx + rng.uniform(-60, 60) * UM, my + rng.uniform(-80, 80) * UM, 1.5 * UM, 0.8, 1.6)
        self.decoys.append(dict(kind='particle on mass'))
        cx, cy = self.P(rng.uniform(-200, -100), rng.uniform(170, 230))
        self.disk(cx, cy, 0.4 * UM, 0.7, 0.0)
        self.decoys.append(dict(kind='particle in cavity', xy=(cx, cy)))


# ---------------------------------------------------------------------------------------------------- asic
class AsicWorld(SpecWorld):
    """Dark chip (+-600 um) with 2 x 8 bright bond pads (y = +-518, x = -451..451 step 129), a dot array, a cross and
    the stepped window x 300..540, y -250..150 um: five 48-um steps from left to right: M1 (horizontal lines, pitch
    1.4 um), M2 (vertical, 2.2), M3 (horizontal, 3.2), M4 (vertical, 5.0), top dielectric (no wires)."""

    sub_val = 0.05
    charge_dose = 8e-4             # sandbox: clean at 1000x (3e-4), streaks at 3000x (2.7e-3)
    LAYERS = {  # name: (band index, vertical, pitch um, width um, value)
        'M1': (0, False, 1.4, 0.7, 0.30),
        'M2': (1, True, 2.2, 1.1, 0.36),
        'M3': (2, False, 3.2, 1.6, 0.44),
        'M4': (3, True, 5.0, 2.4, 0.55),
    }
    BAND_VAL = (0.10, 0.11, 0.12, 0.13, 0.12)

    def __init__(self, seed=0, task='track-crack', jitter=LAYOUT_JITTER):
        super().__init__(seed, jitter)
        rng, P = self.rng, self.P
        chip = P(-600, -600) + P(600, 600)
        self.rect(*chip, 0.09, 1.0)
        for sy in (-518, 518):
            for k in range(8):
                x, y = P(-451 + 129 * k, sy)
                self.rect(x - 40 * UM, y - 40 * UM, x + 40 * UM, y + 40 * UM, 0.5 + 0.1 * rng.random(), 1.3)
                for _ in range(6):        # mottled pad texture (probe marks)
                    self.disk(x + rng.uniform(-30, 30) * UM, y + rng.uniform(-30, 30) * UM,
                              rng.uniform(4, 12) * UM, 0.4 + 0.25 * rng.random(), 1.3)
                tx = x + rng.uniform(-10, 10) * UM
                yy0, yy1 = (y + 45 * UM, y + 75 * UM) if sy < 0 else (y - 75 * UM, y - 45 * UM)
                self.rect(tx - 0.7 * UM, yy0, tx + 0.7 * UM, yy1, 0.2, 1.05)
        dx, dy = P(-20, -196)
        self.grating(dx - 20 * UM, dy - 20 * UM, dx + 20 * UM, dy + 20 * UM, 4 * UM, 2 * UM, 0.16, 1.05, True)
        self.cross(*P(-100, 303), 10 * UM, 2 * UM, 0.25, 1.1)
        # stepped window
        wx0, wy0, wx1, wy1 = P(300, -250) + P(540, 150)
        self.window = (wx0, wy0, wx1, wy1)
        self.rect(wx0 - 1.5 * UM, wy0 - 1.5 * UM, wx1 + 1.5 * UM, wy1 + 1.5 * UM, 0.22, 1.1)
        bw = (wx1 - wx0) / 5
        self.bands = {}
        for i in range(5):
            bx0 = wx0 + i * bw
            self.rect(bx0, wy0, bx0 + bw, wy1, self.BAND_VAL[i], -0.5 + 0.25 * i)
        for name, (i, vert, per, w, val) in self.LAYERS.items():
            bx0 = wx0 + i * bw
            box = (bx0 + 1.0 * UM, wy0 + 1.0 * UM, bx0 + bw - 1.0 * UM, wy1 - 1.0 * UM)
            ph = float(rng.uniform(0, per * UM))
            self.grating(*box, per * UM, w * UM, val, -0.5 + 0.25 * i + 0.15, vertical=vert, phase=ph)
            self.bands[name] = dict(box=box, vertical=vert, pitch=per * UM, width=w * UM, value=val, phase=ph,
                                    base=self.BAND_VAL[i], height=-0.5 + 0.25 * i)
        self.dust(120, chip, 0.4 * UM, 2.0 * UM, 0.15, 0.3)
        self.dust(30, (wx0, wy0, wx1, wy1), 0.15 * UM, 0.5 * UM, 0.35, 0.6)
        getattr(self, '_' + task.replace('-', '_'), lambda: None)()

    def wire_centres(self, name):
        b = self.bands[name]
        x0, y0, x1, y1 = b['box']
        per = b['pitch']
        start = (x0 if b['vertical'] else y0) + b['phase']
        lo, hi = (x0, x1) if b['vertical'] else (y0, y1)
        c = start + per / 2 + per * np.arange(-2, int((hi - lo) / per) + 3)
        return c[(c - b['width'] / 2 > lo + 0.2 * UM) & (c + b['width'] / 2 < hi - 0.2 * UM)]

    def _track_crack(self):
        rng = self.rng
        b = self.bands['M4']
        x0, y0, x1, y1 = b['box']
        cs = self.wire_centres('M4')
        k = int(rng.integers(1, len(cs) - 1))
        xc = cs[k]
        yc = rng.uniform(y0 + 25 * UM, y1 - 25 * UM)
        gap = rng.uniform(0.4, 1.0) * UM
        w = b['width']
        self.rect(xc - w / 2 - 0.3 * UM, yc - gap / 2, xc + w / 2 + 0.3 * UM, yc + gap / 2, b['base'], b['height'])
        self.target = dict(kind='M4 open', xy=(xc, yc), size=max(gap, w), gap=gap, wire_x=xc, wire_index=k)
        # decoy 1: surface scratch across several wires (wires stay continuous, scratch is a shallow dark line)
        sy = rng.uniform(y0 + 20 * UM, y1 - 20 * UM)
        while abs(sy - yc) < 15 * UM:
            sy = rng.uniform(y0 + 20 * UM, y1 - 20 * UM)
        ang = rng.uniform(-0.5, 0.5)
        L = rng.uniform(15, 30) * UM
        sx = rng.uniform(x0 + 5 * UM, x1 - 5 * UM)
        self.polyline([(sx - L / 2 * math.cos(ang), sy - L / 2 * math.sin(ang)),
                       (sx + L / 2 * math.cos(ang), sy + L / 2 * math.sin(ang))], 0.5 * UM, 0.2, None, alpha=0.55)
        self.decoys.append(dict(kind='surface scratch', xy=(sx, sy)))
        # decoy 2: a partial notch (half the width) in another M4 wire
        k2 = int(rng.choice([i for i in range(len(cs)) if abs(i - k) > 1]))
        ny = rng.uniform(y0 + 20 * UM, y1 - 20 * UM)
        self.rect(cs[k2] + 0.05 * UM, ny - 0.4 * UM, cs[k2] + w / 2 + 0.3 * UM, ny + 0.4 * UM, b['base'], b['height'])
        self.decoys.append(dict(kind='M4 notch (not complete)', xy=(cs[k2], ny)))
        # decoy 3: a complete break in an M2 wire (wrong layer)
        c2 = self.wire_centres('M2')
        b2 = self.bands['M2']
        x = c2[int(rng.integers(1, len(c2) - 1))]
        y = rng.uniform(b2['box'][1] + 20 * UM, b2['box'][3] - 20 * UM)
        self.rect(x - b2['width'], y - 0.35 * UM, x + b2['width'], y + 0.35 * UM, b2['base'], b2['height'])
        self.decoys.append(dict(kind='M2 open (wrong layer)', xy=(x, y)))

    def _track_short(self):
        rng = self.rng
        b = self.bands['M3']
        x0, y0, x1, y1 = b['box']
        cs = self.wire_centres('M3')
        k = int(rng.integers(1, len(cs) - 2))
        yc = 0.5 * (cs[k] + cs[k + 1])
        xc = rng.uniform(x0 + 6 * UM, x1 - 6 * UM)
        gapw = b['pitch'] - b['width']
        d = gapw + rng.uniform(0.6, 1.4) * UM
        self.disk(xc, yc, d / 2, 0.78, b['height'] + 0.6, dome=0.08)
        self.target = dict(kind='M3 bridge', xy=(xc, yc), size=d, diameter=d, wires=(k, k + 1))
        # decoys: dust on one M3 wire (does not bridge), a bridge in M1 and in M4 (wrong layers)
        for _ in range(3):
            j = int(rng.integers(0, len(cs)))
            x = rng.uniform(x0 + 4 * UM, x1 - 4 * UM)
            self.disk(x, cs[j], 0.35 * b['width'], 0.75, b['height'] + 0.5)
            self.decoys.append(dict(kind='dust on one M3 wire', xy=(x, cs[j])))
        for name in ('M2', 'M4'):
            bb = self.bands[name]
            c = self.wire_centres(name)
            j = int(rng.integers(1, len(c) - 2))
            xm = 0.5 * (c[j] + c[j + 1])
            y = rng.uniform(bb['box'][1] + 20 * UM, bb['box'][3] - 20 * UM)
            dd = bb['pitch'] - bb['width'] + 0.8 * UM
            self.disk(xm, y, dd / 2, 0.78, bb['height'] + 0.6)
            self.decoys.append(dict(kind=f'{name} bridge (wrong layer)', xy=(xm, y)))


# ---------------------------------------------------------------------------------------------------- metalens
class MetalensWorld(SpecWorld):
    """Chip +-500 um, crosses at the corners and at (-265, 245), the metalens disc (centre (22, -22), r 166 um,
    pillar zone rings) and the 60-um test square at (263, -47) with tapered pillars: height 0.6 um, top radius r_t,
    foot radius r_b = r_t + h tan(theta). self.target['theta'] is the answer."""

    sub_val = 0.06
    charge_dose = 3e-4             # insulator (sandbox: streaks from ~1000x at spot 3, 1 us)
    H_PILLAR = 0.6e-6

    def __init__(self, seed=0, task='cone-angle', jitter=LAYOUT_JITTER, theta=None):
        super().__init__(seed, jitter)
        rng, P = self.rng, self.P
        chip = P(-500, -500) + P(500, 500)
        self.rect(*chip, 0.11, 1.0)
        for x, y in ((-465, -465), (465, -465), (-465, 465), (465, 465), (-265, 245)):
            self.cross(*P(x, y), 12 * UM, 2.5 * UM, 0.3, 1.2)
        # metalens: cylinders (no taper) whose radius follows Fresnel zones
        lx, ly = P(22, -22)
        R = 166 * UM
        lp = 0.45 * UM
        lf = 415e-12

        def r_lens(cx, cy):
            rho2 = (cx - lx) ** 2 + (cy - ly) ** 2
            return lp * (0.16 + 0.12 * (1 + np.cos(math.pi * rho2 / lf)) / 2)
        self.pillars(lx - R, ly - R, lx + R, ly + R, lp, r_lens, r_lens, 0.62, 0.62, 0.62, 0.30, circle=(lx, ly, R))
        # test area
        th = float(rng.uniform(0.06, 0.30)) if theta is None else float(theta)
        per = float(rng.uniform(0.55, 0.85)) * UM
        rt = float(rng.uniform(0.07, 0.13)) * UM
        rb = rt + self.H_PILLAR * math.tan(th)
        if rb > 0.42 * per:
            per = rb / 0.42
        tx, ty = P(263, -47)
        hs = 30 * UM
        self.rect(tx - hs - 1 * UM, ty - hs - 1 * UM, tx + hs + 1 * UM, ty + hs + 1 * UM, 0.3, 1.0)
        self.pillars(tx - hs, ty - hs, tx + hs, ty + hs, per, lambda cx, cy: rt, lambda cx, cy: rb,
                     0.50, 0.92, 0.72, 0.30)
        self.target = dict(kind='pillar taper', theta=th, value=th, xy=(tx, ty), pitch=per, r_top=rt, r_foot=rb,
                           height=self.H_PILLAR, size=60 * UM)
        # defects in the test area: a few missing pillars (film) and dust on pillars
        for _ in range(4):
            ix, iy = rng.integers(2, int(2 * hs / per) - 2, 2)
            cx, cy = tx - hs + (ix + 0.5) * per, ty - hs + (iy + 0.5) * per
            self.disk(cx, cy, rb + 0.02 * UM, 0.30)
            self.decoys.append(dict(kind='missing pillar', xy=(cx, cy)))
        self.dust(8, (tx - hs, ty - hs, tx + hs, ty + hs), 0.08 * UM, 0.3 * UM, 0.7, 0.9, 1.5)
        self.dust(120, chip, 0.4 * UM, 2.0 * UM, 0.18, 0.3)


WORLDS = {'pad-crack': SoiMemsWorld, 'gap-particle': SoiMemsWorld, 'track-crack': AsicWorld,
          'track-short': AsicWorld, 'cone-angle': MetalensWorld}


# =====================================================================================================================
# session
# =====================================================================================================================

class FakeSpecimenSEM(FakeLiveSEM):
    """Practice session for one task. ``start``: start controls (default = randomised around the live ones)."""

    BUDGET_T, BUDGET_A, ATTEMPTS = 1200.0, 420, 3

    def __init__(self, world, task, challenge=None, seed=0, start=None, enforce_budget=True):
        rng = np.random.default_rng(seed + 991)
        st = dict(start or _START[task])
        super().__init__(world, challenge, seed=seed, wd=st['wd'], focus0=st['focus'], start_mag=float(st['mag']),
                         stage0=(st['stageX'], st['stageY']), theta=st['rot'], tilt=st['tilt'], srot=st['srot'],
                         dz=float(rng.uniform(-150e-6, 40e-6)))
        self.task = task
        self.answer_kind = _BRIEFS[task][2]
        self.tol = _BRIEFS[task][3]
        self.enforce_budget = enforce_budget
        self.slope = rng.uniform(-0.08, 0.08, 2)             # surface height slope over the stage
        self.sc0 = tuple(rng.uniform(-0.25, 0.25, 2))        # stig-centring optimum (scMeta)
        self.c = {'hv': float(st['hv']), 'mag': float(st['mag']), 'focus': st['focus'], 'spot': float(st['spot']),
                  'dwell': st['dwell'], 'contrast': float(st['contrast']), 'brightness': float(st['brightness']),
                  'stigX': st['stigX'], 'stigY': st['stigY'], 'gtX': 0.0, 'gtY': 0.0, 'gsX': 0.0, 'gsY': 0.0,
                  'apX': 0.0, 'apY': 0.0, 'bsX': st['bsX'], 'bsY': st['bsY'], 'scX': 0.0, 'scY': 0.0,
                  'srot': st['srot'], 'stageX': st['stageX'], 'stageY': st['stageY'], 'wd': st['wd'],
                  'rot': st['rot'], 'tilt': st['tilt'], 'rsize': 25.0, 'wobble': False, 'xover': False,
                  'smodX': False, 'smodY': False, 'tvScan': False, 'reduced': False, 'detector': st['detector'],
                  'res': st['res']}
        self.scan_pos = 0.0
        self.photo_until = None
        self.frozen = False
        self.status = 'open'
        self.wd = st['wd']

    # ---- schema / controls ----------------------------------------------------------------------------------------
    def schema(self):
        L = 0.6e-3
        rng = dict(hv=(1000, 30000), mag=(100, 500000), focus=(0.0015, 0.04), spot=(1, 10), dwell=(1e-7, 1e-5),
                   contrast=(0, 100), brightness=(-50, 50), stigX=(-1, 1), stigY=(-1, 1), gtX=(-1, 1), gtY=(-1, 1),
                   gsX=(-1, 1), gsY=(-1, 1), apX=(-1, 1), apY=(-1, 1), bsX=(-25e-6, 25e-6), bsY=(-25e-6, 25e-6),
                   scX=(-1, 1), scY=(-1, 1), srot=(-math.pi, math.pi), stageX=(-L, L), stageY=(-L, L),
                   wd=(0.003, 0.03), rot=(0, 2 * math.pi), tilt=(0, math.pi / 4), rsize=(10, 60))
        opts = dict(detector=['etd', 'bse', 'inlens', 'lvd'], res=list(RES_ALL))
        ctl = []
        for k, v in self.c.items():
            e = {'key': k, 'value': v}
            if k in rng:
                e['min'], e['max'] = rng[k]
                e['kind'] = 'number'
            elif k in opts:
                e['options'] = list(opts[k])
                e['kind'] = 'select'
            else:
                e['kind'] = 'bool'
            ctl.append(e)
        return {'controls': ctl, 'actions': ['beamOff', 'beamOn', 'beamShiftReset', 'freeze', 'home', 'photo',
                                             'pump', 'resume', 'vent', 'zeroStig']}

    def _budget(self):
        if not self.enforce_budget or self.challenge is None:
            return
        if self.actions > self.BUDGET_A:
            raise FakeTwinError(409, 'budget', f'action budget used ({self.actions} > {self.BUDGET_A})')
        if self.t > self.BUDGET_T:
            raise FakeTwinError(409, 'budget', f'time budget used ({self.t:.0f} s > {self.BUDGET_T:.0f} s)')

    def set(self, **v):
        if self.status != 'open' and self.challenge is not None:
            raise FakeTwinError(409, 'closed', f'run is {self.status}')
        v = {k: x for k, x in v.items() if not (k == 'res' and x not in RES_ALL)
             and not (k == 'detector' and x not in ('etd', 'bse', 'inlens', 'lvd'))}
        if 'rot' in v and not isinstance(v['rot'], bool):
            v['rot'] = float(v['rot']) % (2 * math.pi)
        r = super(FakeLiveSEM, self).set(**v)
        self.frozen = False
        self.photo_until = None
        self._budget()
        return r

    def act(self, name):
        if str(name).startswith('auto') or name in _LOCKED:
            self.writes += 1
            self.actions += 1
            raise FakeTwinError(423, 'locked', f'{name} is locked in this challenge')
        if name not in self.schema()['actions']:
            raise FakeTwinError(422, 'unknown', f'unknown action {name}')
        self.writes += 1
        self.actions += 1
        if name in ('pump', 'beamOn'):
            raise FakeTwinError(422, 'not-needed', f'{name}: already done')
        if name == 'photo':
            self.photo_until = self.t + 4 * self.frame_time()
            self.frozen = False
        elif name == 'freeze':
            self.frozen, self.photo_until = True, None
        elif name == 'resume':
            self.frozen, self.photo_until = False, None
        elif name == 'zeroStig':
            self.c.update(stigX=0.0, stigY=0.0)
            self.last_change = self.t
        elif name == 'beamShiftReset':
            self.c.update(bsX=0.0, bsY=0.0)
            self.last_change = self.t + 0.1
        elif name == 'home':
            self.c.update(stageX=0.0, stageY=0.0)
            self.last_change = self.t + 0.5
        self._budget()
        return {'ok': True}

    # ---- optics ---------------------------------------------------------------------------------------------------
    def field_centre_sample(self):
        M = self.forward() @ rot(self.c['rot'])
        bs = np.array([self.c['bsX'], self.c['bsY']])
        return np.linalg.inv(M) @ bs - np.array([self.c['stageX'], self.c['stageY']])

    def best_focus(self):
        p = self.field_centre_sample()
        z = float(self.slope @ p) + math.sin(self.c['tilt']) * float((rot(self.c['rot']) @ p)[1])
        return self.c['wd'] + self.dz - z

    def defocus(self):
        return self.c['focus'] - self.best_focus()

    def r_int(self):
        """SE interaction range [m] (edge-rim width): ~0.42 um at 15 kV, ~80 nm at 5 kV."""
        return float(np.clip(0.08e-6 * (self.c['hv'] / 5e3) ** 1.5, 0.02e-6, 0.6e-6))

    def charge_limit(self):
        """Charging dose threshold [C/m^2 per native pixel]. ASSUMPTION (not measured): an insulator charges much
        less near its E2 point (~1 kV), so the threshold rises up to 20x around 1 kV."""
        return self.world.charge_dose * (1.0 + 20.0 * math.exp(-((self.c['hv'] - 1000.0) / 700.0) ** 2))

    def frame_time(self):
        st = self.step()
        f = self.c['dwell'] * (W // st) * (H // st) * 1.1 + 0.05
        if self.c['reduced']:
            f *= (self.c['rsize'] / 100) ** 2
        return f

    def step(self):
        return max(1, 1024 // int(str(self.c['res']).split('x')[0]))

    def readouts(self):
        hfw = K_HFW / self.c['mag']
        T = self.transmission()
        ft = self.frame_time()
        capture = self.photo_until is not None and self.t < self.photo_until
        sc_px = 30.0 * math.hypot(self.c['scX'] - self.sc0[0], self.c['scY'] - self.sc0[1])
        return {'t': self.t, 'vacuum': 'vac', 'beam': True, 'hv': self.c['hv'], 'landing': self.c['hv'],
                'mag': self.c['mag'], 'hfw': hfw, 'pixel': hfw / W, 'focus': self.c['focus'], 'spot': self.c['spot'],
                'dwell': self.c['dwell'], 'frameTime': ft, 'detector': self.c['detector'],
                'stage': {'x': self.c['stageX'], 'y': self.c['stageY'], 'wd': self.c['wd'], 'tilt': self.c['tilt'],
                          'rot': self.c['rot']},
                'wdMin': 0.003, 'touchAlarm': bool(self.c['wd'] < 0.003 + 1e-9),
                'charging': bool(self.dose() > self.charge_limit()),
                'probeCurrent': self.current(), 'gunTransmission': T,
                'scan': {'progress': self.scan_pos % 1.0, 'frozen': bool(self.frozen), 'capture': bool(capture),
                         'tv': False, 'frame': int(self.scan_pos)},
                'panel': {'gunMeta': f'Transmitted beam current {100 * T:.0f} % \u00b7 Source Tilt for maximum '
                                     f'brightness (Crossover), then Source Shift (Modulator)',
                          'apMeta': f'Wobble image swing \u2248 {self.wobble():.1f} px \u00b7 aim for 0 (no sideways '
                                    f'motion)',
                          'scMeta': f'Image shift on stigmating \u2248 {sc_px:.1f} px per modulation \u00b7 aim for 0',
                          'hfwMeta': f'HFW {hfw * 1e6:.2f} \u00b5m', 'stigMeta': '-'},
                'message': ''}

    def state(self):
        return {'readouts': self.readouts(), 'controls': self.get(),
                'run': {'time_used': self.t, 'sim_used': self.t, 'wall_used': 0.0, 'actions_used': self.actions,
                        'alarms': self.alarms, 'timing': 'sim', 'status': self.status,
                        'attempts_left': self.ATTEMPTS - len(self.submissions)}}

    def wait(self, seconds):
        self.writes += 1
        if not 0 < seconds <= 60:
            raise FakeTwinError(422, 'range', 'wait must be in (0, 60] s')
        t0 = self.t
        self.t += seconds
        if not self.frozen:
            self.scan_pos += seconds / self.frame_time()
            if self.photo_until is not None and self.t >= self.photo_until > t0:
                self._render(photo=True)
                self.frozen = True
            elif self.photo_until is None and self.t - self.last_change >= self.frame_time() - 1e-9:
                self._render()
        self._budget()
        return {'ok': True, 't': self.t, 'readouts': self.readouts(), 'controls': self.get()}

    def acquire(self):
        self.wait(min(60.0, self.frame_time() + 0.05))
        return self.image(), self.readouts()

    def _render(self, photo=False):
        st = self.step()
        pix = K_HFW / self.c['mag'] / W
        pixn = pix * st
        nW, nH = W // st, H // st
        if self.c['reduced']:
            bw, bh = max(1, nW * int(self.c['rsize']) // 100), max(1, nH * int(self.c['rsize']) // 100)
            bx, by = (nW - bw) // 2, (nH - bh) // 2
        else:
            bw, bh, bx, by = nW, nH, 0, 0
        C = self.blur_cov_px(pix) / st ** 2
        s_int = self.r_int() / pixn
        pad = int(min(3 * math.sqrt(max(C[0, 0], C[1, 1])) + 3 * s_int + 6, 200))
        R = np.linalg.inv(self.forward() @ rot(self.c['rot']))
        A = R * pixn
        c0 = np.array([((st - 1) / 2 - (W - 1) / 2) * pix + self.c['bsX'],
                       ((st - 1) / 2 - (H - 1) / 2) * pix + self.c['bsY']])
        t = R @ c0 - np.array([self.c['stageX'], self.c['stageY']])
        I, T = self.world.render(A, t, bx - pad, by - pad, bw + 2 * pad, bh + 2 * pad, pixn)
        fy = np.fft.fftfreq(I.shape[0])[:, None]
        fx = np.fft.rfftfreq(I.shape[1])[None, :]
        tf = np.exp(-2 * math.pi ** 2 * (C[0, 0] * fx ** 2 + 2 * C[0, 1] * fx * fy + C[1, 1] * fy ** 2))
        F = np.fft.rfft2(I)
        rim = {'etd': 0.30, 'lvd': 0.25, 'inlens': 0.22, 'bse': 0.06}.get(self.c['detector'], 0.3)
        if np.ptp(T) > 0 and rim > 0:
            gy, gx = np.gradient(T)
            G = np.hypot(gx, gy)
            se = max(s_int, 0.6)
            ti = np.exp(-2 * math.pi ** 2 * se ** 2 * (fx ** 2 + fy ** 2))
            F = F + np.fft.rfft2(G) * ti * (rim * math.sqrt(2 * math.pi) * se * min(1.0, 2.5 * s_int) * 0.5)
        I = np.fft.irfft2(F * tf, s=I.shape)[pad:pad + bh, pad:pad + bw]
        dwell = self.c['dwell'] * (4.0 if photo else 1.0)
        ne = max(self.current() * dwell / E, 1e-3)
        sig = np.sqrt(0.0045 / ne * np.maximum(I, 0.02) / 0.2 + 0.004 ** 2)
        I = I + self.rng.normal(0, 1, I.shape) * sig
        cd = self.charge_limit()
        if self.dose() > cd:
            k = min(self.dose() / cd, 6.0)
            rows = self.rng.random(bh) < 0.15
            I = I + 0.03 * k * rows[:, None] * self.rng.uniform(0.3, 1.0, (bh, 1)) + 0.02 * k
        gain = 2.0 * self.c['contrast'] / 100.0
        off = self.c['brightness'] / 100.0 * 0.6 + 0.02
        val = np.clip((I * gain + off) * 65535 * 0.55, 0, 65535).astype(np.uint16)
        if st > 1:
            val = np.repeat(np.repeat(val, st, 0), st, 1)
        self.img[by * st:(by + bh) * st, bx * st:(bx + bw) * st] = val

    # ---- answers --------------------------------------------------------------------------------------------------
    def truth(self):
        """Locate: stage (x, y) that centres the target. Measure: the true value."""
        if self.answer_kind == 'measure':
            return float(self.world.target['value'])
        x, y = self.world.target['xy']
        return -np.array([x, y])

    def target_offset_px(self):
        """Where the target is in the current image, offset from the centre [1024-px image pixels]."""
        pix = K_HFW / self.c['mag'] / W
        p = np.array(self.world.target['xy'])
        M = self.forward() @ rot(self.c['rot'])
        u = M @ (p + np.array([self.c['stageX'], self.c['stageY']])) - np.array([self.c['bsX'], self.c['bsY']])
        return u / pix

    def submit(self, **a):
        if self.challenge is None:
            raise FakeTwinError(409, 'sandbox', 'no answers in a sandbox')
        if self.status != 'open':
            raise FakeTwinError(409, 'closed', f'run is {self.status}')
        if len(self.submissions) >= self.ATTEMPTS:
            raise FakeTwinError(409, 'attempts', 'no answers left')
        self.writes += 1
        self.actions += 1
        pix = K_HFW / self.c['mag'] / W
        sigma = self.blur_sigma_px()
        if self.answer_kind == 'measure':
            tv = self.truth()
            v = float(a['value'])
            rel = abs(v - tv) / tv
            ok = rel <= self.tol
            reason = 'accepted' if ok else f'wrong value (relative error {rel:.1%})'
            dist = rel
            debug = dict(rel_err=rel, value=v, sigma_px=sigma)
            q = max(0.5, 1 - 0.5 * rel / self.tol) if ok else 0.0
        else:
            tr = self.truth()
            dist = float(np.hypot(a['x'] - tr[0], a['y'] - tr[1]))
            size_px = self.world.target['size'] / pix
            o = self.target_offset_px()
            r_px = size_px / 2
            in_view = abs(o[0]) + r_px <= W / 2 and abs(o[1]) + r_px <= H / 2
            lim = min(0.12 * size_px, 1.5) if SHARP_RULE == 'min' else max(0.12 * size_px, 1.5)
            sharp = sigma <= lim
            if dist > self.tol:
                reason = f'wrong position ({dist * 1e6:.2f} um)'
            elif not in_view:
                reason = 'target not in view'
            elif size_px < 15:
                reason = 'target too small'
            elif not sharp:
                reason = 'target not sharp'
            else:
                reason = 'accepted'
            ok = reason == 'accepted'
            q = max(0.5, 1 - 0.5 * dist / self.tol) if ok else 0.0
            debug = dict(dist_um=dist * 1e6, size_px=size_px, sigma_px=sigma, sharp_limit_px=lim, in_view=in_view,
                         offset_px=[float(o[0]), float(o[1])], defocus_um=self.defocus() * 1e6,
                         stig_err=[self.c['stigX'] - self.stig_true[0], self.c['stigY'] - self.stig_true[1]])
        if ok:
            self.status = 'solved'
        elif len(self.submissions) + 1 >= self.ATTEMPTS:
            self.status = 'failed'
        r = {'correct': ok, 'reason': reason, 'score': 0, 'quality': q,
             'attempts_left': max(0, self.ATTEMPTS - len(self.submissions) - 1), 'status': self.status,
             'debug': debug}
        self.submissions.append(dict(a, dist=dist, result=r))
        return r

    def give_up(self):
        self.status = 'abandoned'
        return {'ok': True, 'status': self.status}


# =====================================================================================================================
# client
# =====================================================================================================================

class FakeSpecimenClient:
    """Fake semtwin.Client for one task. ``real_start=True`` uses the exact live start controls; otherwise they are
    randomised per seed (stage, rotation, tilt, scan rotation, focus, beam shift, stig) around the live ones."""

    def __init__(self, task, seed=0, real_start=False, jitter=LAYOUT_JITTER, enforce_budget=True, world_kw=None,
                 status='available'):
        if task.startswith('try-hunt-'):
            task = task[len('try-hunt-'):]
        if task not in TASKS:
            raise ValueError(f'task must be one of {TASKS}')
        self.task, self.seed = task, seed
        self.pid, self.sid = f'try-hunt-{task}', f'hunt-{task}'
        self.real_start, self.jitter, self.enforce_budget = real_start, jitter, enforce_budget
        self.world_kw = world_kw or {}
        self.status = status
        self.started, self.open = [], {}
        self.run = None
        self.last = None
        self.tries = 0

    # ---- start state ----
    def start_controls(self, seed):
        st = dict(_START[self.task])
        if self.real_start:
            return st
        rng = np.random.default_rng(seed + 4242)
        st.update(stageX=float(rng.uniform(-0.4e-3, 0.4e-3)), stageY=float(rng.uniform(-0.4e-3, 0.4e-3)),
                  rot=float(rng.uniform(0, 2 * math.pi)), tilt=float(rng.uniform(0.35, 0.6)),
                  srot=float(rng.uniform(-1.3, 1.3)), wd=float(rng.uniform(9.2e-3, 11.2e-3)),
                  bsX=float(rng.uniform(-1.5e-5, 1.5e-5)), bsY=float(rng.uniform(-1.5e-5, 1.5e-5)),
                  stigX=float(rng.uniform(-0.03, 0.03)), stigY=float(rng.uniform(-0.03, 0.03)))
        st['focus'] = st['wd'] + float(rng.uniform(-0.6e-3, 0.4e-3))
        return st

    def _make(self, ch, seed):
        world = WORLDS[self.task](seed=seed, task=self.task, jitter=self.jitter, **self.world_kw)
        s = FakeSpecimenSEM(world, self.task, ch, seed=seed, start=self.start_controls(seed),
                            enforce_budget=self.enforce_budget)
        self.open[s.id] = s
        self.last = s
        return s

    # ---- Client API ----
    def me(self):
        return {'team': 'test', 'operator': 'test', 'kind': 'agent'}

    def info(self):
        return {'name': 'fake-specimen', 'version': 'offline'}

    def challenges(self):
        b = brief(self.task)
        open_id = self.run.id if self.run is not None and self.run.status == 'open' else None
        status = 'started' if open_id else self.status
        pe = dict(b, status=status, attempts_left=3 if self.run is None else
                  max(0, 3 - len(self.run.submissions)), score=0, best=0, tries=self.tries, session=open_id)
        pe.pop('start', None)
        se = dict(brief(self.task), id=self.sid, title=b['title'].replace('Practice (0 points)', 'SEM Defect Hunt'),
                  status='available', attempts_left=1, session=None,
                  budget={'time': 600.0, 'dose': None, 'actions': 150, 'attempts': 1}, restart=False)
        se.pop('start', None)
        return [pe, se]

    def challenge(self, cid):
        if cid == self.pid:
            return brief(self.task)
        if cid == self.sid:
            b = brief(self.task)
            b.update(id=self.sid, budget={'time': 600.0, 'dose': None, 'actions': 150, 'attempts': 1}, restart=False)
            return b
        raise FakeTwinError(404, 'not-found', f'no challenge {cid}')

    def start(self, cid):
        self.started.append(cid)
        if cid == self.sid:
            raise AssertionError('SCORED CHALLENGE START ATTEMPTED')
        if cid != self.pid:
            raise FakeTwinError(404, 'not-found', f'no challenge {cid}')
        if self.run is not None and self.run.status == 'open':
            return self.run                                   # resume
        seed = self.seed + 1000 * self.tries                  # a restart is a new sample
        self.tries += 1
        self.run = self._make({'id': cid}, seed)
        return self.run

    def session(self, specimen=None, seed=None):
        return self._make(None, self.seed if seed is None else int(seed))

    def sessions(self):
        out = []
        for sid, s in self.open.items():
            ch = s.challenge['id'] if isinstance(s.challenge, dict) else s.challenge
            out.append(_Listed(sid, ch))
        return out

    def scores(self):
        return []

    def leaderboard(self):
        return []

    def feedback(self, *a, **k):
        return {'ok': True}


def make_client(task, seed=0, **kw):
    """Fake client for 'pad-crack' | 'track-crack' | 'track-short' | 'gap-particle' | 'cone-angle' (or the
    'try-hunt-...' id). kw: real_start, jitter, enforce_budget, world_kw (e.g. {'theta': 0.2} for cone-angle)."""
    return FakeSpecimenClient(task, seed=seed, **kw)


def oracle_setup(sem, mag=None, centre=True, res='1024x768', dwell=None):
    """TEST HELPER (cheats): put the column in the perfect state (geometry reset, gun/aperture aligned, focus and
    stig exact, beam shift 0), optionally centre the target, set mag; then render one frame. Returns sem."""
    sem.c.update(tilt=0.0, rot=0.0, srot=0.0, bsX=0.0, bsY=0.0, gtX=sem.gt0[0], gtY=sem.gt0[1], gsX=sem.gs0[0],
                 gsY=sem.gs0[1], apX=sem.ap0[0], apY=sem.ap0[1], stigX=sem.stig_true[0], stigY=sem.stig_true[1],
                 res=res, reduced=False, spot=1.0)
    if centre and 'xy' in sem.world.target:
        x, y = sem.world.target['xy']
        sem.c.update(stageX=float(np.clip(-x, -0.6e-3, 0.6e-3)), stageY=float(np.clip(-y, -0.6e-3, 0.6e-3)))
    if mag is not None:
        sem.c['mag'] = float(mag)
    pix = K_HFW / sem.c['mag'] / W
    if dwell is None:   # half the charging dose, at most 10 us (may still charge at very high mag: 1e-7 s minimum)
        dwell = float(np.clip(min(1e-4, 0.5 * sem.charge_limit()) * pix ** 2 / sem.current(), 1e-7, 1e-5))
    sem.c['dwell'] = dwell
    sem.c['focus'] = sem.best_focus()
    sem.last_change = sem.t
    sem.wait(min(60.0, sem.frame_time() + 0.01))
    return sem


if __name__ == '__main__':          # python tests/fake_specimen.py [task] [seed] -> tests/_scratch_fake/<task>_*.png
    import time
    from PIL import Image
    task = sys.argv[1] if len(sys.argv) > 1 else 'pad-crack'
    sd = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_scratch_fake')
    os.makedirs(out, exist_ok=True)
    cli = make_client(task, sd)
    s = cli.start(cli.pid)
    print('target', s.world.target)
    for mag, centre in ((100, False), (1000, True), (5000, True), (20000, True)):
        t0 = time.time()
        if not centre:
            s.c.update(stageX=0.0, stageY=0.0)
        oracle_setup(s, mag=mag, centre=centre)
        img = s.image()
        lo, hi = np.percentile(img, (0.5, 99.5))
        Image.fromarray((np.clip((img - lo) / (hi - lo + 1), 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(out, f'{task}_{sd}_{mag}x.png'))
        print(mag, 'render', round(time.time() - t0, 2), 's')
