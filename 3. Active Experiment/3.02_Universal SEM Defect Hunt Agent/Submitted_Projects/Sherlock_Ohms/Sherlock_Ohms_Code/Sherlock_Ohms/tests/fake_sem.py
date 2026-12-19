"""Offline stand-in for the SEMTwin server, for testing hunt_particle_find.py without credentials.

It is NOT the real simulator: geometry, contrast, noise and optics are simple models chosen to exercise the
solver (hidden stage rotation, tilt foreshortening, scan rotation, defocus, astigmatism, patterned structures,
dust, one large loose particle). Passing here shows the code paths work; it does not prove the real server
behaves the same way.

Conventions copied from the client documentation (semtwin/mcp.py): image 1024 x 768, increasing stageX moves the
content right and stageY moves it down, pixel = hfw / 1024, hfw * mag constant.
"""
import math

import numpy as np

W, H = 1024, 768
K_HFW = 0.127            # hfw [m] * mag  (100x -> 1.27 mm field)


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


class World:
    """Sample in sample coordinates [m]."""

    def __init__(self, seed=0, polarity='bright', particle_r=None, extent=0.9e-3, n_dust=120):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.bg = 0.35
        r = particle_r or rng.uniform(5e-6, 14e-6)
        px, py = rng.uniform(-0.6, 0.6, 2) * extent * 0.7
        self.particle = (px, py, r, 0.85 if polarity == 'bright' else 0.08)
        self.polarity = polarity
        # dust: small bright or dark specks
        self.dust = np.column_stack([rng.uniform(-extent, extent, n_dust), rng.uniform(-extent, extent, n_dust),
                                     rng.uniform(0.4e-6, 2.5e-6, n_dust),
                                     np.where(rng.random(n_dust) < 0.6, 0.75, 0.12)])
        # a medium-size distractor pit (compact, dark, smaller than the particle)
        self.pits = [(rng.uniform(-extent, extent) * 0.7, rng.uniform(-extent, extent) * 0.7, 0.45 * r, 0.15)]
        # patterned blocks: dot arrays (compact repeated blobs) and line gratings, avoiding the particle
        self.dots, self.gratings = [], []
        for i in range(4):
            for _ in range(50):
                cx, cy = rng.uniform(-extent, extent, 2) * 0.8
                if math.hypot(cx - px, cy - py) > 0.25e-3:
                    break
            hw = rng.uniform(0.08e-3, 0.15e-3)
            rect = (cx - hw, cy - hw, cx + hw, cy + hw)
            if i % 2 == 0:
                self.dots.append((rect, rng.uniform(12e-6, 20e-6), rng.uniform(2e-6, 3.5e-6), 0.7))
            else:
                self.gratings.append((rect, rng.uniform(10e-6, 18e-6), rng.uniform(2e-6, 4e-6), 0.65, i % 4 == 1))

    def render(self, X, Y, pix):
        """Intensity 0..1 at sample points X, Y [m] (arrays), anti-aliased over ``pix``."""
        out = np.full(X.shape, self.bg)
        xmin, xmax, ymin, ymax = X.min(), X.max(), Y.min(), Y.max()

        def disk(x, y, r, val, rim=0.0):
            if x + r < xmin or x - r > xmax or y + r < ymin or y - r > ymax:
                return
            d = np.hypot(X - x, Y - y)
            cov = np.clip((r - d) / pix + 0.5, 0, 1)
            v = val
            if rim:
                v = val + rim * np.exp(-((d - 0.92 * r) / (0.08 * r)) ** 2)
            out[:] = out * (1 - cov) + v * cov

        for rect, period, w, val, vertical in self.gratings:
            x0, y0, x1, y1 = rect
            m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            if not m.any():
                continue
            t = (X[m] - x0) if vertical else (Y[m] - y0)
            dd = np.abs(np.mod(t, period) - period / 2)
            cov = np.clip((w / 2 - dd) / pix + 0.5, 0, 1)
            out[m] = out[m] * (1 - cov) + val * cov
        for rect, period, rd, val in self.dots:
            x0, y0, x1, y1 = rect
            m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            if not m.any():
                continue
            dx = np.mod(X[m] - x0, period) - period / 2
            dy = np.mod(Y[m] - y0, period) - period / 2
            cov = np.clip((rd - np.hypot(dx, dy)) / pix + 0.5, 0, 1)
            out[m] = out[m] * (1 - cov) + val * cov
        for x, y, r, val in self.dust:
            disk(x, y, r, val)
        for x, y, r, val in self.pits:
            disk(x, y, r, val)
        x, y, r, val = self.particle
        disk(x, y, r, val, rim=0.1 if self.polarity == 'bright' else 0.0)
        return out


class FakeSEM:
    """Session double. ``challenge`` mimics Session.challenge (dict for a run, None for a sandbox)."""

    _next = 0

    def __init__(self, world, challenge=None, *, theta=0.35, tilt=0.30, srot=0.10, stage0=(0.25e-3, -0.2e-3),
                 wd=10e-3, dz=40e-6, focus0=None, stig_true=(0.25, -0.2), alpha=4e-3, astig_gain=50e-6,
                 stage_lim=0.75e-3, seed=0, start_mag=500.0, couple_rot=False):
        FakeSEM._next += 1
        self.id = f'fake-{FakeSEM._next}'
        self.challenge = challenge
        self.clock = {'mode': 'simulated', 'scale': 1.0}
        self.world = world
        self.theta, self.tilt, self.alpha, self.g_ast = theta, tilt, alpha, astig_gain
        self.wd, self.dz, self.stig_true = wd, dz, stig_true
        self.rng = np.random.default_rng(seed + 1000)
        self.lim = stage_lim
        self.couple_rot = couple_rot   # live: stage moves are rotated by the stage rotation too
        self.c = dict(mag=start_mag, focus=focus0 if focus0 is not None else wd + 0.9e-3, stageX=stage0[0],
                      stageY=stage0[1], stageR=theta, stageT=tilt, srot=srot, dwell=1e-6, reduced=False, rsize=25,
                      stigX=0.0, stigY=0.0, contrast=0.5, brightness=0.5, detector='etd')
        self.t = 0.0
        self.writes = 0
        self.actions = 0          # like the live server: set/act/submit count, wait does not
        self.last_change = 0.0
        self.img = np.zeros((H, W), np.uint16)
        self.submissions = []
        self.alarms = 0

    # schema / controls
    def schema(self):
        rng = dict(mag=(20, 200000), focus=(1e-3, 40e-3), stageX=(-self.lim, self.lim), stageY=(-self.lim, self.lim),
                   stageR=(-math.pi, math.pi), stageT=(-0.1, 1.0), srot=(-math.pi, math.pi), dwell=(1e-7, 1e-4),
                   rsize=(5, 100), stigX=(-1, 1), stigY=(-1, 1), contrast=(0, 1), brightness=(0, 1))
        ctl = []
        for k, v in self.c.items():
            e = {'key': k, 'value': v}
            if k in rng:
                e['min'], e['max'] = rng[k]
            if k == 'detector':
                e['options'] = ['etd', 'bse']
            ctl.append(e)
        return {'controls': ctl, 'actions': ['photo', 'pump', 'vent']}

    def get(self):
        return dict(self.c)

    def set(self, **v):
        self.writes += 1
        self.actions += 1
        applied = {}
        sch = {c['key']: c for c in self.schema()['controls']}
        for k, val in v.items():
            if k not in self.c:
                continue
            if 'min' in sch[k] and not isinstance(val, bool):
                val = min(max(val, sch[k]['min']), sch[k]['max'])
            self.c[k] = val
            applied[k] = val
        if applied:
            self.last_change = self.t
            if any(k in applied for k in ('stageX', 'stageY', 'mag')):
                self.last_change = self.t + 0.2          # settle
        return {'ok': True, 'applied': applied, 'errors': {}}

    def act(self, name):
        self.writes += 1
        self.actions += 1
        if name.startswith('auto'):
            raise RuntimeError('locked')
        return {'ok': True}

    # read-outs
    def frame_time(self):
        f = self.c['dwell'] * W * H * 1.6
        if self.c['reduced']:
            f *= (self.c['rsize'] / 100) ** 2
        return f

    def readouts(self):
        hfw = K_HFW / self.c['mag']
        return {'t': self.t, 'mag': self.c['mag'], 'hfw': hfw, 'pixel': hfw / W, 'focus': self.c['focus'],
                'frameTime': self.frame_time(), 'stage': {'x': self.c['stageX'], 'y': self.c['stageY'], 'wd': self.wd},
                'touchAlarm': False}

    def state(self):
        return {'readouts': self.readouts(), 'controls': self.get(),
                'run': {'time_used': self.t, 'sim_used': self.t, 'wall_used': 0.0, 'actions_used': self.actions,
                        'alarms': self.alarms, 'timing': 'sim'}}

    def wait(self, seconds):
        self.writes += 1
        assert 0 < seconds <= 60
        self.t += seconds
        if self.t - self.last_change >= self.frame_time() - 1e-9:
            self._render()
        return {'ok': True, 't': self.t, 'readouts': self.readouts(), 'controls': self.get()}

    def image(self):
        return self.img.copy()

    # optics
    def forward(self):
        """2x2 matrix M: image offset [m] = M @ (R_theta P + S)."""
        T = np.diag([1.0, math.cos(self.c['stageT'])])
        return rot(self.c['srot']) @ T

    def truth(self):
        """Stage position that centres the particle."""
        px, py, r, _ = self.world.particle
        if self.couple_rot:
            return -np.array([px, py])
        return -(rot(self.c['stageR']) @ np.array([px, py]))

    def defocus(self):
        return self.c['focus'] - (self.wd + self.dz)

    def blur_cov_px(self, pix):
        d = self.defocus()
        ax = (self.c['stigX'] - self.stig_true[0]) * self.g_ast
        ay = (self.c['stigY'] - self.stig_true[1]) * self.g_ast
        B = d * np.eye(2) + np.array([[ax, ay], [ay, -ax]])
        return (self.alpha ** 2 * (B @ B) + (3e-9) ** 2 * np.eye(2)) / pix ** 2

    def _render(self):
        hfw = K_HFW / self.c['mag']
        pix = hfw / W
        if self.c['reduced']:
            bw, bh = W * int(self.c['rsize']) // 100, H * int(self.c['rsize']) // 100
            x0, y0 = (W - bw) // 2, (H - bh) // 2
            box = (x0, y0, x0 + bw, y0 + bh)
        else:
            box = (0, 0, W, H)
        C = self.blur_cov_px(pix)
        pad = int(min(3 * math.sqrt(max(C[0, 0], C[1, 1])) + 8, 200))
        x0, y0, x1, y1 = box
        gx0, gy0, gx1, gy1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        u = np.arange(gx0, gx1) - (W - 1) / 2
        v = np.arange(gy0, gy1) - (H - 1) / 2
        U, V = np.meshgrid(u * pix, v * pix)
        Minv = np.linalg.inv(self.forward())
        q = Minv @ np.vstack([U.ravel(), V.ravel()])
        S = np.array([[self.c['stageX']], [self.c['stageY']]])
        P = (rot(-self.c['stageR']) @ q - S) if self.couple_rot else rot(-self.c['stageR']) @ (q - S)
        I = self.world.render(P[0].reshape(U.shape), P[1].reshape(U.shape), pix)
        fy = np.fft.fftfreq(I.shape[0])[:, None]
        fx = np.fft.rfftfreq(I.shape[1])[None, :]
        tf = np.exp(-2 * math.pi ** 2 * (C[0, 0] * fx ** 2 + 2 * C[0, 1] * fx * fy + C[1, 1] * fy ** 2))
        I = np.fft.irfft2(np.fft.rfft2(I) * tf, s=I.shape)[pad:-pad, pad:-pad]
        gain = 2.0 * self.c['contrast']
        off = (self.c['brightness'] - 0.5) * 0.6 + 0.1
        sig = 0.02 * math.sqrt(1e-6 / self.c['dwell'])
        val = (I * gain + off + self.rng.normal(0, sig, I.shape)) * 65535
        self.img[y0:y1, x0:x1] = np.clip(val, 0, 65535).astype(np.uint16)

    # answers
    def submit(self, **a):
        self.writes += 1
        self.actions += 1
        dist = float(np.hypot(a['x'] - self.truth()[0], a['y'] - self.truth()[1]))
        pix = K_HFW / self.c['mag'] / W
        size_px = 2 * self.world.particle[2] / pix
        cur = np.array([self.c['stageX'], self.c['stageY']])
        off_px = np.linalg.norm(self.forward() @ (cur - self.truth())) / pix
        in_view = off_px < 0.4 * H
        sharp = math.sqrt(np.linalg.eigvalsh(self.blur_cov_px(pix)).max()) < 3.0
        ok = dist <= 2e-6 and in_view and sharp and size_px >= 15
        r = {'correct': ok, 'reason': f'dist {dist * 1e6:.2f} um, size {size_px:.0f} px, sharp {sharp}, view {in_view}',
             'score': 0, 'quality': max(0.0, 1 - dist / 2e-6) if ok else 0.0, 'attempts_left': 2, 'status': 'open'}
        self.submissions.append(dict(a, dist=dist, result=r))
        return r

    def give_up(self):
        return {'ok': True}

    def close(self):
        pass


class _Listed:
    def __init__(self, sid, ch):
        self.id, self.challenge = sid, ch

    def close(self):
        pass


class FakeClient:
    """Client double. Records every challenge id it is asked to start; starting a forbidden id fails the test."""

    def __init__(self, world_kw=None, sem_kw=None, status='new', practice_id='try-hunt-particle-find',
                 scored_id='hunt-particle-find', listed_override=None):
        self.world_kw, self.sem_kw = world_kw or {}, sem_kw or {}
        self.status, self.pid, self.sid = status, practice_id, scored_id
        self.started, self.open = [], {}
        self.listed_override = listed_override

    def me(self):
        return {'team': 'test', 'operator': 'test', 'kind': 'agent'}

    def challenges(self):
        return [{'id': self.sid, 'status': 'new', 'attempts_left': 1, 'session': None},
                {'id': self.pid, 'status': self.status, 'attempts_left': 3, 'session': None,
                 'budget': {'time': 1200, 'actions': 420, 'attempts': 3}}]

    def challenge(self, cid):
        return {'id': cid, 'specimen': 'fake', 'brief': 'find the large loose particle'}

    def start(self, cid):
        self.started.append(cid)
        if cid == self.sid:
            raise AssertionError('SCORED CHALLENGE START ATTEMPTED')
        s = FakeSEM(World(**self.world_kw), {'id': cid}, **self.sem_kw)
        self.open[s.id] = s
        return s

    def session(self, specimen=None, seed=None):
        s = FakeSEM(World(**self.world_kw), None, **self.sem_kw)
        self.open[s.id] = s
        return s

    def sessions(self):
        out = []
        for sid, s in self.open.items():
            ch = s.challenge['id'] if isinstance(s.challenge, dict) else s.challenge
            if self.listed_override is not None:
                ch = self.listed_override
            out.append(_Listed(sid, ch))
        return out

    def scores(self):
        return []
