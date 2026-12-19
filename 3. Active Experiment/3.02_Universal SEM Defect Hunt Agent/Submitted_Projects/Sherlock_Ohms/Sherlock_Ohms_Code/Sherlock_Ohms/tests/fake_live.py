"""Offline fake of the LIVE practice microscope (try-hunt-particle-find), for fast multi-seed tests. No server.

Sample (modelled on hunt_runs/latest_frames/survey_*.png): dark substrate, a brighter platform with one diagonal
edge, big rectangular pads joined by traces, a die with comb/grating fingers and a dot array, X/+ fiducials
(25-35 um), dim dust (3-8 um) and ONE bright round loose particle (4-16 um diameter) at a random position.

Start state like live: tilt 0.433, rot 0.82, srot 1.087 (stage moves rotated by the stage rotation, i.e.
FakeSEM couple_rot=True), mag 950, focus 10.203 mm, wd 9.843 mm, stage +-0.6 mm, gun transmission 4 %,
aperture wobble ~12 px, spot 6.

Controls: mag focus stageX stageY tilt rot srot spot(1-10) res('1024x768'..'128x96', block-repeated image)
reduced rsize dwell stigX stigY contrast brightness detector gtX gtY gsX gsY apX apY.
Read-outs add: stage.tilt/rot, probeCurrent, gunTransmission, panel.gunMeta/apMeta, charging.

Charging: per-pixel dose = probeCurrent * dwell / native_pixel^2 > 3e-4 C/m^2 -> readouts['charging'] True and
row streaks in the image.

submit(x, y) -> {'correct', 'reason', ...}: correct iff |answer - truth| <= 2 um AND the particle is in the frame
and >= 15 px across AND sharp. SHARP RULE (as specified, "OR"): the current blur sigma (defocus + astigmatism,
largest principal axis, in 1024-px image pixels) <= max(0.12 * particle diameter px, 1.5 px). Set
``SHARP_RULE = 'min'`` for the stricter variant (both limits). Failure reasons: 'target not sharp',
'target not in view', 'target too small', 'wrong position (d um)'.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_sem import FakeSEM, FakeClient, W, H, K_HFW, rot  # noqa: E402

SHARP_RULE = 'or'
E = 1.602e-19
RES_OPTS = ['1024x768', '512x384', '256x192', '128x96']
I_FULL = 16.5e-12          # probe current at spot 6, full transmission (live)
SPOT_GAIN = 1.73           # current ratio per spot step (spot 2 -> 1.8 pA, spot 6 -> 16.5 pA)
CHARGE_DOSE = 3e-4         # C/m^2


def _clip01(a):
    return np.clip(a, 0.0, 1.0)


class LiveWorld:
    """Sample in sample coordinates [m]; renders on an affine pixel grid with per-feature windows (fast)."""

    def __init__(self, seed=0, particle_d=None):
        rng = np.random.default_rng(seed)
        self.sub, self.plat = 0.13, 0.25
        # platform: x < ex, y < ey, and a diagonal cut n.p < d
        self.ex, self.ey = rng.uniform(0.1e-3, 0.4e-3), rng.uniform(0.1e-3, 0.4e-3)
        a = rng.uniform(0.6, 1.0) * rng.choice([-1, 1])
        self.dn = np.array([math.cos(a), math.sin(a)])
        self.dd = rng.uniform(0.25e-3, 0.5e-3)
        self.feats = []           # (x0, y0, x1, y1, fn(X, Y, pix) -> (cov, val))
        lim = 0.55e-3

        def free(x, y, r):
            return all(not (f[0] - r < x < f[2] + r and f[1] - r < y < f[3] + r) for f in self.feats)

        # die with comb fingers and dot array
        cx, cy = rng.uniform(-0.45e-3, 0.0), rng.uniform(-0.45e-3, 0.0)
        dw, dh = rng.uniform(0.18e-3, 0.26e-3), rng.uniform(0.14e-3, 0.2e-3)
        self._rect(cx - dw, cy - dh, cx + dw, cy + dh, 0.17)
        bw = 0.45 * dw
        self._dots(cx - bw, cy - 0.6 * dh, cx + bw, cy + 0.6 * dh, rng.uniform(10e-6, 14e-6), 1.8e-6, 0.5)
        per, fw = rng.uniform(10e-6, 16e-6), rng.uniform(3e-6, 5e-6)
        self._comb(cx - dw + 15e-6, cy - 0.7 * dh, cx - bw - 10e-6, cy + 0.7 * dh, per, fw, 0.65)
        self._comb(cx + bw + 10e-6, cy - 0.7 * dh, cx + dw - 15e-6, cy + 0.7 * dh, per, fw, 0.65)
        # big pads with traces
        for _ in range(rng.integers(3, 6)):
            for _ in range(60):
                px, py = rng.uniform(-lim, lim, 2)
                s = rng.uniform(30e-6, 75e-6)
                if free(px, py, s + 30e-6):
                    break
            self._rect(px - s, py - s, px + s, py + s, 0.62)
            self._rect(px - s - 8e-6, py - s - 8e-6, px + s + 8e-6, py + s + 8e-6, 0.4, ring=8e-6)
            tl = rng.uniform(80e-6, 250e-6)
            if rng.random() < 0.5:
                self._rect(px + s, py - 4e-6, px + s + tl, py + 4e-6, 0.55)
            else:
                self._rect(px - 4e-6, py + s, px + 4e-6, py + s + tl, 0.55)
        # fiducials
        for _ in range(rng.integers(4, 8)):
            for _ in range(60):
                fx, fy = rng.uniform(-lim, lim, 2)
                L = rng.uniform(12.5e-6, 17.5e-6)
                if free(fx, fy, L + 10e-6):
                    break
            self._cross(fx, fy, L, rng.uniform(2.5e-6, 4e-6), 0.6, diag=rng.random() < 0.5)
        # dim dust
        for _ in range(rng.integers(25, 45)):
            x, y = rng.uniform(-0.65e-3, 0.65e-3, 2)
            self._disk(x, y, rng.uniform(1.5e-6, 4e-6), rng.uniform(0.3, 0.4))
        # the particle (on free ground)
        d = particle_d or rng.uniform(4e-6, 16e-6)
        for _ in range(200):
            x, y = rng.uniform(-0.5e-3, 0.5e-3, 2)
            if free(x, y, d + 20e-6):
                break
        self.particle = (x, y, d / 2, 0.9)
        self._disk(x, y, d / 2, 0.9, rim=0.12)

    # feature builders
    def _rect(self, x0, y0, x1, y1, val, ring=0.0):
        def fn(X, Y, pix):
            c = _clip01(np.minimum(X - x0, x1 - X) / pix + 0.5) * _clip01(np.minimum(Y - y0, y1 - Y) / pix + 0.5)
            if ring:
                i = _clip01(np.minimum(X - x0 - ring, x1 - ring - X) / pix + 0.5) * \
                    _clip01(np.minimum(Y - y0 - ring, y1 - ring - Y) / pix + 0.5)
                c = c * (1 - i)
            return c, val
        self.feats.append((x0, y0, x1, y1, fn))

    def _dots(self, x0, y0, x1, y1, per, r, val):
        def fn(X, Y, pix):
            dx = np.mod(X - x0, per) - per / 2
            dy = np.mod(Y - y0, per) - per / 2
            inside = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
            return _clip01((r - np.hypot(dx, dy)) / pix + 0.5) * inside, val
        self.feats.append((x0, y0, x1, y1, fn))

    def _comb(self, x0, y0, x1, y1, per, w, val):
        def fn(X, Y, pix):
            dd = np.abs(np.mod(Y - y0, per) - per / 2)
            inside = _clip01(np.minimum(X - x0, x1 - X) / pix + 0.5) * ((Y >= y0) & (Y <= y1))
            return _clip01((w / 2 - dd) / pix + 0.5) * inside, val
        self.feats.append((x0, y0, x1, y1, fn))
        self._rect(x0 - 6e-6, y0, x0, y1, val)             # spine

    def _cross(self, x, y, L, w, val, diag=False):
        c, s = (math.sqrt(0.5), math.sqrt(0.5)) if diag else (1.0, 0.0)

        def fn(X, Y, pix):
            u = c * (X - x) + s * (Y - y)
            v = -s * (X - x) + c * (Y - y)
            b1 = _clip01((L - np.abs(u)) / pix + 0.5) * _clip01((w / 2 - np.abs(v)) / pix + 0.5)
            b2 = _clip01((L - np.abs(v)) / pix + 0.5) * _clip01((w / 2 - np.abs(u)) / pix + 0.5)
            return np.maximum(b1, b2), val
        self.feats.append((x - L, y - L, x + L, y + L, fn))

    def _disk(self, x, y, r, val, rim=0.0):
        def fn(X, Y, pix):
            d = np.hypot(X - x, Y - y)
            v = val
            if rim:
                v = val + rim * np.exp(-((d - 0.9 * r) / (0.1 * r)) ** 2) - 0.08 * (d / r) ** 2
            return _clip01((r - d) / pix + 0.5), v
        self.feats.append((x - r, y - r, x + r, y + r, fn))

    # rendering
    def render(self, A, t, k0, l0, nk, nl, pix):
        """Intensity on grid k = k0..k0+nk-1 (columns), l = l0..l0+nl-1 (rows); sample = A @ (k, l) + t."""
        kk = np.arange(k0, k0 + nk, dtype=float)
        ll = np.arange(l0, l0 + nl, dtype=float)
        X = A[0, 0] * kk[None, :] + A[0, 1] * ll[:, None] + t[0]
        Y = A[1, 0] * kk[None, :] + A[1, 1] * ll[:, None] + t[1]
        n = self.dn
        cov = _clip01((self.ex - X) / pix + 0.5) * _clip01((self.ey - Y) / pix + 0.5) * \
            _clip01((self.dd - (n[0] * X + n[1] * Y)) / pix + 0.5)
        out = self.sub + (self.plat - self.sub) * cov
        Ai = np.linalg.inv(A)
        for x0, y0, x1, y1, fn in self.feats:
            cs = Ai @ (np.array([[x0, x1, x0, x1], [y0, y0, y1, y1]]) - t[:, None])
            a0 = max(int(math.floor(cs[0].min())) - 1 - k0, 0)
            a1 = min(int(math.ceil(cs[0].max())) + 2 - k0, nk)
            b0 = max(int(math.floor(cs[1].min())) - 1 - l0, 0)
            b1 = min(int(math.ceil(cs[1].max())) + 2 - l0, nl)
            if a0 >= a1 or b0 >= b1:
                continue
            Xs, Ys = X[b0:b1, a0:a1], Y[b0:b1, a0:a1]
            c, v = fn(Xs, Ys, pix)
            o = out[b0:b1, a0:a1]
            out[b0:b1, a0:a1] = o * (1 - c) + v * c
        return out


class FakeLiveSEM(FakeSEM):
    def __init__(self, world, challenge=None, seed=0, **kw):
        rng = np.random.default_rng(seed + 77)
        kw.setdefault('couple_rot', True)
        kw.setdefault('theta', 0.82)
        kw.setdefault('tilt', 0.433)
        kw.setdefault('srot', 1.087)
        kw.setdefault('wd', 9.843e-3)
        kw.setdefault('focus0', 10.203e-3)
        kw.setdefault('start_mag', 950.0)
        kw.setdefault('stage_lim', 0.6e-3)
        kw.setdefault('dz', float(rng.uniform(30e-6, 120e-6)) * rng.choice([-1, 1]))
        kw.setdefault('stig_true', tuple(rng.uniform(-0.3, 0.3, 2)))
        kw.setdefault('alpha', 5e-3)
        kw.setdefault('astig_gain', 150e-6)
        kw.setdefault('stage0', tuple(rng.uniform(-0.45e-3, 0.45e-3, 2)))
        super().__init__(world, challenge, seed=seed, **kw)
        c = self.c
        c['tilt'] = c.pop('stageT')
        c['rot'] = c.pop('stageR')
        c.update(spot=6.0, res='1024x768', hv=10e3, gtX=0.0, gtY=0.0, gsX=0.0, gsY=0.0, apX=0.0, apY=0.0)
        # hidden gun optimum: transmission 4 % at the start
        a1, a2 = rng.uniform(0, 2 * math.pi, 2)
        d1, d2 = 0.2 * math.sqrt(math.log(25)), 0.15 * math.sqrt(math.log(25))
        self.gt0 = (d1 * math.cos(a1), d1 * math.sin(a1))
        self.gs0 = (d2 * math.cos(a2), d2 * math.sin(a2))
        a3 = rng.uniform(0, 2 * math.pi)
        self.ap0 = (0.3 * math.cos(a3), 0.3 * math.sin(a3))      # 40 px / unit -> 12 px at the start

    # schema / controls
    def schema(self):
        L = self.lim
        rng = dict(mag=(20, 200000), focus=(1e-3, 40e-3), stageX=(-L, L), stageY=(-L, L), rot=(-math.pi, math.pi),
                   tilt=(-0.1, 1.0), srot=(-math.pi, math.pi), dwell=(1e-7, 1e-4), rsize=(5, 100), stigX=(-1, 1),
                   stigY=(-1, 1), contrast=(0, 1), brightness=(0, 1), spot=(1, 10), hv=(1e3, 30e3),
                   gtX=(-1, 1), gtY=(-1, 1), gsX=(-1, 1), gsY=(-1, 1), apX=(-1, 1), apY=(-1, 1))
        ctl = []
        for k, v in self.c.items():
            e = {'key': k, 'value': v}
            if k in rng:
                e['min'], e['max'] = rng[k]
            if k == 'detector':
                e['options'] = ['etd', 'bse']
            if k == 'res':
                e['options'] = list(RES_OPTS)
            ctl.append(e)
        return {'controls': ctl, 'actions': ['photo', 'pump', 'vent']}

    def set(self, **v):
        if 'res' in v and v['res'] not in RES_OPTS:
            v = dict(v)
            v.pop('res')
        return super().set(**v)

    # optics / column
    def step(self):
        return max(1, 1024 // int(str(self.c['res']).split('x')[0]))

    def forward(self):
        return rot(self.c['srot']) @ np.diag([1.0, math.cos(self.c['tilt'])])

    def truth(self):
        px, py = self.world.particle[:2]
        return -np.array([px, py])

    def transmission(self):
        g = ((self.c['gtX'] - self.gt0[0]) ** 2 + (self.c['gtY'] - self.gt0[1]) ** 2) / (2 * 0.2 ** 2) + \
            ((self.c['gsX'] - self.gs0[0]) ** 2 + (self.c['gsY'] - self.gs0[1]) ** 2) / (2 * 0.15 ** 2)
        return math.exp(-g)

    def current(self):
        return I_FULL * self.transmission() * SPOT_GAIN ** (float(self.c['spot']) - 6.0)

    def wobble(self):
        return 40.0 * math.hypot(self.c['apX'] - self.ap0[0], self.c['apY'] - self.ap0[1])

    def native_pixel(self):
        return K_HFW / self.c['mag'] / W * self.step()

    def dose(self):
        return self.current() * self.c['dwell'] / self.native_pixel() ** 2

    def frame_time(self):
        s = self.step()
        f = self.c['dwell'] * (W // s) * (H // s) * 1.1 + 0.05
        if self.c['reduced']:
            f *= (self.c['rsize'] / 100) ** 2
        return f

    def readouts(self):
        r = super().readouts()
        T = self.transmission()
        r['stage'].update(tilt=self.c['tilt'], rot=self.c['rot'])
        r.update(probeCurrent=self.current(), gunTransmission=T, charging=bool(self.dose() > CHARGE_DOSE),
                 panel={'gunMeta': f'Transmitted beam current {100 * T:.0f} %',
                        'apMeta': f'Wobble image swing \u2248 {self.wobble():.1f} px'})
        return r

    def blur_sigma_px(self):
        pix = K_HFW / self.c['mag'] / W
        return math.sqrt(max(np.linalg.eigvalsh(self.blur_cov_px(pix)).max(), 0.0))

    def _render(self):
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
        pad = int(min(3 * math.sqrt(max(C[0, 0], C[1, 1])) + 6, 200))
        R = rot(-self.c['rot']) @ np.linalg.inv(self.forward())
        A = R * pixn
        c0 = np.array([((st - 1) / 2 - (W - 1) / 2) * pix, ((st - 1) / 2 - (H - 1) / 2) * pix])
        t = R @ c0 - np.array([self.c['stageX'], self.c['stageY']])
        I = self.world.render(A, t, bx - pad, by - pad, bw + 2 * pad, bh + 2 * pad, pixn)
        fy = np.fft.fftfreq(I.shape[0])[:, None]
        fx = np.fft.rfftfreq(I.shape[1])[None, :]
        tf = np.exp(-2 * math.pi ** 2 * (C[0, 0] * fx ** 2 + 2 * C[0, 1] * fx * fy + C[1, 1] * fy ** 2))
        I = np.fft.irfft2(np.fft.rfft2(I) * tf, s=I.shape)[pad:pad + bh, pad:pad + bw]
        ne = max(self.current() * self.c['dwell'] / E, 1e-3)        # electrons per native pixel
        sig = np.sqrt(0.0045 / ne * np.maximum(I, 0.02) / 0.2 + 0.004 ** 2)
        I = I + self.rng.normal(0, 1, I.shape) * sig
        if self.dose() > CHARGE_DOSE:
            k = min(self.dose() / CHARGE_DOSE, 6.0)
            rows = self.rng.random(bh) < 0.15
            I = I + 0.03 * k * rows[:, None] * self.rng.uniform(0.3, 1.0, (bh, 1)) + 0.02 * k
        gain = 2.0 * self.c['contrast']
        off = (self.c['brightness'] - 0.5) * 0.6 + 0.02
        val = np.clip((I * gain + off) * 65535 * 0.55, 0, 65535).astype(np.uint16)   # substrate ~ 18000
        if st > 1:
            val = np.repeat(np.repeat(val, st, 0), st, 1)
        self.img[by * st:(by + bh) * st, bx * st:(bx + bw) * st] = val

    # answers
    def submit(self, **a):
        self.writes += 1
        self.actions += 1
        tr = self.truth()
        dist = float(np.hypot(a['x'] - tr[0], a['y'] - tr[1]))
        pix = K_HFW / self.c['mag'] / W
        size_px = 2 * self.world.particle[2] / pix
        cur = np.array([self.c['stageX'], self.c['stageY']])
        o = self.forward() @ (cur - tr) / pix       # rendered offset of the particle from the image centre
        r_px = size_px / 2
        in_view = abs(o[0]) + r_px <= W / 2 and abs(o[1]) + r_px <= H / 2
        sigma = self.blur_sigma_px()
        lim = max(0.12 * size_px, 1.5) if SHARP_RULE == 'or' else min(0.12 * size_px, 1.5)
        sharp = sigma <= lim
        if dist > 2e-6:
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
        r = {'correct': ok, 'reason': reason, 'score': 0, 'quality': max(0.0, 1 - dist / 2e-6) if ok else 0.0,
             'attempts_left': max(0, 2 - len(self.submissions)), 'status': 'open',
             'debug': dict(dist_um=dist * 1e6, size_px=size_px, sigma_px=sigma, sharp_limit_px=lim, in_view=in_view)}
        self.submissions.append(dict(a, dist=dist, result=r))
        return r


class FakeLiveClient(FakeClient):
    def __init__(self, seed=0, particle_d=None, **kw):
        super().__init__(**kw)
        self.seed, self.particle_d = seed, particle_d

    def _make(self, ch):
        s = FakeLiveSEM(LiveWorld(self.seed, self.particle_d), ch, seed=self.seed, **self.sem_kw)
        self.open[s.id] = s
        return s

    def start(self, cid):
        self.started.append(cid)
        if cid == self.sid:
            raise AssertionError('SCORED CHALLENGE START ATTEMPTED')
        return self._make({'id': cid})

    def session(self, specimen=None, seed=None):
        return self._make(None)


if __name__ == '__main__':          # quick look: python tests/fake_live.py [seed] -> tests/_out/fake_live_<seed>.png
    import time
    sd = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    s = FakeLiveSEM(LiveWorld(sd), {'id': 'x'}, seed=sd)
    s.set(tilt=0.0, rot=0.0, srot=0.0, mag=100.0, stageX=0.0, stageY=0.0, res='512x384', dwell=5e-6,
          focus=s.wd + s.dz, gtX=s.gt0[0], gtY=s.gt0[1], gsX=s.gs0[0], gsY=s.gs0[1])
    t0 = time.time()
    s.wait(s.frame_time() + 0.3)
    print('render s', round(time.time() - t0, 2), 'particle', s.world.particle, 'ro', s.readouts())
    try:
        from PIL import Image
        os.makedirs('tests/_out', exist_ok=True)
        Image.fromarray((s.image() >> 8).astype(np.uint8)).save(f'tests/_out/fake_live_{sd}.png')
    except ImportError:
        pass
