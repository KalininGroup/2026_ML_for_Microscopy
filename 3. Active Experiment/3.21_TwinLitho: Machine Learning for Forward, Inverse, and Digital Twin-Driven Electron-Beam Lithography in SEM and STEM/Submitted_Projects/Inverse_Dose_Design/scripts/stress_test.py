"""Is the planner gaming its scorer? Score plans on physics it never saw.

Every IoU elsewhere in this repo is measured with the same simulator the
planner optimised against (an "inverse crime"): a plan can exploit that model's
exact blur, exact threshold and exact pixel grid. This script breaks that link.

Plans are made on the nominal v2 model, as before. They are then scored by an
independent "truth" simulator, written separately here (FFT convolution on a
padded grid, not the host's code), which perturbs the physics in ways the
planner is never told about:

  gain         beam current off by -8 % / +8 %
  blur         beam core 25 % wider
  subpixel     drift of half a pixel (the planner only knows whole pixels)
  shot noise   each pixel's dose off by 5 % at random
  resist       development threshold varies by 3 % across the field
  diffusion    acid diffusion blurs the exposure by 0.5 nm before development
  psf tail     8 % of the energy moved into a 4 nm exponential tail
  combined     milder versions of all of the above at once

Also reported: the process window, the share of dose scale factors from 0.80
to 1.20 at which a plan still reaches IoU 0.9, a standard lithography measure
of how much error a plan tolerates.

Methods: uniform dose, the host's v2 inverse, ours, ours snapped to dwell
ticks, and an ablation of ours with no safety margin (margin = 0), which is
what fitting the scorer as tightly as possible looks like.

Layouts are unseen: new seeds of the host's four families plus four shape
types the host never generates. Writes results/stress_test.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2  # noqa: E402
from external_eval import novel_shape  # noqa: E402

tw = v2.tw
N, P = tw.N, tw.PITCH
M = 2 * N  # padded FFT size, so nothing wraps around


def _freq():
    f = np.fft.fftfreq(M, d=P)  # cycles per nm
    return np.meshgrid(f, f)


FX, FY = _freq()
F2 = FX ** 2 + FY ** 2


def gauss_otf(sigma):
    return np.exp(-2 * np.pi ** 2 * sigma ** 2 * F2)


def exp_tail_otf(length):
    # Fourier transform of a normalised 2-D exponential exp(-r / length).
    return (1 + (2 * np.pi * length) ** 2 * F2) ** -1.5


class Truth:
    """Independent forward model with optional hidden perturbations."""

    def __init__(self, s, gain=1.0, core_scale=1.0, sub=(0.0, 0.0), shot=0.0,
                 resist=0.0, diffusion=0.0, tail=(0.0, 4.0), seed=0):
        core = s.effective_core * core_scale
        f = s.fraction
        otf = (1 - f) * gauss_otf(core) + f * gauss_otf(s.halo)
        if tail[0]:
            otf = (1 - tail[0]) * otf + tail[0] * exp_tail_otf(tail[1])
        if diffusion:
            otf = otf * gauss_otf(diffusion)
        dx, dy = s.dx + sub[0], s.dy + sub[1]
        # A shift by (dx, dy) pixels is a phase ramp in Fourier space.
        otf = otf * np.exp(-2j * np.pi * (FX * dx * P + FY * dy * P))
        self.otf, self.gain = otf, s.gain * gain
        rng = np.random.default_rng(seed)
        self.shot = 1 + shot * rng.standard_normal((N, N)) if shot else 1.0
        if resist:
            r = np.zeros((M, M))
            r[:N, :N] = rng.standard_normal((N, N))
            r = np.real(np.fft.ifft2(np.fft.fft2(r) * gauss_otf(2.0)))[:N, :N]
            self.thr = 1 + resist * r / r.std()
        else:
            self.thr = 1.0

    def develop(self, dose, scale=1.0):
        a = np.zeros((M, M))
        a[:N, :N] = dose * self.shot * scale
        # Centre the field in the padded grid so blur and shifts don't wrap.
        a = np.roll(a, (N // 2, N // 2), (0, 1))
        e = np.real(np.fft.ifft2(np.fft.fft2(a) * self.otf))
        e = np.roll(e, (-N // 2, -N // 2), (0, 1))[:N, :N] * self.gain
        return e >= self.thr


SCENARIOS = {
    'nominal': {},
    'gain -8%': dict(gain=0.92),
    'gain +8%': dict(gain=1.08),
    'blur +25%': dict(core_scale=1.25),
    'subpixel 0.5 px': dict(sub=(0.5, 0.5)),
    'shot noise 5%': dict(shot=0.05),
    'resist 3%': dict(resist=0.03),
    'diffusion 0.5 nm': dict(diffusion=0.5),
    'psf tail 8%': dict(tail=(0.08, 4.0)),
    'combined': dict(gain=0.96, core_scale=1.12, sub=(0.3, -0.3), shot=0.03,
                     resist=0.02, diffusion=0.3, tail=(0.04, 4.0)),
}
NOISY = {'shot noise 5%', 'resist 3%', 'combined'}


def layouts(seed0=11000, n=2):
    out = []
    for fam in ('lines', 'dots', 'rings', 'bowtie'):
        for sd in range(seed0, seed0 + n):
            out.append((fam, sd, tw.layout(fam, sd)))
    for fam in ('cross', 'lbend', 'letters', 'polygon'):
        for sd in range(seed0, seed0 + n):
            out.append((fam, sd, novel_shape(fam, sd)))
    return [o for o in out if o[2].sum() > 0]


def plans(s, t):
    sim = v2.V2Sim(s)
    m = tw.Model(s)
    ours, _ = v2.margin_inverse([sim], t)
    flat, _ = v2.margin_inverse([sim], t, margin=0.0)
    return {
        'Uniform': m.uniform(t),
        'Host v2 inverse': m.inverse(t),
        'Ours': ours,
        'Ours, dwell ticks': v2.quantized_refine(sim, t, ours),
        'Ours, margin 0 (ablation)': flat,
    }


def process_window(truth, dose, t, scales=np.linspace(0.8, 1.2, 21)):
    return float(np.mean([v2.iou(truth.develop(dose, k), t) >= 0.9 for k in scales]))


def main():
    s0 = tw.Settings.preset('SEM', 'PMMA/Si')
    rows = []
    cases = layouts()
    for fam, sd, t in cases:
        s = tw.Settings.preset('SEM', 'PMMA/Si', family='bowtie', seed=sd)
        P_ = plans(s, t)
        # Sanity: the independent truth model must agree with the host model.
        ref = v2.iou(v2.develop(v2.V2Sim(s), P_['Ours']), t)
        chk = v2.iou(Truth(s).develop(P_['Ours']), t)
        assert abs(ref - chk) < 0.02, (fam, sd, ref, chk)
        for name, kw in SCENARIOS.items():
            draws = range(3) if name in NOISY else range(1)
            for meth, d in P_.items():
                vals = [v2.iou(Truth(s, seed=r, **kw).develop(d), t) for r in draws]
                rows.append(dict(family=fam, seed=sd, scenario=name, method=meth,
                                 iou=round(float(np.mean(vals)), 4)))
        for meth, d in P_.items():
            rows.append(dict(family=fam, seed=sd, scenario='process window', method=meth,
                             iou=round(process_window(Truth(s), d, t), 4)))
        print('done', fam, sd, flush=True)
    path = ROOT / 'results' / 'stress_test.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meths = list(P_)
    print(f'\n{"scenario":18s}' + ''.join(f'{m[:18]:>20s}' for m in meths))
    for sc in list(SCENARIOS) + ['process window']:
        line = f'{sc:18s}'
        for m in meths:
            v = [r['iou'] for r in rows if r['scenario'] == sc and r['method'] == m]
            line += f'{np.mean(v):20.3f}'
        print(line)
    print(f'n = {len(cases)} unseen layouts, SEM PMMA/Si; process window = share of dose scales 0.80-1.20 with IoU >= 0.9')


if __name__ == '__main__':
    main()
