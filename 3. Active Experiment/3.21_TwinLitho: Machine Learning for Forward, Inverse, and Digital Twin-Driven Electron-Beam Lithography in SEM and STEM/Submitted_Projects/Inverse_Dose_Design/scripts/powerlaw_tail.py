"""Stress test with a power-law PSF tail instead of the benchmark's double Gaussian.

Why: a literature check (via Valency, docs/RELATED_WORK.md) found that measured
e-beam point-spread functions deviate from the double-Gaussian model by up to
four orders of magnitude, and are better fitted by a power law plus a Gaussian
(Hougs et al., Nanotechnology 2026, doi:10.1088/1361-6528/aec1e7; Mao et al.,
2025, doi:10.1186/s11671-025-04264-0). The benchmark, and
our planner, use a double Gaussian. Our earlier stress test only added an
exponential tail.

Here a share f of the deposited energy is moved into a generic power-law
kernel k(r) ~ (1 + (r / r0)^2)^-beta with r0 = 0.5 nm and beta = 1.5 (falls
as r^-3), truncated to the padded field. These parameters are illustrative,
not fitted to either paper. Plans are made on the nominal double-Gaussian v2
model and scored by the independent FFT simulator of stress_test.py.
Writes results/powerlaw_tail.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2, path  # noqa: E402
from tli.robust import robust_inverse  # noqa: E402
from stress_test import Truth, layouts, gauss_otf, FX, FY, M, P  # noqa: E402

tw = v2.tw
FRACTIONS = (0.0, 0.04, 0.08, 0.15)


def powerlaw_otf(r0=0.5, beta=1.5):
    c = (np.arange(M) - M // 2) * P
    x, y = np.meshgrid(c, c)
    k = (1 + (x ** 2 + y ** 2) / r0 ** 2) ** -beta
    k /= k.sum()
    return np.real(np.fft.fft2(np.fft.ifftshift(k)))


PL = powerlaw_otf()


def truth_with_tail(s, f):
    t = Truth(s)
    core = (1 - s.fraction) * gauss_otf(s.effective_core) + s.fraction * gauss_otf(s.halo)
    phase = np.exp(-2j * np.pi * (FX * s.dx * P + FY * s.dy * P))
    t.otf = ((1 - f) * core + f * PL) * phase
    return t


def main():
    robust_kw = json.loads((ROOT / 'results' / 'robust_choice.json').read_text())
    rows = []
    for fam, sd, t in layouts():
        s = tw.Settings.preset('SEM', 'PMMA/Si', family='bowtie', seed=sd)
        plans = {'Host v2 inverse': tw.Model(s).inverse(t),
                 'Ours, nominal': v2.solve(s, t)[0],
                 'Ours, robust': robust_inverse(s, t, **robust_kw)[0],
                 'Ours, fast write': path.fast_plan(s, t)[0]}
        for f in FRACTIONS:
            tr = truth_with_tail(s, f)
            for name, d in plans.items():
                rows.append(dict(family=fam, seed=sd, tail_fraction=f, method=name,
                                 iou=round(v2.iou(tr.develop(d), t), 4)))
        print('done', fam, sd, flush=True)
    with open(ROOT / 'results' / 'powerlaw_tail.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    meths = list(dict.fromkeys(r['method'] for r in rows))
    print(f'{"tail share":>10s}' + ''.join(f'{m:>18s}' for m in meths))
    for f in FRACTIONS:
        print(f'{f:10.2f}' + ''.join(f'{np.mean([r["iou"] for r in rows if r["tail_fraction"] == f and r["method"] == m]):18.3f}' for m in meths))


if __name__ == '__main__':
    main()
