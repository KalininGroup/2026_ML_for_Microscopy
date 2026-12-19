"""Bridge to the host's TwinLitho v2.0 engine and its evaluation portal.

The host's v2 engine (third_party/twinlitho/twinlitho_workflows.py) differs a
little from the v1 benchmark engine: the beam core is widened by the probe
size, hypot(core, probe_fwhm / 2.3548), kernels are truncated to the 80 x 80
field, and a virtual instrument turns the dose map into dwell times that are
whole multiples of a clock tick. The portal (challenge.html) scores a pair of
files: the planned dose (inverse IoU) and that dose after quantization to
dwell ticks (virtual IoU).

This module lets the margin solver run on the exact v2 physics and writes the
two JSON files the portal accepts. `quantized_refine` then edits the dose on
the instrument's own dose grid, so the planned and delivered doses are the
same map and both scores agree.
"""
import json
from pathlib import Path

import numpy as np


import twinlitho_workflows as tw
from .solver import margin_inverse, margin_loss, DEFAULTS


class V2Sim:
    """forward/adjoint pair over the v2 Model, shaped for margin_inverse."""

    class _P:
        cap = tw.CAP

    def __init__(self, settings):
        self.s = settings
        self.model = tw.Model(settings)
        self.process = self._P()

    def forward(self, dose):
        return self.model.forward(dose)

    def adjoint(self, r):
        s = self.s
        # The kernels are symmetric, so the blur is its own adjoint.
        return self.model.blur(tw.shift(r, -s.dx, -s.dy, s.gain))


def iou(mask, target):
    a, b = np.asarray(mask, bool), np.asarray(target, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def develop(sim, dose):
    return tw.develop(sim.forward(dose))


def dose_quantum(settings, inst=tw.Instrument()):
    """Dose units per dwell tick."""
    factor = .01 * settings.threshold_uC_cm2 * tw.PITCH ** 2 / inst.current
    return inst.tick / factor


def deliver(dose, settings, inst=tw.Instrument()):
    """What the virtual instrument actually delivers for `dose`."""
    return np.array(tw.recipe(np.minimum(dose, tw.CAP), settings, inst)['delivered_dose'])


def quantized_refine(sim, target, dose, inst=tw.Instrument(), passes=60, k=DEFAULTS['k'],
                     margin=DEFAULTS['margin'], lam=DEFAULTS['lam']):
    """Snap to the dwell grid, then greedily move pixels by one quantum.

    Each pass takes the pixels with the largest margin-loss gradient, moves
    each by one quantum against its gradient, and keeps the move only if the
    developed IoU does not drop and the loss falls. Returns a dose that the
    instrument delivers unchanged.
    """
    q = dose_quantum(sim.s, inst)
    top = int(round(tw.CAP / q))
    steps = np.clip(np.floor(dose / q + .5), 0, top)
    to_dose = lambda n: np.minimum(n * q, tw.CAP)
    cur = to_dose(steps)
    best_iou = iou(develop(sim, cur), target)
    loss, grad = margin_loss([sim], target, cur, k, margin, lam)
    m = 64
    for _ in range(passes):
        if best_iou == 1.0 or m < 1:
            break
        order = np.argsort(-np.abs(grad).ravel())[:m]
        trial = steps.copy().ravel()
        trial[order] -= np.sign(grad.ravel()[order])
        trial = np.clip(trial, 0, top).reshape(steps.shape)
        d = to_dose(trial)
        i = iou(develop(sim, d), target)
        l2, g2 = margin_loss([sim], target, d, k, margin, lam)
        if i >= best_iou and l2 < loss:
            steps, cur, best_iou, loss, grad = trial, d, i, l2, g2
            m = min(256, m * 2)
        else:
            m //= 2
    # The recipe must reproduce this map exactly.
    delivered = deliver(cur, sim.s, inst)
    assert np.allclose(delivered, cur, atol=1e-9)
    return delivered


def solve(settings, target, inst=tw.Instrument(), quantize=True, **kw):
    """Margin solver on v2 physics, optionally followed by quantized_refine."""
    sim = V2Sim(settings)
    dose, info = margin_inverse([sim], target, **kw)
    if quantize:
        dose = quantized_refine(sim, target, dose, inst)
    return dose, info


def portal_files(settings, target, dose, inst=tw.Instrument()):
    """The (inverse, digital twin) JSON pair that challenge.html scores."""
    inv = tw.run('forward', settings, target, dose=dose)
    inv['workflow'] = 'inverse'
    inv['score_names'] = ['Our inverse']
    drive = tw.run('drive', settings, target, dose=dose, instrument=inst)
    return inv, drive


def evaluate_pair(inv, drive):
    """Python port of the portal's evaluatePair checks and scores."""
    s, t, d = _read(inv, 'inverse')
    s2, t2, d2 = _read(drive, 'drive')
    keys = ('mode', 'material', 'dx', 'dy', 'gain', 'core', 'halo', 'fraction',
            'energy_keV', 'probe_fwhm_nm', 'threshold_uC_cm2')
    assert all(getattr(s, k) == getattr(s2, k) for k in keys), 'settings differ'
    assert np.array_equal(t, t2) and np.allclose(d, d2, rtol=0, atol=1e-9), 'target or dose differs'
    r = drive['recipe']
    inst = tw.Instrument(**r['instrument'])
    delivered = deliver(d, s, inst)
    assert np.allclose(delivered, np.array(r['delivered_dose']), atol=1e-9), 'recipe mismatch'
    sim = V2Sim(s)
    p, v = iou(develop(sim, d), t), iou(develop(sim, delivered), t)
    return dict(inverse_iou=p, virtual_iou=v, mean_iou=(p + v) / 2)


def _read(r, workflow):
    assert r['schema'] == 'TwinLitho.three-modes.v1' and r['workflow'] == workflow
    assert r['pitch'] == tw.PITCH and r['cap'] == tw.CAP
    raw = r['settings']
    s = tw.Settings(**{k: raw[k] for k in tw.Settings.__dataclass_fields__})
    t = tw.array(r['target'], True)
    d = tw.array(r['planned_dose'])
    assert d.max() <= tw.CAP + 1e-9
    return s, t, d


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, allow_nan=False), encoding='utf-8')
