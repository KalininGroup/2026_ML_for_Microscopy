"""One view of a replay prefix. No scene ID, simulated truth or future data."""
import numpy as np
from holo_challenge.core import Replay, estimate, measurement, sideband_wave

LOOKS = (4, 8, 16)
LIMIT = .03
# Declared simulation prior. Never infer this value from evaluation truth.
Y, X = np.indices((128, 128)) / 128
VACUUM = measurement(.12*np.cos(2*np.pi*Y) + .07*np.sin(2*np.pi*X))


def phase(z):
    p = np.unwrap(np.unwrap(np.angle(z), axis=0), axis=1)
    return p - p.mean()


def decide(e, *, calibrated):
    """Stop immediately on failure. No acceptance without a reference assumption."""
    if e['visibility'] < .08:
        return 'flag', 'weak fringes'
    if not calibrated:
        return 'flag', 'shared offset unidentifiable without reference prior'
    if e['gap'] > LIMIT + e['ref95']:
        return 'flag', 'reference outside prior'
    if e['risk'] <= LIMIT:
        return 'accept', 'conditional on reference prior'
    if e['object_frames'] == LOOKS[-1]:
        return 'flag', 'precision budget exhausted'
    return 'reacquire', 'take additional independent pairs'


def prefixes(stream: Replay, *, calibrated=False):
    """Generator suspends before requesting another frame. Client may break on stop."""
    maps, vis, refs = [], [], []
    for n in range(1, LOOKS[-1]+1):
        obj, ref = stream.next_pair()
        ow, ov = sideband_wave(obj)
        rw, rv = sideband_wave(ref)
        maps.append(phase(ow*rw.conj()))
        refs.append(measurement(phase(rw)))
        vis.append(min(ov, rv))
        if n not in LOOKS:
            continue
        e = estimate(maps, vis, planned_looks=len(LOOKS))
        e['starter'] = e.pop('decision')
        gap = abs(float(np.mean(refs))-VACUUM)
        ref95 = float(1.96*np.std(refs, ddof=1)/np.sqrt(n))
        # Excess beyond reference shot scatter acts as a systematic alarm.
        # This ranking statistic is not a confidence bound.
        risk = e['half_width_rad'] + max(0., gap-ref95)
        e.update(gap=gap, ref95=ref95, risk=risk)
        e['decision'], e['reason'] = decide(e, calibrated=calibrated)
        yield e, np.mean(maps, axis=0), np.std(maps, axis=0, ddof=1)/np.sqrt(n)


def acquire(stream, *, calibrated=False):
    for e, p, se in prefixes(stream, calibrated=calibrated):
        if e['decision'] != 'reacquire':
            return e, p, se


ARMS = ('fixed4', 'fixed16', 'starter', 'time', 'noise', 'reference', 'online')


def select(histories, arm):
    """One selected look and decision per scene. Batch ranks use fixed 16 only."""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in ('time', 'noise', 'reference'):
        def risk(i):
            e = histories[i][-1]
            if arm == 'time':
                return e['elapsed']
            key = 'risk' if arm == 'reference' else 'half_width_rad'
            return e['visibility'] < .08, e[key], e['elapsed']
        order = sorted(range(len(histories)), key=risk)
        keep = set(order[:len(order)//2])
        return [(2, 'accept' if i in keep else 'flag') for i in range(len(order))]
    chosen = []
    for hist in histories:
        if arm.startswith('fixed'):
            chosen.append((0 if arm == 'fixed4' else 2, 'accept'))
            continue
        for j, e in enumerate(hist):
            if arm == 'online':
                decision = e['decision']
            else:
                decision = {'invalid':'flag', 'accept':'accept',
                            'acquire_more':'reacquire'}[e['starter']]
            if decision != 'reacquire' or j == 2:
                chosen.append((j, 'accept' if decision == 'accept' else 'flag'))
                break
    return chosen
