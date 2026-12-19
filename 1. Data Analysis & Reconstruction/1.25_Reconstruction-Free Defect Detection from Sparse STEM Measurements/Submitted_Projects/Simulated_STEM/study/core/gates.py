"""Audit reachability of a one-site list for Continuous. Never change any operating threshold."""
from pathlib import Path
import json
import math

HERE=Path(__file__).resolve().parent
TAGS={'10':'4','15':'6','17.5':'7','20':'8','25':'10'}
REFERENCE=128
CAP=150


def inspect(gate):
    """Strict inequality. This is a necessary arithmetic condition, not validation."""
    g=float(gate)
    if not math.isfinite(g) or g<0:
        raise ValueError('Use a finite, nonnegative Continuous gate')
    p,q=g.as_integer_ratio()
    first=p//(REFERENCE*q)+1
    possible=first==1
    if first>CAP:
        note='All nonempty lists are structurally blocked by this gate and the 150-site cap.'
    elif not possible:
        note=('A one-site list is impossible. The first candidate can still occur in a longer list. '
              'A field with exactly one true site cannot pass 90% precision and 75% recall.')
    else:
        note=('The gate permits a one-site list in principle. Ranking, the observed scores and '
              'later qualifying endpoints can still prevent one.')
    return dict(gate=g, reference_parents=REFERENCE, maximum_rank1_statistic=REFERENCE,
                rank1_endpoint_possible=possible,
                minimum_possible_nonempty_count=first if first<=CAP else None, explanation=note)


def profiles(fractions=None, arms=('direct','completed'), native=False):
    """Cross-check the compressed score boundaries with the implied maximum statistic."""
    source=json.loads((HERE/'emseek'/'thresholds.json').read_bytes())
    compiled=None
    if native:
        compiled=json.loads((HERE.parent/'optimized'/'source'/'calibration.json').read_bytes())
    data={}
    for fraction in (fractions or TAGS):
        data[fraction]={}
        for arm in arms:
            gate=source[TAGS[fraction]][arm]['continuous']
            result=inspect(gate['gate'])
            minimum=gate['minimum']
            if len(minimum)!=CAP or any((r=='never')!=(REFERENCE*k<=result['gate'])
                                      for k,r in enumerate(minimum,1)):
                raise ArithmeticError('Continuous gate and rank boundaries disagree')
            if native and (fraction!='20' or compiled[arm]['continuous']['minimum']!=minimum):
                raise ArithmeticError('Compiled and reference calibration profiles differ')
            data[fraction][arm]=result
    return data


def report(fractions=None, hypothetical=None):
    if hypothetical is not None:
        return dict(mode='hypothetical only', threshold_changed=False, audit=inspect(hypothetical))
    return dict(mode='bundled Continuous thresholds', threshold_changed=False,
                by_fraction=profiles(fractions))
