"""Additional analytic implication of the sealed weights, derived after scoring.

Bound variations of the *input reports* in the known fields, as well as
test all inverse profiles and calibrations allowed by those reports.
No native access. Run replay.py first to prove the frozen penalty tables.
"""
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError('Enable assertions.')
sys.path.insert(0,str(Path(__file__).resolve().parent))
from receipt import check_inputs
from certificate import U, weights, sequence, load_loss
from settings import HEIGHTS, KAPPA, EPS, TV
from truth import T, I, M, exp, S


def aperture_derivative(r,a):
    # dM/da = (a*r^2/2) sum_{k>=0} (ar/2)^(2k) / (k! (k+2)!).
    q = (r*a/2)**2
    assert q.h<=S//4 and a*r*r/2<I(2)
    value = a*r*r/4
    total = value
    for k in range(1,24):
        value = value*q/(k*(k+2))
        total += value
    # Beyond k=23: coefficient <=2, ratio <=1/4, remaining tail < 1/S.
    assert 4*S < 4**24*factorial(24)*factorial(26)
    return total+I.box(0,1)


def true_report_interval(z):
    # The + orientation. The other orientation negates this entire interval.
    a = I('.396','.404')
    dz = I('-.005','.005')

    def evaluate(mult,delta):
        return KAPPA*sum(c*r*r*mult(r)*exp(-r*(I(z)-4+delta)) for r,c in T)
    da = evaluate(lambda r:aperture_derivative(r,a),dz)
    dd = evaluate(lambda r:-r*M(r,a),dz)
    assert da>0 and (dd>0 or dd<0)
    lo,hi = (I('-.005'),I('.005')) if dd>0 else (I('.005'),I('-.005'))
    lower = evaluate(lambda r:M(r,I('.396')),lo)
    upper = evaluate(lambda r:M(r,I('.404')),hi)
    return I.box(lower.l,upper.h)


def main():
    check_inputs()
    # Monotonicity of the positive semicircle series and the offset factor
    # bounds the total variation on the entire common calibration rectangle.
    worst = sum(abs(c)*r*r*M(r,I('.404'))*exp(r*I('.505')) for r,c in T)
    assert worst<TV
    print('Continuous registered TV upper bound',worst.as_str(12)[1])
    for arm,heights in HEIGHTS.items():
        ideal = [true_report_interval(z) for z in heights]
        print(arm,'ideal B intervals in Hz',[u.as_str(9) for u in ideal])
        for sgn,field,wanted in [(-1,'A','far'),(1,'B','near')]:
            # ANY new reported y within EPS of the calibrated physical field.
            # penalty already includes another EPS for the inverse uncertainty.
            lower = []
            for (band,vertex,d),row,charge in zip(sequence(),weights(arm),load_loss(arm),strict=True):
                if band!=wanted:
                    continue
                sum_lower = sum(min(sgn*w*x.l,sgn*w*x.h) for w,x in zip(row,ideal,strict=True))
                pessimistic = F(sum_lower,S)-EPS*sum(abs(w) for w in row)
                lower.append((pessimistic/KAPPA-charge)/U)
            assert len(lower)=={'far':1368,'near':1530}[wanted]
            assert min(lower)>F('.001')
            # The true registered profile fits every such perturbed tape. Both
            # conclusions cannot pass since each witness is outside the other band.
            value = I(min(lower)*1000).as_str(6)[0]
            print(field,arm,wanted,'uniform lower bound',value,'micro-eV')
    print('Conditional analytic extension verified. No off-nominal sessions.')


if __name__=='__main__':
    main()
