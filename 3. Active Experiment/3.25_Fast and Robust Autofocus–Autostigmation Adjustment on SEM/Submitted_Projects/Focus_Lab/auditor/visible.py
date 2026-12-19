"""Static metadata-aware bound. The original geometry.py is frozen for the earlier experiment."""
from collections import Counter, defaultdict
from fractions import Fraction
if __package__:
    from .geometry import point, ZERO
else:
    from geometry import point, ZERO

def audit(cases, budget=25):
    """Cases are (relative lower limits, upper limits, target offset, mass).

    An optional fifth field carries a visible step-size triple. The target stays hidden.
    The initial frame at offset zero costs one, then any in-bounds point costs one.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("The initial frame requires at least one request")
    labels = defaultdict(Counter)
    count = 0
    for case in cases:
        lower, upper, target, mass, *visible = case
        if len(visible)>1:raise ValueError("Too many metadata columns")
        step = tuple(Fraction(str(s)) for s in visible[0]) if visible else None
        if step is not None and (len(step)!=3 or min(step)<=0):
            raise ValueError("Expected three positive visible step sizes")
        lo, hi, y = map(point, (lower, upper, target))
        if not all(a <= min(t, 0) <= max(t, 0) <= b for a, b, t in zip(lo, hi, y)):
            raise ValueError("Both start and target must be inside the box")
        weight = Fraction(str(mass))
        if weight <= 0:
            raise ValueError("Each case needs positive weight")
        labels[lo, hi, step][y] += weight
        count += 1
    if not labels:
        raise ValueError("No cases to evaluate")
    total = stop = touch = Fraction(0)
    support = Counter()
    for scores in labels.values():
        group = sum(scores.values())
        total += group
        support[len(scores)] += group
        stop += scores[ZERO] if budget == 1 else max(scores.values())
        others = sorted((w for q, w in scores.items() if q != ZERO), reverse=True)
        touch += scores[ZERO] + sum(others[:budget - 1])
    return dict(cases=count, observations=len(labels), budget=budget,
                blind_stop=float(stop / total), blind_visit=float(touch / total),
                support_mass={k: float(w / total) for k, w in sorted(support.items())})


