"""What can static SEM travel limits reveal without any pixel observations?"""
import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

ZERO = (0, 0, 0)


def point(values):
    xyz = tuple(values)
    if len(xyz) != 3 or any(type(x) is not int for x in xyz):
        raise ValueError("Expected three integer coordinates in focus, X, Y order")
    return xyz


def audit(cases, budget=25):
    """Cases are (relative lower limits, upper limits, target offset, mass).

    The target is an evaluator label. The blind observer sees only both limits.
    The initial frame at offset zero costs one, then any in-bounds point costs one.
    """
    if type(budget) is not int or budget < 1:
        raise ValueError("The initial frame requires at least one request")
    labels = defaultdict(Counter)
    count = 0
    for lower, upper, target, mass in cases:
        lo, hi, y = map(point, (lower, upper, target))
        if not all(a <= min(t, 0) <= max(t, 0) <= b for a, b, t in zip(lo, hi, y)):
            raise ValueError("Both start and target must be inside the box")
        weight = Fraction(str(mass))
        if weight <= 0:
            raise ValueError("Each case needs positive weight")
        labels[lo, hi][y] += weight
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


def placements(design, width):
    """Generate exact relative limits from three explicitly defined designs."""
    if type(width) is not int or width < 2:
        raise ValueError("Width must be an integer of at least two")
    if design == 'balanced':
        # Lower corner = -k, local start = r. Target at physical origin.
        for start in product(range(width), repeat=3):
            lower = tuple(-s for s in start)
            upper = tuple(width - 1 - s for s in start)
            for k in product(range(width), repeat=3):
                yield lower, upper, tuple(t - s for t, s in zip(k, start)), 1
        return
    if design not in ('wall', 'translated') or width not in (7, 9, 11):
        raise ValueError("Archived grids have widths 7, 9 or 11")
    h = width // 2
    if design == 'wall':
        offsets = [tuple(sign if j == axis else 0 for j in range(3))
                   for axis in range(3) for sign in (-1, 1)]
    else:
        offsets = product((-1, 1), repeat=3)
    for center in offsets:
        if design == 'wall':
            lo = tuple(-1 if c == 1 else -h for c in center)
            hi = tuple(1 if c == -1 else h for c in center)
            starts = [range(a + 1, b) for a, b in zip(lo, hi)]
        else:
            m = h - 1
            lo = tuple(c - m for c in center)
            hi = tuple(c + m for c in center)
            starts = [range(max(-m, a), min(m, b) + 1) for a, b in zip(lo, hi)]
        for q in product(*starts):
            yield (tuple(a - s for a, s in zip(lo, q)),
                   tuple(b - s for b, s in zip(hi, q)),
                   tuple(-s for s in q), 1)


def csv_cases(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            def xyz(prefix):
                return tuple(int(row[prefix + '_' + axis]) for axis in ('z', 'x', 'y'))
            yield xyz('lower'), xyz('upper'), xyz('target'), row.get('weight', '1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--csv', type=Path, help='Finite weighted cases with relative limits')
    source.add_argument('--design', choices=['wall', 'translated', 'balanced'])
    parser.add_argument('--width', type=int)
    parser.add_argument('--budget', type=int, default=25)
    args = parser.parse_args()
    if args.csv and args.width is not None:
        parser.error('Width applies only to built-in designs')
    if args.design == 'balanced' and args.width not in range(2, 8):
        parser.error('Use width 2 through 7 for the enumerated balanced example')
    try:
        cases = csv_cases(args.csv) if args.csv else placements(args.design, args.width)
        print(json.dumps(audit(cases, args.budget), indent=2))
    except (ValueError, KeyError, OSError, ZeroDivisionError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

