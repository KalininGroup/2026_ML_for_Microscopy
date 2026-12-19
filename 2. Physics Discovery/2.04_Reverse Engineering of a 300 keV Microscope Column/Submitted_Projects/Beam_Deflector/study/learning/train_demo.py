"""Fit a per-view radial discrepancy model using artificial or user-supplied development summaries.

Only Python and NumPy are needed. This standalone teaching script never loads a solver, a
training archive, fitted production coefficients or an assessment panel.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import csv
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import re

import numpy as np


VIEWS = ((.85, 1., 3.), (1., 1., 3.), (1., 1.88, 3.), (1.16, 1., 3.))
COMMON = ('group', 'view', 'cx_mm', 'cy_mm', 'rms_mm', 'pixels', 'detected', 'expected')
DEVELOPMENT = COMMON + ('split', 'model_x_mm', 'model_y_mm')
MODES = ('constant', 'distance', 'local')
PENALTY = .01


@dataclass(frozen=True)
class Row:
    group: str
    view: int
    m: complex
    radius: float
    good: bool
    phase: str
    model: complex | None = None

    @property
    def inverse_ok(self):
        return self.good and abs(self.m) > .03


def project(m, model):
    """Training label in mm. The transverse residual is intentionally excluded."""
    if not abs(m) > 0:
        raise ValueError('Zero displacement has no defined radial direction.')
    return float(((model - m) * m.conjugate() / abs(m)).real)


def features(row, mode):
    """The two slopes use displacement / 20 mm and unscaled RMS radius in mm."""
    return (1., abs(row.m) / 20., row.radius)[:MODES.index(mode) + 1]


def ridge(X, y):
    """Centered ridge with an unpenalized intercept, as in the original per-view fit."""
    means = X.mean(axis=0)
    means[0] = 0.
    centered = X - means
    penalty = np.eye(X.shape[1]) * PENALTY
    penalty[0, 0] = 0.
    beta = np.linalg.solve(centered.T @ centered + penalty, centered.T @ y)
    beta[0] -= beta @ means
    return beta


def fit(rows):
    coefs = {name: [] for name in MODES}
    support = []
    for j in range(1, 5):
        good = [r for r in rows if r.phase == 'train' and r.view == j and r.good]
        if len(good) < 3:
            raise ValueError(f'View {j} needs three or more supported training groups.')
        y = np.array([project(r.m, r.model) for r in good])
        support.append(len(good))
        for mode in MODES:
            X = np.array([features(r, mode) for r in good])
            # Data-quality safeguard for user summaries, outside the historical fitting formula.
            if np.linalg.matrix_rank(X) < X.shape[1]:
                raise ValueError(f'Insufficient independent feature variation at view {j}.')
            b = ridge(X, y)
            if not np.isfinite(b).all():
                raise ValueError('Unstable feature scale.')
            coefs[mode].append(b)
    return {name: np.stack(b) for name, b in coefs.items()}, support


def correction(row, coefs, mode):
    if not row.good:
        raise ValueError('A rejected view cannot supply a correction.')
    return float(np.dot(features(row, mode), coefs[mode][row.view-1]))


def numeric(text):
    x = float(text)
    if not math.isfinite(x):
        raise ValueError('All supplied numbers must be finite.')
    return x


def parse(stream, query=False):
    fields = COMMON if query else DEVELOPMENT
    reader = csv.DictReader(stream, strict=True)
    if tuple(reader.fieldnames or ()) != fields:
        raise ValueError('Header must be ' + ','.join(fields))
    rows = []
    groups = {}
    seen = set()
    for i, q in enumerate(reader, 2):
        if None in q or None in q.values():
            raise ValueError(f'Incorrect number of fields on line {i}.')
        group = q['group']
        if not re.fullmatch('[A-Za-z][A-Za-z0-9_-]{0,63}', group):
            raise ValueError(f'Use a stable pseudonym starting with a letter on line {i}.')
        phase = 'query' if query else q['split']
        if not query and phase not in ('train', 'validation'):
            raise ValueError('Development accepts only train and validation. Exclude test labels.')
        canonical = group.lower()
        if groups.setdefault(canonical, (group, phase)) != (group, phase):
            raise ValueError('A group was renamed or split between partitions.')
        if q['view'] not in ('1', '2', '3', '4'):
            raise ValueError('Use view 1, 2, 3 or 4 in the declared order.')
        j = int(q['view'])
        if (canonical, j) in seen:
            raise ValueError('Duplicate group and view.')
        seen.add((canonical, j))
        pixels = int(q['pixels'])
        detected, expected = numeric(q['detected']), numeric(q['expected'])
        if not (0 <= pixels <= 1024**2 and detected >= pixels and expected > 0):
            raise ValueError('Invalid pixel or electron counts.')
        if not pixels:
            if detected or any(q[k] for k in ('cx_mm', 'cy_mm', 'rms_mm')):
                raise ValueError('An empty view requires zero detected count and blank geometry.')
            m, radius = 0j, 0.
        else:
            m = complex(numeric(q['cx_mm']), numeric(q['cy_mm']))
            radius = numeric(q['rms_mm'])
            if radius < 0:
                raise ValueError('RMS radius cannot be negative.')
        good = bool(pixels and max(abs(m.real), abs(m.imag)) + 2*radius < 28.672
                    and detected / expected > .985)
        model = None
        if not query:
            if good:
                model = complex(numeric(q['model_x_mm']), numeric(q['model_y_mm']))
                if not abs(m) or not math.isfinite(project(m, model)):
                    raise ValueError('A usable development view needs a finite nonzero radial direction.')
            elif q['model_x_mm'] or q['model_y_mm']:
                raise ValueError('Leave both model fields blank for rejected views.')
        rows.append(Row(group, j, m, radius, good, phase, model))
    if not groups or len(rows) != 4 * len(groups):
        raise ValueError('Include all four views of each group, including rejected ones.')
    if not query and {r.phase for r in rows} != {'train', 'validation'}:
        raise ValueError('Both train and validation groups are required.')
    return rows


def evaluate(rows, coefs):
    """Equal weight per validation group, with explicit accounting for unsupported groups."""
    groups = sorted({r.group for r in rows if r.phase == 'validation'})
    valid = {g: [] for g in groups}
    for r in rows:
        if r.phase == 'validation' and r.good:
            y = project(r.m, r.model)
            valid[r.group].append([1000 * abs(y - correction(r, coefs, k)) for k in MODES])
    errors = [np.mean(values, axis=0) for values in valid.values() if values]
    if not errors:
        raise ValueError('No supported validation groups.')
    return dict(groups=len(groups), withheld_groups=len(groups)-len(errors),
                supported_views=sum(map(len, valid.values())), attempted_views=4*len(groups),
                group_mean_absolute_radial_error_um=dict(zip(MODES, np.mean(errors, axis=0).tolist())))


def run(rows, questions=()):
    if {q.group.lower() for q in questions} & {r.group.lower() for r in rows}:
        raise ValueError('Query groups must be separate from all development groups.')
    coefs, support = fit(rows)
    output = dict(
        scope='Radial discrepancy only. No axial estimate, score or uncertainty calibration.',
        train_groups=len({r.group for r in rows if r.phase == 'train'}),
        train_support_by_view=support, coefficients={k: v.tolist() for k, v in coefs.items()},
        validation=evaluate(rows, coefs), queries=[])
    for q in questions:
        result = dict(group=q.group, view=q.view, usable_by_inversion=q.inverse_ok)
        if q.inverse_ok:
            result['radial_correction_mm'] = {k: correction(q, coefs, k) for k in MODES}
        output['queries'].append(result)
    return output


# Invented coefficients and independent factorial examples. These are never read by the production solver.
KNOWN = np.array([[.010, .040, -.012], [-.018, .025, .009],
                  [.004, -.014, .014], [.022, -.032, -.010]])


def synthetic_csv(query=False):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(COMMON if query else DEVELOPMENT)
    if query:
        groups = [('new', 13.25, 1.35)]
    else:
        groups = [('train', d, r) for d in (6., 10., 14., 18.) for r in (.6, 1.2, 1.8, 2.4)]
        groups.extend([('validation', 12., .8), ('validation', 12., 2.2),
                       ('validation', 7., 1.1), ('validation', 17., 1.9)])
    for n, (part, d, r) in enumerate(groups):
        for j, direction in enumerate((.6+.8j, 1j, -1., -.8-.6j), 1):
            m = d * direction
            base = [f'{part}{n:02}', j, m.real, m.imag, r, 120, 99900, 100000]
            if not query:
                target = KNOWN[j-1] @ [1., d/20., r]
                # Deliberate transverse discrepancy. A norm difference gives another answer.
                v = m + direction * complex(target, .02)
                base += [part, v.real, v.imag]
            writer.writerow(base)
    return stream.getvalue()


def demo():
    rows = parse(io.StringIO(synthetic_csv()))
    result = run(rows)
    print('Artificial example | four settings | measured centroids and radii in mm')
    print('16 training groups, 4 untouched validation groups. The example includes a radius effect by construction.')
    print('View      intercept      distance / 20     radius       first two terms if radius is omitted')
    for j, (a, b) in enumerate(zip(result['coefficients']['local'], result['coefficients']['distance']), 1):
        print(f'{j:>2}     {a[0]:>11.6f}      {a[1]:>11.6f}    {a[2]:>10.6f}            {b[0]:>10.6f}  {b[1]:>10.6f}')
    print('Held-out mean absolute radial error in µm, averaged over groups')
    for k, v in result['validation']['group_mean_absolute_radial_error_um'].items():
        print(f'  {k:>10}   {v:.4f}')
    print('Two validation spots in view 1 have identical 12 mm displacement.')
    for row in [r for r in rows if r.phase == 'validation' and r.view == 1][:2]:
        b = result['coefficients']
        print(f'  RMS radius {row.radius:.1f} mm    true offset {1000*project(row.m,row.model):.2f} µm'
              f'    distance {1000*correction(row,b,"distance"):.2f} µm    with radius {1000*correction(row,b,"local"):.2f} µm')
    print('These synthetic errors do not estimate calibration accuracy on an instrument.')


def check():
    """Verify the signed targets, known coefficients, ridge shrinkage and held-out split."""
    if not __debug__:
        raise ValueError('Use --check with assertions enabled.')
    example = synthetic_csv()
    rows = parse(io.StringIO(example))
    questions = parse(io.StringIO(synthetic_csv(True)), query=True)
    coefs, support = fit(rows)
    assert support == [16]*4
    close = np.testing.assert_allclose
    # Independent analytic solution for the full-factorial toy design.
    means = np.array([.6, 1.5])
    ss = np.array([.8, 7.2])
    expected = KNOWN.copy()
    expected[:, 1:] *= ss / (ss + PENALTY)
    expected[:, 0] += (KNOWN[:, 1:] - expected[:, 1:]) @ means
    simple = expected[:, :2].copy()
    simple[:, 0] += expected[:, 2] * means[1]
    close(coefs['local'], expected, atol=1e-12, rtol=0.)
    close(coefs['distance'], simple, atol=1e-12, rtol=0.)
    close(coefs['constant'][:, 0], KNOWN[:, 0] + KNOWN[:, 1:] @ means, atol=1e-12, rtol=0.)
    for j in range(1, 5):
        tr = [r for r in rows if r.view == j and r.phase == 'train']
        x = np.array([features(r, 'local') for r in tr])
        y = np.array([project(r.m, r.model) for r in tr])
        close(x @ KNOWN[j-1], y, atol=1e-12, rtol=0.)
        close(np.linalg.lstsq(x, y, rcond=None)[0], KNOWN[j-1], atol=1e-12, rtol=0.)
    validation = [r for r in rows if r.phase == 'validation']
    for q in validation:
        close(correction(q, coefs, 'local'), expected[q.view-1] @ features(q, 'local'), atol=1e-12)
    # Changing the held-out model projections cannot change a fitted coefficient.
    from dataclasses import replace
    modified = [replace(r, model=r.model + 1j) if r.phase == 'validation' else r for r in rows]
    other, _ = fit(modified)
    for mode in MODES:
        np.testing.assert_array_equal(coefs[mode], other[mode])
    stats = run(rows, questions)
    assert len(stats['queries']) == 4 and stats['validation']['groups'] == 4
    err = stats['validation']['group_mean_absolute_radial_error_um']
    assert err['local'] < err['distance']
    close(project(3+4j, 3.3+4.4j), .5)
    close(project(3+4j, 2.6+4.3j), 0., atol=1e-14)

    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError('Expected invalid input to be rejected.')

    reject(lambda: project(0j, 1j))
    reject(lambda: run(rows, [replace(questions[0], group=rows[0].group)]))
    reject(lambda: parse(io.StringIO(example.replace(',train,', ',test,', 1))))
    reject(lambda: parse(io.StringIO(example.replace(',train,', ',validation,', 1))))
    reject(lambda: parse(io.StringIO(example.replace(',99900,', ',nan,', 1))))
    reject(lambda: parse(io.StringIO(example + example.splitlines()[1] + '\n')))
    reject(lambda: parse(io.StringIO('\n'.join(example.splitlines()[:-1]))))
    reject(lambda: parse(io.StringIO(example), query=True))
    reject(lambda: fit([replace(r, radius=1.) for r in rows]))
    # Quality and inversion are separate gates; exact equality fails the strict inequalities.
    q = ','.join(COMMON) + '\n' + '\n'.join([
        'caseA,1,8,0,1,120,98500,100000', 'caseA,2,26.672,0,1,120,99900,100000',
        'caseA,3,0.03,0,0.1,120,99900,100000', 'caseA,4,,,,0,0,100000'])
    a = parse(io.StringIO(q), query=True)
    assert [v.good for v in a] == [False, False, True, False]
    assert not any(v.inverse_ok for v in a)
    assert all('radial_correction_mm' not in v for v in run(rows, a)['queries'])
    print('PASS four known fits, exact ridge shrinkage, displacement control, held-out targets, input separation and quality gates.')


def read_file(path, query=False):
    if not path.is_file() or path.suffix.lower() != '.csv':
        raise ValueError('Provide a regular CSV of development summaries or unlabelled questions.')
    with path.open(encoding='utf-8-sig', newline='') as f:
        return parse(f, query=query)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check', action='store_true', help='Check artificial examples in memory only.')
    g.add_argument('--demo', action='store_true', help='Show the worked example.')
    g.add_argument('--example-development', action='store_true', help='Print a synthetic train/validation CSV.')
    g.add_argument('--example-query', action='store_true', help='Print an unlabelled toy CSV.')
    g.add_argument('--development', type=Path, metavar='FILE.csv', help='Fit using labelled train rows only.')
    p.add_argument('--query', type=Path, metavar='FILE.csv', help='Unlabelled summaries for the fitted model.')
    a = p.parse_args()
    if a.query and not a.development:
        p.error('Use --query only with --development.')
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            if a.check:
                check()
            elif a.demo:
                demo()
            elif a.example_development or a.example_query:
                sys.stdout.write(synthetic_csv(a.example_query))
            else:
                if a.query and a.query.samefile(a.development):
                    raise ValueError('Use separate files for training and query data.')
                rows = read_file(a.development)
                questions = read_file(a.query, query=True) if a.query else []
                print(json.dumps(run(rows, questions), indent=2, allow_nan=False))
    except (OSError, csv.Error, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
