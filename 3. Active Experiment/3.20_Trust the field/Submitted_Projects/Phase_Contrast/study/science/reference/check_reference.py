"""Verify historical aggregate arithmetic on one magnetite recording. No reconstruction."""
import csv
import hashlib
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HASHES = {
    'origins.csv': '7f8163d60e79972ca0e57953593c3a1cad588d6656017ee1a1e325b275dbfb4f',
    'halves.csv': '46d7301241792aeb22016e9d20e631c3581a0583bb73af71ac19f6b7c6bd691f',
}


def rows(name):
    path = ROOT / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16_384:
        raise ValueError('Requires an unchanged local table: ' + name)
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != HASHES[name]:
        raise ValueError('Table fingerprint differs: ' + name)
    return list(csv.DictReader(io.StringIO(payload.decode('utf-8'))))


def agree(x, y):
    if not math.isclose(x, y, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError('Archived arithmetic is inconsistent.')


def audit():
    origins = rows('origins.csv')
    by_key = {(float(r['radius']), r['group'], r['condition']): r for r in origins}

    def value(name, radius=64, group='all', column='contrast'):
        return float(by_key[radius, group, name][column])

    width = 463
    left = (width // 8 + 3 * width // 8 - 1) / 2
    right = (5 * width // 8 + 7 * width // 8 - 1) / 2
    ramp = 2 * math.pi * (right - left) / width
    for r in origins:
        baseline = value('reference', float(r['radius']), r['group'])
        agree(float(r['contrast']) - baseline, float(r['change']))
        agree(float(r['change']) - float(r['relative']), float(r['branch_gap']))
        if r['condition'] == 'same_frequency_support':
            agree(float(r['relative']), ramp)

    halves = rows('halves.csv')
    delta = {r['term']: float(r['delta']) for r in halves}
    for r in halves:
        agree(float(r['individual_diff']) - float(r['delta']), float(r['gap']))
    a, b = delta['object'], delta['vacuum']
    agree(a - b, delta['aligned'])
    agree(a + b, delta['swapped'])
    agree(max(abs(delta['aligned']), abs(delta['swapped'])), abs(a) + abs(b))
    agree(value('reference', group='first-first') - value('reference', group='last-last'),
          float(next(r['individual_diff'] for r in halves if r['term'] == 'aligned')))

    print('One archived session. 30 object and 30 vacuum frames. No new exposures.')
    print(f'One-bin fixed-support ramp, {right-left:g} columns apart: {ramp:.6f} rad')
    for key in ('reference', 'separate_peaks', 'origin_restored', 'common140'):
        spread = abs(value(key, group='first-first') - value(key, group='last-last'))
        print(f'{key:<18} {value(key):+.6f} rad   chronological spread {spread*1000:.3f} mrad')
    for radius in (64, 8, 121.945):
        residual = value('origin_restored', radius) - value('reference', radius)
        print(f'Radius {radius:g} bins, restored minus shared: {1000*residual:+.3f} mrad')
    print(f'Object {a*1000:+.3f} and vacuum {b*1000:+.3f} mrad')
    print(f'Paired {(a-b)*1000:+.3f} and crossed {(a+b)*1000:+.3f} mrad on relative phases')
    print('PASS arithmetic. Withhold physical polarity and quantitative interpretation.')


if __name__ == '__main__':
    try:
        audit()
    except (OSError, ValueError, KeyError) as e:
        sys.exit('Withheld. ' + str(e))
