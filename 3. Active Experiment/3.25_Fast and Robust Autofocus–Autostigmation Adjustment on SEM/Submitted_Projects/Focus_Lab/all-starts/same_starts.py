"""Put the all-starts policies beside the 1,280-start comparison and report date-level intervals.

Read-only. Standard library only. Run from the repository root:

    python -I -B all-starts/same_starts.py

It prints the numbers quoted in the top-level README that no other script prints:
exact stops of four policies on the same 1,280 starts under hard limits, the
August 27 counts, and date-level intervals for two paired differences.

These are post hoc summaries of saved outcomes. The four-scale score was chosen
after seeing the same 40 volumes.
"""
from pathlib import Path
from collections import defaultdict
from itertools import product
import csv, gzip, math

here = Path(__file__).resolve().parent
study = here.parent / 'control-study'
T975_DF6 = 2.4469118511449692  # two-sided 95% Student t quantile, 6 degrees of freedom
AUGUST = '2026-08-27'

date_of = {}
with (study / 'volumes.csv').open(encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        date_of[r['volume_id']] = r['acquired_date']
dates = sorted(set(date_of.values()))
assert len(date_of) == 40 and len(dates) == 7

# Outcomes of the 1,280-start study: (section, condition, controller) -> {(volume, start): exact stop}
front = defaultdict(dict)
with (study / 'controller-results' / 'episodes.csv').open(encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        key = r['section'], r['condition'], r['controller']
        start = r['volume'], (int(r['z']), int(r['x']), int(r['y']))
        assert start not in front[key]
        front[key][start] = r['stop'] == 'success'
starts = set(front['fold', 'open', 'hybrid'])
assert len(starts) == 1280

# Outcomes of the all-starts study (hard limits, date holdouts): policy -> {(volume, start): exact stop}
every = defaultdict(dict)
for p in sorted((here / 'sem').glob('day*.csv.gz')):
    with gzip.open(p, 'rt', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            assert date_of[r['volume']] == p.name[3:13]
            start = r['volume'], (int(r['z']), int(r['x']), int(r['y']))
            assert start not in every[r['policy']]
            every[r['policy']][start] = (r['end_z'], r['end_x'], r['end_y']) == ('0', '0', '0')
assert all(len(v) == 25346 for v in every.values())


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def by_date(a, b, keys):
    """Paired difference a minus b: mean within each volume, then within each date."""
    per_volume = defaultdict(list)
    for k in keys:
        per_volume[k[0]].append(a[k] - b[k])
    per_date = defaultdict(list)
    for volume, d in per_volume.items():
        per_date[date_of[volume]].append(mean(d))
    return [mean(per_date[day]) for day in dates]


def report(label, a, b, keys):
    d = by_date(a, b, keys)
    m = mean(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    extreme = sum(abs(mean(s * x for s, x in zip(signs, d))) >= abs(m) - 1e-12
                  for signs in product((1, -1), repeat=len(d)))
    aug = d[dates.index(AUGUST)]
    print(f'{label}')
    print(f'  exact stops {sum(a[k] for k in keys)} against {sum(b[k] for k in keys)} of {len(keys)}')
    print('  by date (percentage points): ' + ' '.join(f'{100 * x:+.1f}' for x in d))
    print(f'  mean {100 * m:+.1f}, 95% t interval {100 * (m - T975_DF6 * se):+.1f} to {100 * (m + T975_DF6 * se):+.1f}, '
          f'exact sign-flip p = {extreme}/{2 ** len(d)} = {extreme / 2 ** len(d):.3f}')
    print(f'  positive on {sum(x > 0 for x in d)} of {len(d)} dates, August 27: {100 * aug:+.1f}')


def equal_volume(outcomes, keys):
    per_volume = defaultdict(list)
    for k in keys:
        per_volume[k[0]].append(outcomes[k])
    return 100 * mean(mean(v) for v in per_volume.values())


print('Same 1,280 starts, hard limits, date holdouts (exact stops)')
names = (('gradient', 'Local search'), ('hybrid', 'Learned corrections followed by search'),
         ('scale', 'Four-scale search, no learning'), ('hybrid_scale', 'Four-scale score, learned corrections then search'))
for policy, name in names:
    print(f'  {name}: {sum(every[policy][k] for k in starts)}')
for policy, key in (('gradient', ('fold', 'clamp', 'gradient')), ('hybrid', ('day', 'clamp', 'hybrid'))):
    same = sum(every[policy][k] == front[key][k] for k in starts)
    print(f'  agreement with control-study/controller-results/episodes.csv for {policy}: {same} of {len(starts)}')
    assert same == len(starts)

august = sorted(k for k in starts if date_of[k[0]] == AUGUST)
print(f'\nAugust 27, the {len(august)} starts of the 1,280-start study')
for key, name in ((('fold', 'open', 'gradient'), 'Local search'), (('day', 'open', 'ong'), 'Adapted Ong'),
                  (('day', 'open', 'map'), 'Adapted MAPFoSt'), (('day', 'open', 'learned'), 'Learned corrections alone'),
                  (('day', 'open', 'hybrid'), 'Learned corrections followed by search')):
    print(f'  default margin, {name}: {sum(front[key][k] for k in august)}')
for policy, name in names[2:]:
    print(f'  hard limits, {name}: {sum(every[policy][k] for k in august)}')

print()
report('Date-holdout hybrid minus local search, default margin, 1,280 starts',
       front['day', 'open', 'hybrid'], front['fold', 'open', 'gradient'], starts)
print()
report('Four-scale hybrid minus four-scale search, hard limits, 1,280 starts',
       every['hybrid_scale'], every['scale'], starts)
print()
everything = set(every['scale'])
report('Four-scale hybrid minus four-scale search, hard limits, all 25,346 starts',
       every['hybrid_scale'], every['scale'], everything)
print('\nEqual-volume exact stops on all 25,346 starts, hard limits (%)')
for policy, name in names:
    print(f'  {name}: {equal_volume(every[policy], everything):.2f}')
