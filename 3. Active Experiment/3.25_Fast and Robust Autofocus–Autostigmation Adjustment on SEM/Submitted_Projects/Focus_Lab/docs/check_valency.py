"""Reproduce the sharpness decision from the archived Valency and SEM records."""
from pathlib import Path
import csv
import json

root = Path(__file__).resolve().parents[1]
logs = root / 'focus' / 'analysis' / 'literature'
query, = [q for q in json.loads((logs / 'All-searches.json').read_text(encoding='utf-8-sig'))
          if q['run'] == 'V5' and q['source'] == 'Valency']
print('V5', query['query'])
for paper in query['results']:
    if paper['rank'] in (1, 4):
        print(paper['rank'], paper['title'])
with (logs / 'recheck.csv').open(encoding='utf-8-sig', newline='') as handle:
    rows = list(csv.DictReader(handle))
by_policy = {}
for key in ('gradient', 'scale'):
    subset = [row for row in rows if row['policy'] == key]
    index = {row['volume']:row for row in subset}
    if len(index) != 40 or len(subset) != 40:
        raise ValueError(f'Expected one row per volume for {key}')
    by_policy[key] = index
    print(key, sum(int(r['rank']) == 1 for r in subset), 'of 40 ranked the expert first')
old, new = by_policy.values()
if old.keys() != new.keys() or sum(int(r['n']) for r in old.values()) != 25346:
    raise ValueError('Different volume sets or missing starts')
print('volume    rank before/after    exact stops before/after    starts')
for volume, a in sorted(old.items()):
    b = new[volume]
    if (a['date'], a['n']) != (b['date'], b['n']):
        raise ValueError(volume)
    if a['rank'] != b['rank']:
        print(f"{volume:10} {a['rank']:>5} / {b['rank']:<6} {a['success']:>10} / {b['success']:<8} {a['n']:>10}")
print("Retrospective score check and earlier search runs. These are not new specimens or the final controller.")