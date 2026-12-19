"""Validate the two blind CSV formats exported by nuh/ranking at ce22225."""
import math

from viewer_data import priority_order, records

METHODS = {'combined': 'score', 'contrast': 'contrast'}
# Run01 differs by at most four units in the last place on these auxiliary fields.
AUXILIARY_ULPS = 4
EVIDENCE = ('batch', 'bits', 'peer', 'edge', 'starter', 'coverage', 'continuity',
            'contrast', 'components', 'lamella_px', 'defect_px', 'shape', 'score')


def check_row(row, expected, context):
    if row.keys() != expected.keys():
        raise ValueError(f'{context} · unexpected columns {sorted(row.keys() ^ expected.keys())}')
    for key, value in expected.items():
        if isinstance(value, float):
            parsed = float(row[key])
            # Keep active scores and priority evidence exact, independently of ties.
            limit = AUXILIARY_ULPS * math.ulp(value) if key in ('edge', 'starter') else 0.
            matches = math.isfinite(parsed) and abs(parsed - value) <= limit
        else:
            matches = row[key] == str(value)
        if not matches:
            raise ValueError(f'{context} · inconsistent {key}')


def validate_tables(runs, ranking, priority, *, method=None):
    """A sample must contain both methods for one case. A run must cover every case."""
    if not runs or not ranking or not priority:
        raise ValueError('Handoff requires saved rankings and nonempty tables')
    sample = method is None
    methods = list(METHODS) if sample else [method]
    ids = {r['image_id'] for r in ranking}
    if sample and len(ids) != 1:
        raise ValueError('Expected a single image in the sample')
    expected = {}
    queue = []
    for name in methods:
        cases = runs[METHODS[name]]
        if sample:
            cases = [c for c in cases if c['id'] in ids]
        for case in sorted(cases, key=lambda c: (*priority_order(c), c['id'])):
            ident = case['id']
            lead = case['rows'][0]
            queue.append(dict(image_id=ident, method=name, gap=case['gap'],
                              mean_disagreement=case['mean'], no_lamella_in_any=case['missing'],
                              top_label=lead['label'], tied_first=lead['tied_first']))
            for r in case['rows']:
                entry = {k: r[k] for k in EVIDENCE}
                entry.update(image_id=ident, method=name, label=r['label'], rank=r['rank'],
                             method_score=r['method_score'], tied_first=r['tied_first'])
                expected[name, ident, r['label']] = entry
    for row in ranking:
        slot = row['method'], row['image_id'], row['label']
        if slot not in expected:
            raise ValueError(f'Unknown or duplicate ranking slot {slot}')
        check_row(row, expected.pop(slot), str(slot))
    if expected or len(priority) != len(queue):
        raise ValueError('Incomplete ranking or incorrect priority coverage')
    if sample:
        priority = sorted(priority, key=lambda p: p['method'])
    for row, item in zip(priority, queue):
        check_row(row, item, f"priority for {item['image_id']}")
    return len(ids)


def check_folder(runs, folder, *, method=None):
    paths = [folder/name for name in ('ranking.csv', 'priority.csv')]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError('Expected regular ranking.csv and priority.csv files')
    try:
        return validate_tables(runs, *(records(p) for p in paths), method=method)
    except KeyError as exc:
        raise ValueError(f'Missing handoff or base ranking field {exc}') from exc
