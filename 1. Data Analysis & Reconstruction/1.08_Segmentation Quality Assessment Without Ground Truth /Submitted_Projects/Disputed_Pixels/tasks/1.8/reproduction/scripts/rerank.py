"""Refit by development fold, export all candidates, score only labeled cases."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import features
import rank
import scorer


def main():
    records = features.inventory()
    rows = []
    hits = Counter()
    for rec in records.values():
        ds, case, _, paths, group = rec
        data = rank.get_features(rec)
        fixed = rank.predict(data, 'baseline')
        learned = rank.predict(data, 'learned')
        revised, _ = scorer.revise(data, rec, fixed, learned)
        if group in {records[c][-1] for c in learned[3]}:
            raise ValueError(f'Group overlap for {case}')
        if set(paths) != {r['candidate'] for r in learned[0]}:
            raise ValueError(f'Incomplete ranking for {case}')
        truth = rank.target(ds, case) if data['split'] != 'unlabeled' else None
        for method, result in zip(('baseline', 'learned', 'revised'), (fixed, learned, revised)):
            for item in result[0]:
                mask = item['candidate']
                quality = truth[mask] if truth is not None else ''
                if ds == 'sem' and item['rank'] == 1:
                    hits[method] += quality
                rows.append([ds, case, mask, method, item['rank'], item['score'], quality])
    with Path('ranking.csv').open('x', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'case', 'candidate', 'method', 'rank', 'score', 'reference'])
        writer.writerows(rows)
    print(len(records), 'cases,', len(rows) // 3, 'masks, SEM first-choice hits', dict(hits))
    if (len(records), len(rows), hits) != (236, 3756, dict(baseline=34, learned=159, revised=159)):
        raise SystemExit('Mismatch with recorded run')
    # Allow inconsequential floating-point variation in scores, but no rank changes.
    order = sorted((ds, case, mask, method, int(rank_value))
                   for ds, case, mask, method, rank_value, _, _ in rows)
    if hashlib.sha256(json.dumps(order).encode()).hexdigest() != '926bd82c5b862173b50600b5de3e4520eddc69388e790e656596abb0d268f647':
        raise SystemExit('A per-candidate rank changed. Inspect ranking.csv.')


if __name__ == '__main__':
    main()
