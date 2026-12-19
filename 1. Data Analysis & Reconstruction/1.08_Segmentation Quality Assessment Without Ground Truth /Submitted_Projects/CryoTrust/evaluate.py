"""Offline evaluation only. Preserve the historical evaluate(ranking, key) tuple."""
import argparse
from collections import defaultdict
from math import isfinite
from pathlib import Path

from viewer_data import METHODS, TIE_POLICY, leader_count, rank_span, records, SLOTS, tie_tolerance, unique_rows


def answers_for(key, ids, *, exact=True):
    rows = unique_rows(Path(key))
    if not ids or not ids <= rows.keys() or (exact and ids != rows.keys()):
        raise ValueError('Ranking and reference IDs do not match')
    answers = {}
    for ident in ids:
        if not all(rows[ident].get(s) for s in SLOTS):
            raise ValueError(f'{ident} · incomplete reference row')
        slots = [s for s in SLOTS if rows[ident][s] == 'proofread']
        if len(slots) != 1:
            raise ValueError(f'{ident} · expected exactly one proofread candidate')
        answers[ident] = slots[0]
    return answers


def read_ranking(path, *, expected=None):
    """Validate one method and sort by score, independent of CSV row order."""
    rows = records(path)
    if not rows:
        raise ValueError('Empty ranking')
    columns = rows[0].keys()
    extended = bool({'method', 'method_score', 'direction'} & columns)
    required = {'image_id', 'label'}
    required.update({'method', 'direction', 'method_score'} if extended else {'score'})
    if not required <= columns or (expected and not extended):
        raise ValueError(f'{path} · incomplete score metadata')
    method = rows[0].get('method', 'score')
    direction = rows[0].get('direction', 'higher')
    if not method or direction not in ('higher', 'lower'):
        raise ValueError('Missing method or invalid direction')
    # Earlier snapshots have no tie_atol column and always used exact ties.
    tolerance = float(rows[0].get('tie_atol', 0))
    policy = rows[0].get('tie_policy')
    if policy is not None and (policy != TIE_POLICY or 'tie_atol' not in columns):
        raise ValueError('Unknown or incomplete tie policy')
    required_tol = tie_tolerance(method) if policy or method in METHODS else 0.
    if 'tie_atol' in columns and tolerance != required_tol:
        raise ValueError('Unexpected tie tolerance for method')
    field = 'method_score' if extended else 'score'
    groups = defaultdict(list)
    for row in rows:
        ident = row['image_id']
        if not ident or any(row.get(k) != rows[0].get(k)
                            for k in ('method', 'direction', 'run_id', 'experiment_id', 'tie_atol', 'tie_policy')):
            raise ValueError('Mixed ranking metadata or empty image ID')
        if expected and any(row.get(k) != value for k, value in expected.items()):
            raise ValueError(f'{ident} · ranking differs from method manifest')
        value = float(row[field])
        if not isfinite(value):
            raise ValueError(f'{ident} · non-finite score')
        row['_utility'] = value if direction == 'higher' else -value
        groups[ident].append(row)
    for ident, group in groups.items():
        if sorted(r['label'] for r in group) != list(SLOTS):
            raise ValueError(f'{ident} · need exactly one mask per slot A–D')
        if any(len({r.get(k) for r in group}) != 1 for k in ('batch', 'bits', 'mean_disagreement')):
            raise ValueError(f'{ident} · inconsistent case metadata')
        group.sort(key=lambda r: (-r['_utility'], int(r.get('rank', 0))))
        best = group[0]['_utility']
        gap = best - group[1]['_utility']
        if not isfinite(gap):
            raise ValueError(f'{ident} · non-finite gap')
        leaders = count_leaders(group)
        for pos, r in enumerate(group, 1):
            tied = leaders > 1 and pos <= leaders
            if (('rank' in r and int(r['rank']) != pos)
                    or ('tied_first' in r and r['tied_first'] != str(tied))
                    or ('gap' in r and float(r['gap']) != gap)):
                raise ValueError(f'{ident} · inconsistent rank, tie or gap')
    return groups


def count_leaders(rows):
    scores = [r['_utility'] for r in rows]
    tolerance = float(rows[0].get('tie_atol', 0))
    if rows[0].get('tie_policy') == TIE_POLICY:
        return leader_count(scores, tolerance)
    return sum(abs(scores[0] - v) <= tolerance for v in scores)


def outcome(rows, target):
    scores = [r['_utility'] for r in rows]
    value = next(r['_utility'] for r in rows if r['label'] == target)
    leaders = count_leaders(rows)
    if rows[0].get('tie_policy') == TIE_POLICY:
        first, last = rank_span(scores, value, float(rows[0]['tie_atol']))
    else:
        # Preserve legacy snapshots that applied tolerance only at first place.
        first, last = rank_span(scores, value, 0.)
        if first <= leaders:
            first, last = 1, leaders
    span = last - first + 1
    tied = leaders > 1
    return dict(hit=int(last == 1), tie=int(tied), top2=int(last <= 2),
                first=first, last=last, gap=scores[0]-scores[1],
                expected_top1=float(first == 1)/span,
                expected_top2=max(0, min(2, last)-first+1)/span,
                rr=sum(1/p for p in range(first, last+1))/span)


def evaluate(ranking, key):
    groups = read_ranking(ranking)
    # A legacy --limit run may use the full key. Snapshot evaluation requires exact IDs.
    answers = answers_for(key, groups.keys(), exact=False)
    results = [outcome(rows, answers[i]) for i, rows in groups.items()]
    return sum(x['hit'] for x in results), sum(x['tie'] for x in results), len(results)


def metrics(ranking, key):
    """Require complete coverage for the submission, preserving evaluate for samples."""
    groups = read_ranking(Path(ranking))
    answers = answers_for(key, groups.keys())
    results = [outcome(rows, answers[i]) for i, rows in groups.items()]
    return (sum(r["hit"] for r in results), sum(r["tie"] for r in results),
            len(results), sum(r["top2"] for r in results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ranking', type=Path)
    parser.add_argument('key', type=Path)
    parser.add_argument("--complete", action="store_true", help="Require every reference ID")
    args = parser.parse_args()
    if args.complete:
        hits, ties, n, top = metrics(args.ranking, args.key)
        print(f"Unique first {hits}/{n} ({hits/n:.2%}), guaranteed top two {top}/{n}, ties {ties}")
    else:
        hits, ties, n = evaluate(args.ranking, args.key)
        print(f"Unique correct winners {hits}/{n} ({hits/n:.1%}), ties {ties}")
