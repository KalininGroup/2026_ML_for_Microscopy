"""Evaluate a frozen run in a separate process. Never load this module in the viewer."""
import argparse
import hashlib
import json
from itertools import permutations
from math import ceil, fsum, sqrt
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from evaluate import answers_for, outcome, read_ranking
from experiments import sha, write_csv, write_json, revision
from viewer_data import ATOL, SLOTS, TIE_POLICY, rank_span, unique_rows
from grouped_validation import RULES, checked_tables

ROOT = Path(__file__).resolve().parent


# Chelsea Zhao's selector, replayed on Dataset 3. Only aggregates enter the report.
SELECTOR_REVISION = 'd371c7383ceb2413d28bbc74fb20a463df89bcc5'
BENCHMARK_SHA256 = 'f028c633a80cc7c522185a9af27dbf6e8cf344290610d9c54f7c525b23bb4953'
BASELINE_PIXELS = '35f9b18c176793972c3a08c73f26bf3bdfddddf56eea1f3e269cf5486226e17b'
BASELINE_REFERENCE = '5de8d9f917be160698419b3490d642c7a4caed607ce1f8c1ec17ef5350c21a13'


def matches_dataset3(pixels, reference):
    """Match the team's decoded pixels and reference file, not just the frame count."""
    return pixels == BASELINE_PIXELS and reference == BASELINE_REFERENCE


def source_summary(matrix, errors, n):
    """Rows are actual sources. Only the frame histogram gives exact assignments."""
    if (len(matrix) != 4 or any(len(row) != 4 for row in matrix) or len(errors) != 5
            or any(type(x) is not int or x < 0 for row in [*matrix, errors] for x in row)
            or any(sum(row) != n for row in [*matrix, *zip(*matrix)])):
        raise ValueError('Invalid source matrix counts')
    diagonal = [matrix[i][i] for i in range(4)]
    if (sum(errors) != n or errors[1] or errors[0] > min(diagonal)
            or sum(diagonal) != sum((4-i)*count for i, count in enumerate(errors))):
        raise ValueError('Source matrix and frame error counts disagree')
    return dict(matrix=matrix, errors=errors, proofread=diagonal[0],
                exact=errors[0], correct=sum(diagonal))


def selector_summary(saved, n):
    folds = {}
    for key in ('20', '10'):
        run = saved[key]
        summary = source_summary(run['matrix'], run['errors'], n)
        ranks = run['ranks']
        if (len(ranks) != 4 or any(type(v) is not int or v < 0 for v in ranks)
                or sum(ranks) != n or ranks[0] != summary['proofread']):
            raise ValueError('Proofread rank counts disagree with the source matrix')
        folds[key] = dict(summary, ranks=ranks, top2=sum(ranks[:2]))
    quality = saved['10']['quality']
    if (any(type(quality[k]) is not int for k in ('ordered', 'best', 'within_one_point'))
            or not 0 <= quality['ordered'] <= quality['best'] <= quality['within_one_point'] <= n
            or not 0 <= quality['mean_iou'] <= quality['oracle_iou'] <= 1):
        raise ValueError('Inconsistent three-mask quality results')
    return dict(folds=folds, quality=quality)


def source_benchmark(meta, reference):
    if (meta['cases'] != 169 or meta['candidates'] != 676
            or not matches_dataset3(meta.get('pixels_sha256'), reference)):
        return None
    raw = (ROOT/'source_benchmark.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != BENCHMARK_SHA256:
        raise ValueError('Source benchmark differs from the pinned selector results')
    return dict(revision=SELECTOR_REVISION, sha256=BENCHMARK_SHA256, frames=meta['cases'],
                **selector_summary(json.loads(raw), meta['cases']))


def checked_rankings(folder, meta):
    return checked_snapshot(folder, meta)[0]


def checked_snapshot(folder, meta):
    if meta['schema'] != 1 or not meta['methods'] or meta['candidates'] != 4 * meta['cases']:
        raise ValueError('Invalid frozen experiment')
    required = {'comparisons.csv'}
    if 'grouped' in meta:
        required.update({'split.csv', 'trials.csv'})
        if not meta.get('pixels_sha256'):
            raise ValueError('Grouped evaluation needs verified pixels')
    for method in meta['methods']:
        if not re.fullmatch('[a-z][a-z0-9_]{0,39}', method):
            raise ValueError('Invalid method identifier')
        required.update([method+'/ranking.csv', method+'/priority.csv'])
    if required != meta['outputs'].keys():
        raise ValueError('Incomplete snapshot manifest')
    for path in sorted(required):
        if sha(folder/path) != meta['outputs'][path]:
            raise ValueError(f'Snapshot checksum mismatch in {path}')
    runs, cohort = {}, None
    for method, info in meta['methods'].items():
        expected = dict(method=method, direction=info['direction'], run_id=meta['run_id'],
                        tie_policy=meta.get('tie_policy'))
        if 'tie_atol' in info:
            expected['tie_atol'] = str(info['tie_atol'])
        else:
            expected['tie_atol'] = None  # Legacy snapshots must use exact equality.
        groups = read_ranking(folder/method/'ranking.csv', expected=expected)
        queue = unique_rows(folder/method/'priority.csv')
        if len(groups) != meta['cases'] or groups.keys() != queue.keys():
            raise ValueError(f'{method} · inconsistent coverage')
        population = {}
        ordered = {}
        previous = None
        for ident, q in queue.items():
            rows = groups[ident]
            row = rows[0]
            gap = float(q['gap'])
            mean = float(q['mean_disagreement'])
            missing = all(int(r['lamella_px']) == 0 for r in rows)
            if (row['bits'] not in ('8', '16') or not 0 <= mean <= .75
                    or gap != float(row['gap']) or mean != float(row['mean_disagreement'])
                    or q['no_lamella_in_any'] != str(missing)):
                raise ValueError(f'{method} · invalid queue evidence for {ident}')
            priority = (not missing, gap, -mean)
            if previous is not None and previous > priority:
                raise ValueError(f'{method} · invalid queue order')
            previous = priority
            population[ident] = (row['batch'], row['bits'], mean, missing)
            ordered[ident] = rows
        if cohort is not None and population != cohort:
            raise ValueError('Methods cover different cases or cohorts')
        cohort = population
        runs[method] = ordered
    tables = checked_tables(folder, meta, runs) if 'grouped' in meta else None
    return runs, tables


def select_rule(ranks, development):
    """Predeclared order breaks an exact tie on both development counts."""
    def totals(rule):
        selected = [rank for rank, dev in zip(ranks[rule], development) if dev]
        return selected.count(1), sum(rank <= 2 for rank in selected)
    return max(ranks, key=totals)


def trial_summary(split, scores, answers):
    ids = sorted(split)
    dev = [split[i]['split'] == 'development' for i in ids]
    ranks = {rule: [] for rule in RULES}
    for i in ids:
        for j, rule in enumerate(RULES):
            values = [scores[i, s][j] for s in SLOTS]
            ranks[rule].append(rank_span(values, scores[i, answers[i]][j], ATOL)[1])
    chosen = select_rule(ranks, dev)
    for rule, places in ranks.items():
        for name in ('development', 'validation'):
            selected = [p for p, i in zip(places, ids) if split[i]['split'] == name]
            yield dict(rule=rule, selected=rule == chosen, split=name, n=len(selected),
                       hits=selected.count(1), top2=sum(p <= 2 for p in selected))


def component_scores(scores):
    """Recover the normalized terms from the frozen trials before reading the key."""
    parts = {}
    for pair, values in scores.items():
        trial = dict(zip(RULES, values, strict=True))
        b = trial['boundary']
        # The high-vacuum and equal trials give two independent linear equations.
        v = (trial['high_vac'] - .2*b) / .8
        p = 3*trial['equal'] - b - v
        full = trial['three_way']
        if not (abs(.6*b + .4*v - trial['standard']) <= ATOL
                and abs(.5*b + .4*v + .1*p - full) <= ATOL):
            raise ValueError(f'Inconsistent frozen component scores for {pair}')
        # Retain the exact frozen baseline and original weights on surviving terms.
        parts[pair] = dict(full=full, boundary=b, vacuum=v, peer=p,
                           without_boundary=.4*v + .1*p, without_vacuum=.5*b + .1*p,
                           without_peer=.5*b + .4*v)
    return parts


def component_summary(split, parts, answers):
    """Compare leader sets and paired outcomes without selecting another rule."""
    totals = {}
    for ident, info in sorted(split.items()):
        bits, part = info['bits'], info['split']
        cohorts = (('all','all'), ('bits',bits), ('split',part),
                   ('split_bits',f'{part} {bits}-bit'))
        candidates = [parts[ident, slot] for slot in SLOTS]
        target = SLOTS.index(answers[ident])

        def result(variant):
            values = [row[variant] for row in candidates]
            cutoff = max(values) - ATOL
            leaders = {j for j, score in enumerate(values) if score >= cutoff}
            return leaders, rank_span(values, values[target], ATOL)[1]

        baseline, original = result('full')
        for variant in candidates[0]:
            leaders, last = result(variant)
            for group, value in cohorts:
                key = variant, group, value
                if key not in totals:
                    totals[key] = dict(variant=variant, group=group, value=value,
                                       n=0, hits=0, top2=0, ties=0, changed=0, gains=0, losses=0)
                row = totals[key]
                row['n'] += 1
                row['hits'] += last == 1
                row['top2'] += last <= 2
                row['ties'] += len(leaders) > 1
                row['changed'] += leaders != baseline
                row['gains'] += last == 1 and original != 1
                row['losses'] += last != 1 and original == 1
    return list(totals.values())


def observations(method, groups, answers):
    for position, (ident, rows) in enumerate(groups.items(), 1):
        first = rows[0]
        result = outcome(rows, answers[ident])
        status = 'tie' if result['tie'] else 'hit' if result['hit'] else 'miss'
        yield dict(method=method, image_id=ident, batch=first['batch'], bits=first['bits'],
                   priority=position, status=status, mean_disagreement=float(first['mean_disagreement']),
                   manual=int(all(int(r['lamella_px']) == 0 for r in rows)), **result)


def summarize(rows, fraction, group='all', value='all'):
    n = len(rows)
    hits = sum(r['hit'] for r in rows)
    p = hits/n
    # Descriptive Wilson score interval for strict top-one selection.
    z = 1.959963984540054
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*sqrt((p*(1-p)+z*z/(4*n))/n)/(1+z*z/n)
    count = ceil(fraction*n)
    flagged = sum(1-r['hit'] for r in rows[:count])
    def average(key):
        return sum(r[key] for r in rows)/n
    metrics = dict(method=rows[0]['method'], group=group, value=value, n=n,
                   hits=hits, accuracy=p, ci_low=max(0.,center-radius), ci_high=min(1.,center+radius),
                   ties=sum(r['tie'] for r in rows), tie_rate=average('tie'),
                   top2=sum(r['top2'] for r in rows), guaranteed_top2=average('top2'),
                   expected_top1=average('expected_top1'), expected_top2=average('expected_top2'),
                   mrr=average('rr'), manual=sum(r['manual'] for r in rows),
                   reviewed=count, coverage=count/n, flagged=flagged,
                   misses_reviewed=sum(r['status']=='miss' for r in rows[:count]),
                   ties_reviewed=sum(r['tie'] for r in rows[:count]),
                   capture=flagged/(n-hits) if hits<n else None,
                   random_capture=count*(1-p))
    for rank in range(1,5):
        metrics[f'rank{rank}'] = sum((r['first']<=rank<=r['last'])/(r['last']-r['first']+1)
                                     for r in rows)
    return metrics


def leave_one_group_out(split, rows):
    """Evaluate one fixed method on each whole similarity group exactly once.

    Each score uses only that image and its four masks. There is no fitting or
    rule selection, so evaluating frozen outcomes by fold is sufficient.
    """
    by_id = {r['image_id']: r for r in rows}
    if (len(by_id) != len(rows) or by_id.keys() != split.keys()
            or len({r['method'] for r in rows}) != 1):
        raise ValueError('Expected one outcome per image for a single method')
    groups = {}
    for ident in sorted(split):
        item, row = split[ident], by_id[ident]
        if row['bits'] != item['bits'] or row['bits'] not in ('8','16'):
            raise ValueError('Bit depth differs from frozen split')
        groups.setdefault(item['group'], []).append(row)
    if len(groups) < 2:
        raise ValueError('Leave-one-group-out requires at least two groups')

    def aggregate(sample):
        n = len(sample)
        hits = sum(r['hit'] for r in sample)
        top2 = sum(r['top2'] for r in sample)
        ties = sum(r['tie'] for r in sample)
        return dict(n=n, hits=hits, top2=top2, ties=ties, accuracy=hits/n,
                    guaranteed_top2=top2/n, tie_rate=ties/n,
                    mrr=fsum(r['rr'] for r in sample)/n)

    method = rows[0]['method']
    folds, summary = [], []
    for bits in ('all','8','16'):
        # Slice only after grouping. A mixed-depth fold stays intact.
        pooled, results = [], []
        for group in sorted(groups, key=int):
            held = groups[group]
            sample = held if bits=='all' else [r for r in held if r['bits']==bits]
            if not sample:
                continue
            stats = aggregate(sample)
            if bits=='all':
                depths = {r['bits'] for r in held}
                folds.append(dict(method=method, group=group, other_n=len(rows)-len(held),
                                  bits=held[0]['bits'] if len(depths)==1 else 'mixed', **stats))
            pooled.extend(sample)
            results.append(stats)
        if results:
            means = {'macro_'+k: fsum(r[k] for r in results)/len(results)
                     for k in ('accuracy','guaranteed_top2','tie_rate','mrr')}
            summary.append(dict(method=method, bits=bits, groups=len(results),
                                **aggregate(pooled), **means))
    return folds, summary


def cohort_fields(row):
    return ('batch', 'bits', 'split', 'split_bits') if 'split' in row else ('batch', 'bits')


def summaries(rows, fraction):
    yield summarize(rows, fraction)
    for field in cohort_fields(rows[0]):
        for value in sorted({r[field] for r in rows}):
            yield summarize([r for r in rows if r[field] == value], fraction, field, value)
    # A numerical tie can have a small positive raw gap. Exclude all ties from the median.
    positive = sorted(r['gap'] for r in rows if not r['tie'])
    cutoff = positive[(len(positive)-1)//2] if positive else 0
    for title, selected in [('Tied lead', [r for r in rows if r['tie']]),
                            ('Smaller gap', [r for r in rows if not r['tie'] and r['gap']<=cutoff]),
                            ('Larger gap', [r for r in rows if not r['tie'] and r['gap']>cutoff])]:
        if selected:
            yield dict(summarize(selected, fraction, 'gap', title), cutoff=cutoff)


def highlights(rows):
    """Deterministic review examples. A large raw gap is not a probability."""
    for reason, candidates, field in [
        ('largest_gap_miss', [r for r in rows if r['status']=='miss'], 'gap'),
        ('highest_disagreement', rows, 'mean_disagreement'),
        ('tie', [r for r in rows if r['tie']], 'mean_disagreement'),
        ('unique_hit', [r for r in rows if r['hit']], 'gap'),
        ('manual', [r for r in rows if r['manual']], 'mean_disagreement'),
    ]:
        if candidates:
            yield dict(reason=reason, **max(candidates, key=lambda r: r[field]))


def paired_comparisons(cases):
    """Count transitions on the same images, irrespective of each queue's order."""
    by_method = {}
    for row in cases:
        by_method.setdefault(row['method'], {})[row['image_id']] = row
    states = ('hit', 'miss', 'tie')
    for before, after in permutations(by_method, 2):
        groups = {}
        for ident, a in by_method[before].items():
            b = by_method[after][ident]
            for key in [('all','all'), *((field, a[field]) for field in cohort_fields(a))]:
                if key not in groups:
                    groups[key] = {x+'_'+y: 0 for x in states for y in states}
                groups[key][a['status']+'_'+b['status']] += 1
        for (group, value), counts in sorted(groups.items()):
            gains = counts['miss_hit'] + counts['tie_hit']
            losses = counts['hit_miss'] + counts['hit_tie']
            yield dict(baseline=before, alternative=after, group=group, value=value,
                       n=sum(counts.values()), gains=gains, losses=losses,
                       net=gains-losses, **counts)


def build(snapshot, key, output, fraction=.2):
    if not 0 < fraction <= 1:
        raise ValueError('Review fraction must be in (0, 1]')
    if output.exists():
        raise FileExistsError(output)
    manifest = snapshot/'manifest.json'
    meta = json.loads(manifest.read_text(encoding='utf-8'))
    runs, grouped = checked_snapshot(snapshot, meta)
    if grouped:
        split, scores = grouped
        parts = component_scores(scores)
    # The first access to reference labels comes after prediction integrity checks.
    answers = answers_for(key, next(iter(runs.values())).keys())
    trials = list(trial_summary(split, scores, answers)) if grouped else []
    components = component_summary(split, parts, answers) if grouped else []
    metrics, cases, examples = [], [], []
    folds, logo = [], []
    for method, groups in runs.items():
        rows = list(observations(method, groups, answers))
        if grouped:
            held_out, summary = leave_one_group_out(split, rows)
            folds.extend(held_out)
            logo.extend(summary)
            for row in rows:
                part = split[row['image_id']]['split']
                row.update(split=part, split_bits=f"{part} {row['bits']}-bit")
        cases.extend(rows)
        examples.extend(highlights(rows))
        metrics.extend(summaries(rows, fraction))
    pairs = list(paired_comparisons(cases))
    overview = [r for r in metrics if r['group'] != 'gap']
    gaps = [r for r in metrics if r['group']=='gap']
    template = ROOT/'evaluation.html'
    reference = sha(key)
    benchmark = source_benchmark(meta, reference)
    payload = dict(classifier=benchmark, run=meta['run_id'], experiment=meta['experiment_id'], fraction=fraction,
                   trials=trials, logo=logo, components=components, tie_policy=meta.get('tie_policy'),
                   methods={k:v['name'] for k,v in meta['methods'].items()}, metrics=metrics, pairs=pairs)
    encoded = json.dumps(payload, allow_nan=False).replace('<', r'\u003c')
    html = template.read_text(encoding='utf-8').replace('__RESULTS__', encoded)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp)/'report'
        (dest/'private').mkdir(parents=True)
        write_csv(dest/'metrics.csv', overview)
        if grouped:
            write_csv(dest/'selection.csv', trials)
            write_csv(dest/'logo.csv', logo)
            write_csv(dest/'components.csv', components)
            # A singleton group's results can reveal a case outcome.
            write_csv(dest/'private/logo_folds.csv', folds)
        write_csv(dest/'gaps.csv', gaps)
        if pairs:
            write_csv(dest/'paired.csv', pairs)
        write_csv(dest/'private/cases.csv', cases)
        write_csv(dest/'private/highlights.csv', examples)
        (dest/'dashboard.html').write_text(html, encoding='utf-8')
        outputs = {p.relative_to(dest).as_posix(): sha(p) for p in dest.rglob('*') if p.is_file()}
        write_json(dest/'report.json', dict(schema=1, run=meta['run_id'], experiment=meta['experiment_id'],
                   tie_policy=meta.get('tie_policy'), grouped=meta.get('grouped'),
                   selected_rule=next((r['rule'] for r in trials if r['selected']), None),
                   review_fraction=fraction, prediction_manifest_sha256=sha(manifest),
                   reference_sha256=reference, revision=revision(), outputs=outputs,
                   classifier_revision=benchmark['revision'] if benchmark else None,
                   sources={name:sha(ROOT/name) for name in
                            ('evaluation_report.py','evaluate.py','evaluation.html','source_benchmark.json','viewer_data.py','experiments.py','review.py','requirements.txt','grouped_validation.py')}))
        dest.rename(output)
    return [row for row in overview if row['group']=='all']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('key', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--review-fraction', type=float, default=.2)
    args = parser.parse_args()
    try:
        results = build(args.snapshot, args.key, args.output, args.review_fraction)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f'Check snapshot, reference and new output directory ({exc})')
    print('Released data only · unique wins / total · guaranteed top two · first-place ties')
    for r in results:
        print(f"{r['method']:16} {r['hits']}/{r['n']}   {r['top2']}   {r['ties']}")
    print('Open', args.output/'dashboard.html')


if __name__ == '__main__':
    main()
