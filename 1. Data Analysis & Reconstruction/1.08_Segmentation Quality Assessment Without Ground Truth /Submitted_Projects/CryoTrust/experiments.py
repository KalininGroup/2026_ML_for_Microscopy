"""Blind rankings, keyed feature imports and reproducible experiment exports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory
from itertools import permutations
from importlib.metadata import version

from viewer_data import SLOTS, TIE_POLICY, priority_order, ranked_case, records, saved_runs, tie_tolerance, unique_rows

BUILTINS = {
    'score': ('Combined score', 'Within-image ranks of peer agreement, boundary contrast and shape. Masks without lamella score −1.'),
    'contrast': ('Boundary contrast', 'Brightness change across the specimen boundary at two distances.'),
    'peer': ('Peer Dice', 'Average foreground class overlap with the other three masks.'),
    'edge': ('Edge support', 'Mean normalized image gradient at the mask boundaries.'),
    'shape': ('Shape', 'Mean of the within-image ranks for coating coverage and lamella continuity.'),
    'starter': ('Starter score', 'Equal-weight average of peer Dice and edge support.'),
}
RULE = 'Missing lamella first, then smallest raw gap, then largest mean disagreement. Compare directly with the leader for tied_first and with the reference for rank bounds using each method’s tie_atol.'


def sha(path):
    with path.open('rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def runtime():
    return {'python': platform.python_version(),
            **{name: version(name) for name in ('numpy', 'scipy', 'Pillow')}}


def revision():
    """A source archive can run without Git. Never report a parent project's HEAD."""
    root = Path(__file__).resolve().parent
    if (root / '.git').exists():
        def git(*args):
            return subprocess.check_output(['git', *args], cwd=root, text=True,
                                           stderr=subprocess.DEVNULL, timeout=5).strip()
        try:
            return {'head': git('rev-parse', 'HEAD'),
                    'dirty': bool(git('status', '--porcelain', '--untracked-files=normal',
                                      '--', '*.py', 'viewer', 'requirements.txt', 'demo.py'))}
        except (OSError, subprocess.SubprocessError):
            pass
    archive = root / 'source.json'
    if archive.is_file():
        provenance = json.loads(archive.read_text(encoding='utf-8'))
        return {'head': None, 'dirty': None, 'packaged_from': provenance.get('revision')}
    return {'head': None, 'dirty': None}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def csv_path(folder, filename):
    if (not isinstance(filename, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*\.csv', filename)
            or filename.lower() in {'key.csv', 'mask_index.csv', 'evaluation.csv'}):
        raise ValueError('Expected a blind CSV filename inside the bundle')
    path = folder / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'{filename} must be a regular file in the bundle')
    return path


def descriptor(spec, used):
    if not isinstance(spec, dict):
        raise ValueError('Each signal must be a JSON object')
    kind = spec.get('kind')
    if kind not in ('method', 'feature'):
        raise ValueError('Signal kind must be method or feature')
    fields = {'id','kind','name','file','version','description'}
    fields.update({'priority','direction'} if kind == 'method' else {'unit'})
    if set(spec) - fields:
        raise ValueError(f'Unexpected {kind} fields: {sorted(set(spec)-fields)}')
    for field in fields - {'priority','file'}:
        if field in ('unit', 'description') and field not in spec:
            continue
        value = spec.get(field)
        if (not isinstance(value, str) or not value.strip() or not value.isprintable()
                or len(value) > (320 if field == 'description' else 64)):
            raise ValueError(f'Invalid {kind} field {field}')
    key = spec['id']
    if key in used or not re.fullmatch('[a-z][a-z0-9_]{0,39}', key):
        raise ValueError(f'Invalid or reserved signal id: {key}')
    used.add(key)
    if kind == 'method' and spec['direction'] not in ('higher','lower'):
        raise ValueError(f'{key} needs direction higher or lower')
    return {k: v for k,v in spec.items() if k not in ('file','priority')}


def read_signal(path, expected, method):
    rows = records(path)
    required = {'image_id','label','value'}
    if not rows or set(rows[0]) not in ([required, required | {'rank'}] if method else [required]):
        raise ValueError(f'{path.name} needs image_id,label,value and only methods allow optional rank')
    values, positions = {}, {}
    for n, row in enumerate(rows, 2):
        pair = row['image_id'], row['label']
        if pair not in expected or pair in values:
            raise ValueError(f'{path.name} line {n}: unexpected or repeated slot {pair}')
        try:
            number = float(row['value'])
            if not math.isfinite(number):
                raise ValueError
            if 'rank' in row:
                positions[pair] = int(row['rank'])
        except ValueError as exc:
            raise ValueError(f'{path.name} line {n}: invalid numeric value or rank at {pair}') from exc
        values[pair] = number
    if missing := expected - values.keys():
        raise ValueError(f'{path.name} missing {len(missing)} slots, first {min(missing)}')
    return values, positions


def check_priority(path, queue):
    supplied = unique_rows(path)
    if list(supplied) != [c['id'] for c in queue]:
        raise ValueError(f'{path.name} queue IDs or order do not match the derived ranking')
    for case, row in zip(queue, supplied.values()):
        try:
            valid = (set(row) == {'image_id','gap','mean_disagreement','no_lamella_in_any'}
                     and row['no_lamella_in_any'] == str(case['missing'])
                     and float(row['gap']) >= 0 and 0 <= float(row['mean_disagreement']) <= .75
                     and math.isclose(float(row['gap']), case['gap'], abs_tol=1e-10)
                     and math.isclose(float(row['mean_disagreement']), case['mean'], abs_tol=1e-10))
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"{path.name} queue mismatch for {case['id']}")


def build_catalog(root, index, folder=None, bundle=None, ranking_runs=None):
    digest = hashlib.sha256((root / 'data.csv').read_bytes())
    inputs = {'data.csv': sha(root / 'data.csv')}
    runs = saved_runs(folder, index) if folder else {}
    if folder:
        for name in ('ranking.csv','priority.csv'):
            digest.update((folder / name).read_bytes())
            inputs[name] = sha(folder / name)
    base_id = digest.hexdigest()[:12]  # Keep existing saved reviews addressable.
    base = runs.get('score', [])
    candidates = [r for c in base for r in c['rows']]
    methods, features = {}, {}
    for key, (name, description) in BUILTINS.items():
        if key not in ('score','contrast') and not (candidates and all(key in r for r in candidates)):
            continue
        methods[key] = dict(name=name, direction='higher', description=description,
                            version='starter', source='built-in', tie_atol=tie_tolerance(key))
        if key in runs or not base:
            continue
        queue = [ranked_case(c['id'], sorted(c['rows'], key=lambda r: r['label']), key, c['mean'])
                 for c in base]
        runs[key] = sorted(queue, key=lambda c: (*priority_order(c), c['id']))

    if bundle:
        if not base:
            raise ValueError('A bundle requires saved ranking.csv and priority.csv')
        spec_path = bundle / 'methods.json'
        spec = json.loads(spec_path.read_text(encoding='utf-8'))
        if (not isinstance(spec, dict) or set(spec) != {'schema','base_run_id','signals'}
                or spec['schema'] != 1 or not isinstance(spec['signals'],list) or not spec['signals']):
            raise ValueError('Expected methods.json schema 1 with base_run_id and a nonempty signals list')
        if spec['base_run_id'] != base_id:
            raise ValueError(f'base_run_id must match the loaded run {base_id}')
        inputs['methods.json'] = sha(spec_path)
        used = set(BUILTINS) | {'rank','label','image_id','batch','bits','coverage','continuity',
                                'components','lamella_px','defect_px','method_score','tied_first',
                                'constructor','prototype','key','origin','proofread'}
        expected = {(ident, slot) for ident in index for slot in SLOTS}
        for signal in spec['signals']:
            info = descriptor(signal, used)
            key = info['id']
            path = csv_path(bundle, signal.get('file'))
            values, ranks = read_signal(path, expected, info['kind']=='method')
            inputs[key+'/values'] = sha(path)
            if info['kind'] == 'feature':
                features[key] = info
                for queue in runs.values():
                    for case in queue:
                        for row in case['rows']:
                            row['feature_'+key] = values[case['id'], row['label']]
                continue

            methods[key] = dict(info, source='imported', tie_atol=tie_tolerance(key))
            queue = []
            for case in base:
                ident = case['id']
                rows = [dict(row, method_score=values[ident, row['label']]) for row in case['rows']]
                rows.sort(key=lambda r: ranks[ident,r['label']] if ranks else r['label'])
                ranked = ranked_case(ident, rows, 'method_score', case['mean'],
                                     lower=info['direction']=='lower', method_id=key)
                if ranks and any(ranks[ident,r['label']] != r['rank'] for r in ranked['rows']):
                    raise ValueError(f'{key} · inconsistent rank at {ident}')
                queue.append(ranked)
            queue.sort(key=lambda c: (*priority_order(c), c['id']))
            if 'priority' in signal:
                priority = csv_path(bundle, signal['priority'])
                check_priority(priority, queue)
                inputs[key+'/queue'] = sha(priority)
            runs[key] = queue
        digest.update(canonical([inputs, TIE_POLICY]))
    sources = ['quality.py','review.py','prepare.py','experiments.py','viewer_data.py','app.py',
               'structural_diagnostics.py',
               'viewer/viewer.js','viewer/science.js','viewer/methods.js',
               'viewer/profiles.js','viewer/profiles.css',
               'viewer/index.html','viewer/viewer.css','viewer/methods.css',
               'viewer/independent.html','viewer/independent.css','viewer/independent.js',
               'viewer/demo.css','viewer/demo.js','demo.py','requirements.txt','ranking_handoff.py']
    if ranking_runs:
        from ranking_handoff import METHODS, check_folder
        if len(ranking_runs) != len(METHODS):
            raise ValueError('Expected combined and contrast folders')
        for name, directory in zip(METHODS, ranking_runs):
            check_folder(runs, directory, method=name)
            for filename in ('ranking.csv', 'priority.csv'):
                inputs[f'handoff/{name}/{filename}'] = sha(directory/filename)
        # The two existing methods already represent these scores. Avoid duplicates.
        digest.update(canonical(inputs))
    source_hashes = {name: sha(Path(__file__).parent/name) for name in sources}
    metadata = dict(schema=1, base_run_id=base_id, run_id=digest.hexdigest()[:12],
                    cases=len(index), candidates=4*len(index), queue_rule=RULE, tie_policy=TIE_POLICY, inputs=inputs,
                    source_hashes=source_hashes, methods=methods, features=features,
                    runtime=runtime())
    if runs:
        metadata['candidate_groups'] = candidate_groups(runs)
    metadata['experiment_id'] = hashlib.sha256(canonical(metadata)).hexdigest()[:16]
    metadata['revision'] = revision()
    return dict(ids=list(index), runs=runs, run_id=metadata['run_id'], experiment=metadata)

def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def make_template(catalog, folder):
    meta = catalog['experiment']
    if not catalog['runs'] or meta['run_id'] != meta['base_run_id']:
        raise ValueError('Generate a template from a saved base run without a bundle')
    folder.mkdir(parents=True, exist_ok=False)
    signals = [dict(id='team_score', kind='method', name='Team score', version='v1',
                    file='scores.csv', direction='higher'),
               dict(id='boundary', kind='feature', name='Boundary measurement',
                    file='boundary.csv', version='v1', unit='px')]
    write_json(folder/'methods.json', dict(schema=1, base_run_id=meta['base_run_id'], signals=signals))
    blank = [dict(image_id=i, label=s, value='') for i in catalog['ids'] for s in SLOTS]
    for signal in signals:
        write_csv(folder/signal['file'], blank)


def comparison_counts(runs):
    """Count shared leads separately and leave manual-only cases out of leader counts."""
    indexed = {name: {case['id']: case for case in queue} for name, queue in runs.items()}
    for first, second in permutations(indexed, 2):
        counts = dict(same=0, different=0, ties=0, missing=0)
        for ident, a in indexed[first].items():
            b = indexed[second][ident]
            if a['missing'] or b['missing']:
                counts['missing'] += 1
            elif a['rows'][0]['tied_first'] or b['rows'][0]['tied_first']:
                counts['ties'] += 1
            elif a['rows'][0]['label'] == b['rows'][0]['label']:
                counts['same'] += 1
            else:
                counts['different'] += 1
        yield dict(reference=first, compared=second, cases=len(indexed[first]), **counts)


def candidate_groups(runs):
    """Blind comparison by class 3 presence in any of the four candidates."""
    present = {c['id'] for c in runs['score'] if any(r['defect_px'] for r in c['rows'])}
    summary = {}
    for name, flag in [('any_class3', True), ('no_class3', False)]:
        subset = {k: [c for c in runs[k] if (c['id'] in present) == flag]
                  for k in ('score', 'contrast')}
        summary[name] = next(comparison_counts(subset))
    return summary


def freeze(catalog, folder):
    """Write reproducible, blind outputs. A manifest marks a completed snapshot."""
    if not catalog['runs']:
        raise ValueError('Export requires a saved run')
    folder.mkdir(parents=True, exist_ok=False)
    meta = catalog['experiment']
    outputs = {}
    for filename, table in catalog.get('grouped_tables', {}).items():
        write_csv(folder/filename, table)
        outputs[filename] = sha(folder/filename)
    for key, queue in catalog['runs'].items():
        target = folder/key
        target.mkdir()
        method = meta['methods'][key]
        rows, priority = [], []
        for case in queue:
            for row in case['rows']:
                rows.append(dict(run_id=meta['run_id'], method=key, direction=method['direction'],
                                 **row, tie_policy=meta['tie_policy'], gap=case['gap'], mean_disagreement=case['mean']))
            priority.append(dict(image_id=case['id'], gap=case['gap'], mean_disagreement=case['mean'],
                                 no_lamella_in_any=case['missing']))
        for filename, table in [('ranking.csv',rows),('priority.csv',priority)]:
            write_csv(target/filename, table)
            outputs[key+'/'+filename] = sha(target/filename)
    write_csv(folder/'comparisons.csv', list(comparison_counts(catalog['runs'])))
    outputs['comparisons.csv'] = sha(folder/'comparisons.csv')
    write_json(folder/'manifest.json', dict(meta, outputs=outputs))

def check_snapshot(catalog, folder, saved):
    """Compare frozen files against fresh exports. Only use expected output paths."""
    with TemporaryDirectory() as tmp:
        target = Path(tmp) / 'regenerated'
        freeze(catalog, target)
        expected = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
    for key, value in expected.items():
        if key not in ('outputs', 'revision') and saved.get(key) != value:
            raise ValueError(f'Snapshot mismatch in {key}')
    if saved.get('outputs') != expected['outputs']:
        raise ValueError('Snapshot mismatch in output fingerprints')
    for name, digest in expected['outputs'].items():
        if sha(folder / name) != digest:
            raise ValueError(f'Snapshot mismatch in {name}')
    if saved.get('revision') != expected['revision']:
        print('Git metadata differs. Runtime sources and exported tables match.')
    print(f"Verified {len(expected['outputs'])} output files")
