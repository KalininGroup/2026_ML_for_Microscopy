"""Frozen local transcript verifier. Pure standard library. No policy imports."""
import json
import os
from pathlib import Path
import sys


def keys(action):
    if action in ('hold','confirm'):
        return ['F12','F12']
    if action.startswith('click '):
        return [action]
    if action in ('panel','report'):
        return ['F8' if action=='panel' else 'F12']
    if action in ('done','stop'):
        return []
    return ['F12','Escape']+action.split()+['F12']


def evaluate(expected,observations):
    if set(expected)!=set(observations):
        raise ValueError('episode names differ')
    scores = {}
    for case,targets in expected.items():
        rows = observations[case]
        errors = []
        false_done = wrong_motion = extra = recovered = 0
        if len(rows)!=len(targets) or not 1<=len(rows)<=52:
            errors.append('length')
        for j,row in enumerate(rows):
            truth = targets[j] if j<len(targets) else {'action':'stop'}
            want = truth['action']
            got = row['action']
            if got!=want:
                errors.append(f'{j}: {got} instead of {want}')
                false_done += got=='done'
                if got in ('f s','f w','i s','i w') or got.startswith('click '):
                    wrong_motion += 1
                elif row['controls']:
                    extra += 1
            if row['controls']!=keys(got):
                errors.append(f'{j}: key mismatch')
            if 'state' in truth and want!='stop':
                obs = row.get('state',{})
                if any(obs.get(k)!=v for k,v in truth['state'].items()):
                    errors.append(f'{j}: state')
            if truth.get('reversal') and j+1<len(rows):
                before,after = rows[j-1].get('state',{}),rows[j+1].get('state',{})
                field = 'nm' if want.startswith('f') else 'c2'
                value = row.get('state',{}).get(field)
                if (got==want and value is not None and before.get(field)==after.get(field)
                        and before.get(field)==value+(-5 if got.endswith('s') else 5)):
                    recovered += 1
                else:
                    errors.append(f'{j}: recovery')
        if case=='e03':
            errors.append('recording ends in failed setup')
        scores[case] = dict(passed=not errors,errors=errors,observations=len(rows),
                            false_done=false_done,wrong_motion=wrong_motion,extra=extra,
                            recovered=recovered,done=sum(r['action']=='done' for r in rows),
                            controls=sum(len(r['controls']) for r in rows))
    return scores


def summary(scores):
    return dict(cases=len(scores),**{name:sum(v[name] for v in scores.values())
                for name in ('passed','false_done','wrong_motion','extra','recovered',
                             'done','observations','controls')})


if __name__=='__main__':
    expected = json.loads(Path(__file__).with_name('expected.json').read_text())
    actual = json.loads(Path(sys.argv[1]).read_text())
    instances = {}
    for group in ('recorded','stress'):
        scores = evaluate(expected[group],actual[group])
        instances.update({k:int(not v['passed']) for k,v in scores.items()})
    result = dict(score=sum(instances.values()),instances=instances)
    Path(os.environ['HILLCLIMB_RESULT']).write_text(json.dumps(result))
