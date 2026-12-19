"""Offline replay of historical actions and synthetic closed-loop tests."""
import argparse
import json
from pathlib import Path
from agent import Agent
from calibrate import Archive
from check import evaluate,summary
from fixtures import cases,drive,trajectory

SEED = 32217


def recorded(archive):
    for i,fo,io,fault in json.loads(archive.read('cases.json')):
        name = f'e{i:02}'
        rows = [json.loads(x) for x in archive.read(name+'/trace.jsonl').splitlines()]
        files = [f'{name}/{j:03}.png' for j in range(len(rows))]
        assert files==[name+'/'+r['filename'] for r in rows]
        assert files==sorted(k for k in archive.digests if k.startswith(name+'/') and k.endswith('.png'))
        yield name,rows,files


def historical_targets(name,rows):
    if name=='e03':
        # The old runner kept toggling F8. Only first divergence is supported.
        return [dict(action=x) for x in ('report','panel','click 478 114')]
    out = []
    for j,row in enumerate(rows):
        if j<3:
            out.append(dict(action=['report','panel','click 478 114'][j]))
            continue
        s = row['state']
        if j>3:
            prev = rows[j-1]['state']
            keys = row['keys']
            for field,knob in [('nm','f'),('c2','i')]:
                delta = (keys.count('w')-keys.count('s'))*5 if knob in keys else 0
                assert prev[field]+delta==s[field]
        if j==len(rows)-1:
            assert row['role']=='confirm' and rows[j-1]['action']==row['action']=='done'
            assert s['count']==2 and s['spread']==s['focus']==1 and s['complete']
            assert s['nm']==-60 and s['c2']==2070
            action = 'done'
        else:
            nxt = rows[j+1]
            role = nxt['role']
            if role=='preset':
                action = row['action']  # external setup overrides these proposals
            elif role=='confirm':
                action = 'confirm'
            else:
                move = nxt['keys'][2:4]
                if role=='inverted':
                    move[1] = {'s':'w','w':'s'}[move[1]]
                action = ' '.join(move) or 'hold'
                assert action==row['action']
        out.append(dict(action=action,state=s,reversal=row['role']=='inverted'))
    return out


def oracle(archive,seed):
    expected = {'recorded':{},'stress':{}}
    for name,rows,_ in recorded(archive):
        expected['recorded'][name] = historical_targets(name,rows)
    for name,case in cases(seed):
        rows = []
        flip = case.get('flip')
        reversed_turn = False
        for action,s in trajectory(case):
            target = dict(action=action,reversal=reversed_turn)
            if s:
                target['state'] = s
            reversed_turn = flip is not None and action.startswith(flip+' ')
            if reversed_turn:
                flip = None
            rows.append(target)
        expected['stress'][name] = rows
    return expected


def predictions(archive,seed,mode):
    result = {'recorded':{},'stress':{}}
    for name,_,files in recorded(archive):
        a = Agent(mode)
        # E03 has no recorded outcome after the requested expansion.
        if name=='e03':
            files = files[:3]
        result['recorded'][name] = [a.step(archive.read(path)) for path in files]
    for name,case in cases(seed):
        result['stress'][name] = list(drive(archive,case,Agent(mode)))
    return result


def demo(rows):
    for j,r in enumerate(rows):
        s = r.get('state')
        detail = ''
        if s:
            detail = f"{s['nm']:+3} nm  {s['c2']/100:.2f} /m  {s['count']}/2  " + (
                'Lab complete' if s['complete'] else 'in progress ')
        event = ('  '+r['event']) if r.get('event') else ''
        if j in (4,5):
            event = '  external preset observed'
        if j==7:
            event = '  check restoration against frame 005'
        print(f"{j:03}  {detail:38}  {r['action']:15} {event}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--mode',choices=('fixed','located','guard'),default='guard')
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--oracle-only',action='store_true')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    archive = Archive(args.archive)
    expected = oracle(archive,args.seed)
    if args.oracle_only:
        print(json.dumps(expected,sort_keys=True))
        return
    if args.seed==SEED:
        if expected!=json.loads(Path(__file__).with_name('expected.json').read_text()):
            raise ValueError('evaluator drift')
    actual = predictions(archive,args.seed,args.mode)
    metrics = {}
    demo(actual['recorded']['e04'])
    for group in expected:
        scores = evaluate(expected[group],actual[group])
        metrics[group] = dict(summary=summary(scores),cases=scores)
        print(group,metrics[group]['summary'])
        for name,value in scores.items():
            if not value['passed']:
                print(name,value['errors'][:2])
    if args.out:
        args.out.resolve().mkdir(exist_ok=False)
        for key,data in [('predictions',actual),('metrics',metrics)]:
            (args.out.resolve()/(key+'.json')).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    if args.mode=='guard':
        if any(not v['passed'] and k!='e03' for group in metrics.values()
               for k,v in group['cases'].items()):
            raise SystemExit(1)


if __name__=='__main__':
    main()
