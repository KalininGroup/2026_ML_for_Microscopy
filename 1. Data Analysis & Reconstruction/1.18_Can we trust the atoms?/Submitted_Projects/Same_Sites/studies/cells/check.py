"""Compact checks of the archived evidence. Standard library only."""
import sys,json,csv,hashlib,statistics,collections,math
from pathlib import Path
if not __debug__:raise SystemExit('Enable assertions')
root=Path(__file__).parent.resolve()
res=root/'results'
def H(path):
    with path.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()
def get(path):return json.loads(path.read_bytes())
def rows(f):
    with (res/f).open(encoding='utf8',newline='')as src:return list(csv.DictReader(src))
lock=get(root/'Lock.json')
for k,h in lock['analysis'].items():assert H(root/k)==h,k
for k,h in lock['previous'].items():assert H(root.parent/k)==h,k
seal=get(res/'seal.json');r=get(res/'scored.json')
assert seal['lock']==r['lock']==H(root/'Lock.json') and H(res/'seal.json')==r['seal']
assert lock['at']<=seal['at']<=r['started']<=r['at']
for k,h in {**r['files'],**seal['predictions']}.items():assert H(res/k)==h,k
data=rows('cells.csv')
report=get(res/'analysis.json')
for tag in ['unet','starter']:
    fields=collections.defaultdict(list)
    for x in data:
        if x['tag']!=tag:continue
        fields[x['image']].append(x)
        if int(x['candidate']):
            err=math.hypot(float(x['smooth_x'])-float(x['ref_x']),float(x['smooth_y'])-float(x['ref_y']))
            assert math.isclose(err,float(x['smooth_err']),abs_tol=1.e-10)
            assert (x['phase']=='usable')==(int(x['exact'])==1 and err<=10)
    assert len(fields)==13 and sum(map(len,fields.values()))==5615
    info=report[tag]['primary']
    names=[k[5:] for k in data[0] if k.startswith('rank_')]
    groups=collections.defaultdict(collections.Counter)
    for key,B in fields.items():
        subset=[x for x in B if int(x['candidate'])]
        g=groups[B[0]['group']]
        n=len(subset);k=(n+1)//2;g['total']+=k
        for name in names:
            assert sorted(int(x['rank_'+name])for x in subset)==list(range(1,n+1))
            g[name]+=sum(x['phase']=='usable' and int(x['rank_'+name])<=k for x in subset)
        g['uniform']+=k*sum(x['phase']=='usable'for x in subset)/max(n,1)
    assert len(groups)==5
    if not info['active']:
        assert not sum(v['total'] for v in groups.values())
        print(tag,'No eligible returns');continue
    scores={m:100*statistics.mean(v[m]/v['total']for v in groups.values()if v['total'])for m in names+['uniform']}
    for m in scores:assert math.isclose(scores[m],info['means'][m],abs_tol=1.e-8)
    diff=scores.pop('combined')-max(scores.values())
    assert math.isclose(diff,info['delta'],abs_tol=1.e-8)
    print(tag,'13 fields,',info['active'],'active groups, gain vs strongest comparator',round(diff,4),'pp')
print('Source, proposal and result hashes matched.')

per_read=rows('per-read.csv')
secondary=get(res/'per-read.json')
assert len(per_read)==22460
for key,s in secondary.items():
    tag,version=key.split('_')
    v=[r for r in per_read if r['tag']==tag and r['readout']==version]
    assert len(v)==5615
    def eligible(a):
        return a['kind'] in ('pass','flip') and float(a['nn_error'])<=10
    def directional(a):
        return int(a['template_match']) and float(a['template_error'])<=10
    strata=collections.defaultdict(lambda:collections.defaultdict(list))
    for a in v:strata[a['group']][a['image']].append(a)
    for fn,metric in [(eligible,'nn_pct'),(directional,'indexed_pct')]:
        q=100*statistics.mean(statistics.mean(sum(map(fn,c))/len(c)for c in windows.values())for windows in strata.values())
        assert math.isclose(s['primary'][metric],q,abs_tol=1.e-9)
    print(key,'Full-cell yields verified for both algorithms.')
