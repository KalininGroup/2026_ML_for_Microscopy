"""Audit the recorded run and create a self-contained offline viewer. Python standard library."""
from pathlib import Path
import csv, json, hashlib, itertools, base64, math, collections, sys
p=Path(__file__).resolve().parent
r=p/'results'
def js(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open(newline='',encoding='utf-8-sig') as file:yield from csv.DictReader(file)
def coords(s):return tuple(int(x) for x in s.split())
def pos(s):
    z,x,y=coords(s)
    return 49*(z+3)+7*(x+3)+y+3
def verify():
    if not __debug__:raise SystemExit('Enable assertions')
    if (p/'SHA256SUMS').exists():
        for l in (p/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
            h,k=l.split('  ',1)
            assert sha(p/k)==h,k
    lock=js(p/'lock.json')
    assert sha(p/'lock.json')=='a4c65739cfeb224b8eff2a2556eef17506c7ecdb3526c00f695d995ea8071643'
    for k,h in lock['hashes'].items():assert sha(p/k)==h,k
    assert len(lock['fields'])==len(set(lock['fields']))==8
    totals={}; compact={}; examples={}; groups=collections.Counter()
    moves=js(p/'upstream/pretrained/plain47_64_64_32/deploy_meta.json')['moves']
    play={v['volume']:v for v in js(p/'replay.json')}
    reference={(v['volume'],int(v['span']),v['method']):v for v in rows(r/'summary/per_field.csv')}
    effects=[];rev=[[],[]]
    count=0
    for v in sorted(lock['fields']):
        folder=r/v
        receipt=js(folder/'receipt.json')
        for k,h in receipt['hashes'].items():assert sha(folder/k)==h,k
        assert len(js(folder/'inputs.json'))==730
        assert receipt['completed']>lock['time_local'] and receipt['versions']==lock['software']
        q={};local={};n=0
        for e in rows(folder/'episodes.csv'):
            key=(int(e['limit']),e['policy'],pos(e['start']))
            assert key not in q and e['volume']==v
            q[key]=e
        assert len(q)==2744
        def k(t):return int(t['limit']),t['policy'],pos(t['start'])
        for key,gg in itertools.groupby(rows(folder/'trajectory.csv'),key=k):
            lim,tag,i=key
            e=q[key]; start=coords(e['start']);at=start
            track=[];blocked=0;why=''
            for j,t in enumerate(gg):
                assert not why and t['start']==e['start'] and int(t['i'])==j
                act=t['action'];why=t['reason'];after=coords(t['actual'])
                track.append('%x%x%d%d%d'%(int(t['top']),int(act),*(x+4 for x in after)))
                assert max(map(abs,after))<=lim
                if why:
                    assert after==at and why==e['reason'] and (act=='0')==(why=='agent_stop')
                    assert why=='agent_stop' or (why=='max_steps' and j==24)
                else:
                    axis,d=moves[act]
                    z=list(at);a='ZXY'.index(axis)
                    z[a]=max(-lim,min(lim,z[a]+d))
                    assert tuple(z)==after
                    blocked+=int(after==at)
                    at=after
            assert why and j==int(e['requests'])<=24 and after==coords(e['final']) and blocked==int(e['blocked'])
            assert [int(e[f]) for f in ('correct','wrong','timeout','hit')]==[why=='agent_stop' and at==(0,0,0),why=='agent_stop' and at!=(0,0,0),why=='max_steps',at==(0,0,0)]
            parts=local.setdefault(f'{lim}{tag}',[None]*343)
            assert parts[i] is None
            parts[i]=''.join(track)
            n+=len(track)
        compact[v[-2:]]=local
        assert len(local)==8 and all(all(x) for x in local.values())
        assert n==play[v]['actions'] and play[v]['episodes']==2744 and n-2744==play[v]['commands']
        count+=n
        gaps=[]
        for lim in (3,4):
            for m in ['both','remember','retry','reverse']:
                f=reference.pop((v,2*lim+1,m))
                rr=[q[lim,m,i] for i in range(343)]
                values={j:sum(int(e[j]) for e in rr) for j in ('correct','wrong','hit','timeout','requests','blocked')}
                assert all(int(f[k])==x for k,x in values.items())
                totals.setdefault((lim,m),collections.Counter()).update(values)
            for i in range(343):
                b,m,t,a=[q[lim,u,i] for u in ['both','remember','retry','reverse']]
                has_block={int(z['blocked'])>0 for z in [b,m,t,a]}
                assert len(has_block)==1
                diff=int(t['correct'])-int(m['correct'])
                groups[lim,has_block.pop(),diff]+=1
                if lim==3:
                    if diff>0 and a['correct']=='1' and all(q[4,u,i]['correct']=='1' for u in ['remember','retry','reverse']):
                        examples.setdefault('win',[v[-2:],i])
                    if diff<0:examples.setdefault('loss',[v[-2:],i])
                    if t['correct']=='1' and a['wrong']=='1':examples.setdefault('wrong',[v[-2:],i])
            def successes(tag):return sum(int(q[lim,tag,i]['correct']) for i in range(343))
            gaps.append(successes('retry')-successes('remember'))
            rev[lim-3].append(successes('reverse')-successes('retry'))
        effects.append(gaps[0]-gaps[1])
    assert not reference
    dec=js(r/'summary/decision.json')
    assert sum(effects)==205 and min(effects)>0 and math.isclose(sum(effects)*100/2744,dec['range_pp'])
    assert [sum(z) for z in rev]==[54,2] and [sum(x>0 for x in z) for z in rev]==[8,2]
    assert dec['large_effect'] and not dec['prefer_reversal']
    assert groups=={(3,False,0):1735,(3,True,0):612,(3,True,1):304,(3,True,-1):93,(4,False,0):2684,(4,True,0):54,(4,True,1):6}
    assert count==413980 and set(examples)=={'win','loss','wrong'}
    print('Checks passed.',count,'decisions, 21952 episodes.',examples)
    return compact,examples,moves,totals

def build():
    tracks,examples,moves,totals=verify()
    template=(p/'viewer.template').read_text(encoding='utf8')
    template=template.replace('@@DATA@@',json.dumps([tracks,examples,moves],separators=(',',':')))
    template=template.replace('@@PNG@@',base64.b64encode((p/'Impact.png').read_bytes()).decode())
    names=dict(both='Feedback only',remember='Memory',retry='Retry once',reverse='Reverse now')
    lines=[]
    for (lim,k),f in totals.items():
        rates=''.join(f'<td>{f[a]/27.44:.2f}%</td>' for a in ('correct','wrong','timeout','hit'))
        lines.append(f'<tr><th>±{lim} · {names[k]}</th>{rates}<td>{f["requests"]/2744:.2f}</td></tr>')
    b=template.replace('@@RATES@@',''.join(lines)).encode()
    o=p/'Open.html'
    if o.exists():assert b==o.read_bytes(),'Unexpected report change'
    else:o.write_bytes(b)
if __name__=='__main__':
    if '--check' in sys.argv:verify()
    else:build()
