"""Usage: python -E -B held_tally.py   Reads held_sites.json, writes held_results.json. NumPy only."""
import json,collections
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;ARMS=('starter','old','wide','wide_no_vote');KEYS=('pairs_points','spacing_error_px','spurious','found_points');B=10000
def sums(S):
    out={}
    for a in ARMS:
        t={k:sum(s[a][k] for s in S) for k in S[0][a]}
        out[a]=dict(columns=t['columns'],found=t['found'],found_percent=100*t['found']/t['columns'],spurious=t['spurious'],pairs=t['pairs'],pairs_measured=t['pairs_measured'],pairs_percent=100*t['pairs_measured']/t['pairs'],spacing_error_px=t['spacing_error_sum']/max(t['pairs_measured'],1))
    return out
def diff(o,x,y):return [o[x][k]-o[y][k] for k in('pairs_percent','spacing_error_px','spurious','found_percent')]
def cohort(S,intervals):
    o=sums(S);out=dict(frames=len(S),blocks=len({s['block'] for s in S}),table=o)
    by=collections.defaultdict(list)
    for s in S:by[s['block']].append(s)
    ks=sorted(by)
    for x,y in(('wide','starter'),('wide','old')):
        d=dict(zip(KEYS,diff(o,x,y)))
        if intervals:
            rng=np.random.default_rng(118);bt=np.array([diff(sums([s for p in rng.choice(len(ks),len(ks)) for s in by[ks[p]]]),x,y) for _ in range(B)])
            d['ci']={k:[float(v) for v in np.quantile(bt[:,n],[.025,.975])] for n,k in enumerate(KEYS)}
        out['%s_minus_%s'%(x,y)]=d
    out['per_block']=[dict(block=b,**{a:sums(by[b])[a]['pairs_percent'] for a in ARMS},spurious={a:sums(by[b])[a]['spurious'] for a in ARMS},error={a:sums(by[b])[a]['spacing_error_px'] for a in ARMS}) for b in ks]
    return out
if __name__=='__main__':
    src=json.loads((here/'held_sites.json').read_text());res={c:cohort(S,c=='zhang') for c,S in src.items()};z=res['zhang'];a=z['wide_minus_starter'];b=z['wide_minus_old']
    v=dict(h1_more_spacings=bool(a['pairs_points']>=3. and a['ci']['pairs_points'][0]>0),h1_error_not_higher=bool(a['ci']['spacing_error_px'][1]<=0),h1_spurious_not_more=bool(a['ci']['spurious'][1]<=0),
           h2_spacings_within_1_point=bool(b['ci']['pairs_points'][0]>=-1.),h2_error_within_0p02=bool(b['ci']['spacing_error_px'][1]<=.02),h2_spurious_not_more=bool(b['ci']['spurious'][1]<=0))
    v['h1_wide_beats_starter']=bool(v['h1_more_spacings'] and v['h1_error_not_higher'] and v['h1_spurious_not_more']);v['h2_wide_not_worse_than_first']=bool(v['h2_spacings_within_1_point'] and v['h2_error_within_0p02'] and v['h2_spurious_not_more'])
    pb=z['per_block'];v['blocks_all_three_against_starter']=int(sum(p['wide']>p['starter'] and p['error']['wide']<p['error']['starter'] and p['spurious']['wide']<=p['spurious']['starter'] for p in pb));res['verdict']=v
    (here/'held_results.json').write_text(json.dumps(res,indent=1))
    for c in res:
        if c=='verdict':continue
        o=res[c];print(c,o['frames'],'frames',o['blocks'],'blocks')
        for k,r in o['table'].items():print('  %-13s %6d/%d %5.1f%% spurious %5d err %.3f found %.1f%%'%(k,r['pairs_measured'],r['pairs'],r['pairs_percent'],r['spurious'],r['spacing_error_px'],r['found_percent']))
        for k in('wide_minus_starter','wide_minus_old'):print('  ',k,{n:round(o[k][n],4) for n in KEYS},{n:[round(x,4) for x in q] for n,q in o[k].get('ci',{}).items()})
    print(v)
