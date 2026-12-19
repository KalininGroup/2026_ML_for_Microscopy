"""Usage: python -E -B analyze.py   Reads rows.json and choice.json, writes results.json. NumPy only (through rank118)."""
import json,sys,collections
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here.parent/'ranking-118'),str(here.parent/'repeat-118')]
import rank118 as K
B=int(__import__("os").environ.get("ENS_B","10000"));CH=json.loads((here/'choice.json').read_text());PRIMARY='combined'
def add(rows):
    """the combined score: sum of the two components' positions in their development distributions (fixed tables in choice.json)"""
    for r in rows:
        if r['state']=='measurable':r['combined']=float(sum(np.searchsorted(CH['tables'][c],r[c],side='right')/len(CH['tables'][c]) for c in CH['components']))
    return rows
NAMES=(PRIMARY,'evidence','margin','confidence')+tuple(CH['report'])
def stats(rows,cap=2.0):
    K.CAP=cap;s=K.summary(rows,NAMES);K.CAP=2.0;return s
def boot(rows,cap=2.0):
    by=collections.defaultdict(list)
    for r in rows:by[r['block']].append(r)
    ks=sorted(by);rng=np.random.default_rng(118);out=[]
    for _ in range(B):
        s=stats([r for p in rng.choice(len(ks),len(ks)) for r in by[ks[p]]],cap);out.append([s['scores'][n]['aurc'] for n in NAMES]+[s['scores'][n]['gain'] for n in NAMES])
    return np.array(out)
def table(m,intervals,cap=2.0):
    s=stats(m,cap)
    if intervals:
        bt=boot(m,cap);q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])];n=len(NAMES);a=s['scores'][PRIMARY]['aurc']
        s['ci']=dict(aurc={x:q(bt[:,k]) for k,x in enumerate(NAMES)},gain={x:q(bt[:,n+k]) for k,x in enumerate(NAMES)},
            primary_minus={x:dict(diff=a-s['scores'][x]['aurc'],ci=q(bt[:,0]-bt[:,k]),relative=(a-s['scores'][x]['aurc'])/s['scores'][x]['aurc']) for k,x in enumerate(NAMES) if k})
    return s
def calibration(m):
    """fifths of the combined score, least trusted first: share false, and mean error of the real spacings"""
    o=np.argsort([r[PRIMARY] for r in m],kind='stable');out=[]
    for k in range(5):
        g=[m[i] for i in o[k*len(o)//5:(k+1)*len(o)//5]];e=[r['err'] for r in g if r['kind']=='real']
        out.append(dict(n=len(g),false_share=float(np.mean([r['kind']=='false' for r in g])),real_error_px=float(np.mean(e)) if e else None))
    return out
ARMS=('raw','starter','ensemble','mean_only','single')
def site_sums(S):
    out={}
    for a in ARMS:
        t={k:sum(s[a][k] for s in S) for k in S[0][a]}
        out[a]=dict(columns=t['columns'],found=t['found'],found_percent=100*t['found']/t['columns'],spurious=t['spurious'],position_error_px=t['position_error_sum']/max(t['found'],1),
                    pairs=t['pairs'],pairs_measured=t['pairs_measured'],pairs_percent=100*t['pairs_measured']/t['pairs'],spacing_error_px=t['spacing_error_sum']/max(t['pairs_measured'],1))
    return out
def sites(S,intervals):
    out=site_sums(S);d=lambda o:[o['ensemble'][k]-o['starter'][k] for k in('pairs_percent','spacing_error_px','spurious','found_percent','position_error_px')]
    out['ensemble_minus_starter']=dict(zip(('pairs_points','spacing_error_px','spurious','found_points','position_error_px'),d(out)))
    if intervals:
        by=collections.defaultdict(list)
        for s in S:by[s['block']].append(s)
        ks=sorted(by);rng=np.random.default_rng(118);bt=np.array([d(site_sums([s for p in rng.choice(len(ks),len(ks)) for s in by[ks[p]]])) for _ in range(B)])
        out['ci']={k:[float(x) for x in np.quantile(bt[:,n],[.025,.975])] for n,k in enumerate(('pairs_points','spacing_error_px','spurious','found_points','position_error_px'))}
    return out
def cohort(d,intervals):
    rows=add(d['rows']);m=[r for r in rows if r['state']=='measurable'];real=[r for r in m if r['kind']=='real']
    out=dict(blocks_scored=sum(i['scored'] for i in d['blocks']),measurable=len(m),false=len(m)-len(real),all=table(m,intervals),real_only=table(real,intervals),cap1=table(m,False,1.),cap3=table(m,False,3.),
             calibration=calibration(m),sites=sites(d['sites'],intervals))
    L=np.array([r['kind']=='false' or r['err']>1.5 for r in m]);out['binary_auc']={n:K.R.auc([-r[n] for r in m],L) for n in NAMES}
    Lm=K.loss(m);g=np.unique(np.clip(np.round(np.linspace(.02,1,99)*len(Lm)).astype(int),1,len(Lm)));out['curve']=dict(coverage=(g/len(Lm)).tolist(),oracle=K.curve(-Lm,Lm)[g-1].tolist(),**{n:K.curve([r[n] for r in m],Lm)[g-1].tolist() for n in NAMES[:4]})
    Lr=np.array([r['err'] for r in real]);g=np.unique(np.clip(np.round(np.linspace(.02,1,99)*len(Lr)).astype(int),1,len(Lr)));out['curve_real']=dict(coverage=(g/len(Lr)).tolist(),oracle=K.curve(-Lr,Lr)[g-1].tolist(),**{n:K.curve([r[n] for r in real],Lr)[g-1].tolist() for n in NAMES[:4]})
    return out
if __name__=='__main__':
    src=json.loads((here/'rows.json').read_text());res={c:cohort(d,c=='zhang') for c,d in src.items()};z=res['zhang'];e=z['all']['ci']['primary_minus']
    rule=lambda x:bool(e[x]['relative']<=-.05 and e[x]['ci'][1]<0);g=z['real_only']['scores'][PRIMARY]['gain'];gl=z['real_only']['ci']['gain'][PRIMARY][0]
    res['verdict']=dict(testable=bool(z['blocks_scored']>=10),beats_evidence=rule('evidence'),beats_margin=rule('margin'),beats_confidence=rule('confidence'),ranks_precision=bool(g>=.10 and gl>0))
    sd=z['sites']['ensemble_minus_starter'];sc=z['sites']['ci']
    res['verdict'].update(detector_more_spacings=bool(sd['pairs_points']>=3. and sc['pairs_points'][0]>0),detector_error_not_higher=bool(sc['spacing_error_px'][1]<=0),detector_spurious_not_more=bool(sc['spurious'][1]<=0))
    res['verdict']['detector_beats_starter']=bool(res['verdict']['detector_more_spacings'] and res['verdict']['detector_error_not_higher'] and res['verdict']['detector_spurious_not_more'])
    (here/'results.json').write_text(json.dumps(res,indent=1))
    for c in src:
        z=res[c];print(c,'blocks',z['blocks_scored'],'measurable',z['measurable'],'false',z['false'])
        for key in('all','real_only'):
            s=z[key];print(' ',key,'no ranking %.4f oracle %.4f'%(s['mean_loss'],s['oracle']))
            for n in NAMES:print('    %-14s AURC %.4f gain %+.3f'%(n,s['scores'][n]['aurc'],s['scores'][n]['gain']),(s['ci']['aurc'][n],s['ci']['gain'][n]) if 'ci' in s else '')
            if 'ci' in s:print('    primary minus',{k:(round(v['diff'],4),[round(x,4) for x in v['ci']],round(v['relative'],3)) for k,v in s['ci']['primary_minus'].items() if k in('evidence','margin','confidence')})
        print('  calibration',z['calibration']);print('  sites',json.dumps(z['sites']))
    print('verdict',res['verdict'])
