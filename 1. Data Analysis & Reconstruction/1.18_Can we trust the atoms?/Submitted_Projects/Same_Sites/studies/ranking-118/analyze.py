"""Usage: python -E -B analyze.py [dev]   Reads rows.json (or dev_rows.json) and writes results.json (or dev_results.json)."""
import json,sys,collections
from pathlib import Path
import numpy as np
import rank118 as K
here=Path(__file__).resolve().parent;dev=len(sys.argv)>1 and sys.argv[1]=='dev'
src=json.loads((here/('dev_rows.json' if dev else 'rows.json')).read_text());src=dict(zhang=src) if dev else src
NAMES=('evidence','confidence','margin','tool');B=10000
def stats(rows,cap=2.0,real_only=False):
    """per-score AURC, gain and points on the curve; random is the mean loss"""
    K.CAP=cap;rows=[r for r in rows if not real_only or r['kind']=='real'];s=K.summary(rows,NAMES);return s
def flat(s):return np.array([s['scores'][n]['aurc'] for n in NAMES]+[s['scores'][n]['gain'] for n in NAMES]+[s['mean_loss'],s['oracle']])
def boot(rows,**kw):
    by=collections.defaultdict(list)
    for r in rows:by[r['block']].append(r)
    ks=sorted(by);rng=np.random.default_rng(118);out=[]
    for _ in range(B):
        pick=rng.choice(len(ks),len(ks));out.append(flat(stats([r for p in pick for r in by[ks[p]]],**kw)))
    return np.array(out)
def binary(rows):
    L=np.array([r['kind']=='false' or r['err']>1.5 for r in rows]);return dict(unreliable_share=float(L.mean()),auc={n:K.R.auc([-r[n] for r in rows],L) for n in NAMES})
def block(rows,infos,intervals):
    c=collections.Counter((r['state'],r.get('kind','')) for r in rows);m=[r for r in rows if r['state']=='measurable']
    out=dict(blocks_scored=sum(i['scored'] for i in infos),blocks=infos,counts={a+(' '+b if b else ''):v for (a,b),v in sorted(c.items())},
        real_measurable_share=c[('measurable','real')]/max(1,c[('measurable','real')]+c[('lost','real')]),false_share_of_measurable=c[('measurable','false')]/max(1,len(m)))
    re=np.array([r['err'] for r in m if r['kind']=='real']);out['error_real_px']=dict(mean=float(re.mean()),median=float(np.median(re)),p90=float(np.quantile(re,.9)))
    for key,kw in(('all',{}),('real_only',dict(real_only=True)),('cap1',dict(cap=1.)),('cap3',dict(cap=3.))):
        s=stats(m,**kw);out[key]=s
        if intervals:
            bt=boot(m,**kw);q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])];n=len(NAMES)
            s['ci']=dict(aurc={x:q(bt[:,k]) for k,x in enumerate(NAMES)},gain={x:q(bt[:,n+k]) for k,x in enumerate(NAMES)},
                evidence_minus={x:dict(diff=s['scores']['evidence']['aurc']-s['scores'][x]['aurc'],ci=q(bt[:,0]-bt[:,k]),relative=(s['scores']['evidence']['aurc']-s['scores'][x]['aurc'])/s['scores'][x]['aurc']) for k,x in enumerate(NAMES) if k})
    K.CAP=2.0;out['binary']=binary(m)
    # curves at 200 coverage points for the figure
    L=K.loss(m);g=np.unique(np.clip(np.round(np.linspace(.02,1,197)*len(L)).astype(int),1,len(L)))
    out['curve']=dict(coverage=(g/len(L)).tolist(),oracle=K.curve(-L,L)[g-1].tolist(),**{n:K.curve([r[n] for r in m],L)[g-1].tolist() for n in NAMES})
    Lr=np.array([r['err'] for r in m if r['kind']=='real']);mr=[r for r in m if r['kind']=='real'];g=np.unique(np.clip(np.round(np.linspace(.02,1,197)*len(Lr)).astype(int),1,len(Lr)))
    out['curve_real']=dict(coverage=(g/len(Lr)).tolist(),oracle=K.curve(-Lr,Lr)[g-1].tolist(),**{n:K.curve([r[n] for r in mr],Lr)[g-1].tolist() for n in NAMES})
    return out
res={}
for cohort,d in src.items():res[cohort]=block(d['rows'],d['blocks'],intervals=cohort=='zhang')
if not dev:
    z=res['zhang'];e=z['all']['ci']['evidence_minus'];rule=lambda x:bool(e[x]['relative']<=-.05 and e[x]['ci'][1]<0)
    g=z['real_only']['scores']['evidence']['gain'];gl=z['real_only']['ci']['gain']['evidence'][0]
    res['verdict']=dict(testable=bool(z['blocks_scored']>=10),beats_confidence=rule('confidence'),beats_margin=rule('margin'),ranks_precision=bool(g>=.10 and gl>0))
(here/('dev_results.json' if dev else 'results.json')).write_text(json.dumps(res,indent=1))
for cohort,z in res.items():
    if cohort=='verdict':print('verdict',z);continue
    print(cohort,z['counts'],'real measurable share %.3f false share %.3f'%(z['real_measurable_share'],z['false_share_of_measurable']),z['error_real_px'])
    for key in('all','real_only','cap1','cap3'):
        s=z[key];print(' ',key,'n',s['n'],'random %.4f oracle %.4f'%(s['mean_loss'],s['oracle']))
        for n in NAMES:print('    %-10s aurc %.4f gain %+.3f at90 %.4f at80 %.4f at50 %.4f'%(n,*[s['scores'][n][k] for k in('aurc','gain','at90','at80','at50')]),(s['ci']['aurc'][n],s['ci']['gain'][n]) if 'ci' in s else '')
        if 'ci' in s:print('    evidence minus',{k:(round(v['diff'],4),[round(x,4) for x in v['ci']],round(v['relative'],3)) for k,v in s['ci']['evidence_minus'].items()})
    print('  binary',z['binary'])
