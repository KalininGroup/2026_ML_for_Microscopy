"""Usage: python -E -B analyze.py   Reads rows.json and writes results.json. Rules as in PROTOCOL.md."""
import json,collections
from pathlib import Path
import numpy as np
import ten118 as M
K=M.K;here=Path(__file__).resolve().parent;src=json.loads((here/'rows.json').read_text());NAMES=M.NAMES;B=10000
def stats(rows,cap=2.0,real_only=False):
    K.CAP=cap;rows=[r for r in rows if not real_only or r['kind']=='real'];s=K.summary(rows,NAMES);K.CAP=2.0;return s
def flat(s):return np.array([s['scores'][n]['aurc'] for n in NAMES]+[s['scores'][n]['gain'] for n in NAMES])
def boot(rows,**kw):
    by=collections.defaultdict(list)
    for r in rows:by[r['block']].append(r)
    ks=sorted(by);rng=np.random.default_rng(118);out=[]
    for _ in range(B):
        pick=rng.choice(len(ks),len(ks));out.append(flat(stats([r for p in pick for r in by[ks[p]]],**kw)))
    return np.array(out)
rows=src['rows'];c=collections.Counter((r['state'],r['kind']) for r in rows);m=[r for r in rows if r['state']=='measurable']
res=dict(selftest=src['selftest'],frames=src['frames'],counts={a+' '+b:v for (a,b),v in sorted(c.items())},
    real_measurable_share=c[('measurable','real')]/(c[('measurable','real')]+c[('lost','real')]),false_share_of_measurable=c[('measurable','false')]/len(m))
re=np.array([r['err'] for r in m if r['kind']=='real']);res['error_real_px']=dict(mean=float(re.mean()),median=float(np.median(re)),p90=float(np.quantile(re,.9)),above_cap=int((re>2).sum()))
q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])];n=len(NAMES)
for key,kw in(('all',{}),('real_only',dict(real_only=True)),('cap1',dict(cap=1.)),('cap3',dict(cap=3.))):
    s=stats(m,**kw);bt=boot(m,**kw);res[key]=s
    s['ci']=dict(aurc={x:q(bt[:,k]) for k,x in enumerate(NAMES)},gain={x:q(bt[:,n+k]) for k,x in enumerate(NAMES)},minus={})
    for a in('evidence','evidence_scaled','tool'):
        ka=NAMES.index(a)
        for b in('confidence','margin'):
            kb=NAMES.index(b);d=s['scores'][a]['aurc']-s['scores'][b]['aurc'];s['ci']['minus'][a+' - '+b]=dict(diff=d,ci=q(bt[:,ka]-bt[:,kb]),relative=d/s['scores'][b]['aurc'])
for key,sel in(('curve',m),('curve_real',[r for r in m if r['kind']=='real'])):
    L=K.loss(sel);g=np.unique(np.clip(np.round(np.linspace(.02,1,197)*len(L)).astype(int),1,len(L)))
    res[key]=dict(coverage=(g/len(L)).tolist(),oracle=K.curve(-L,L)[g-1].tolist(),**{x:K.curve([r[x] for r in sel],L)[g-1].tolist() for x in NAMES})
def rule(x):
    e=res['all']['ci']['minus'][x]
    return 'met' if e['relative']<=-.05 and e['ci'][1]<0 else 'inconclusive' if e['relative']<=-.05 else 'not met'
g=res['real_only']['scores']['evidence']['gain'];gl=res['real_only']['ci']['gain']['evidence'][0]
res['verdict']=dict(evidence_vs_confidence=rule('evidence - confidence'),evidence_vs_margin=rule('evidence - margin'),ranks_precision=bool(g>=.10 and gl>0))
(here/'results.json').write_text(json.dumps(res,indent=1))
print(res['counts'],'real measurable share %.3f false share %.3f'%(res['real_measurable_share'],res['false_share_of_measurable']),res['error_real_px'])
for key in('all','real_only','cap1','cap3'):
    s=res[key];print(key,'n',s['n'],'no ranking %.4f oracle %.4f'%(s['mean_loss'],s['oracle']))
    for x in NAMES:print('   %-16s aurc %.4f gain %+.3f at80 %.4f at50 %.4f'%(x,*[s['scores'][x][k] for k in('aurc','gain','at80','at50')]),[round(v,4) for v in s['ci']['aurc'][x]],[round(v,3) for v in s['ci']['gain'][x]])
    for k,v in s['ci']['minus'].items():print('   ',k,round(v['diff'],4),[round(x,4) for x in v['ci']],'%.1f%%'%(100*v['relative']))
print('verdict',res['verdict'])
