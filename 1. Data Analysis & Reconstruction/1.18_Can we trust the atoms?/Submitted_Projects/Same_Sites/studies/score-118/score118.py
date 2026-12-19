"""The reliability scores of ../ensemble-118 on the two cases where the evidence score failed: cutoff losses at a raised cutoff
(../repeat-118/stress, experiment A) and the interior spacings of the ten experimental frames (../ranking-frames-118).
Candidates, truth, thresholds rule and loss are those of the two earlier studies; only the scores are new.
Usage: python -E -B score118.py pilot | run | ten     (pilot and run need ZHANG118, VASUDEVAN118 and the GPU; ten needs the GPU)"""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'ensemble-118'),str(ROOT/'repeat-118'/'stress'),str(ROOT/'ranking-frames-118')]
import ens118 as E
import stress as S
R=S.R;T=S.T;SF=S.SF;CUT=S.CUT;W=S.S
CH=json.loads((ROOT/'ensemble-118'/'choice.json').read_text())
NET=('ens_height','ens_min','mean_height');NEW=('bank_spread','combined')+NET
def position(c,v):return float(np.searchsorted(CH['tables'][c],v,side='right')/len(CH['tables'][c]))
def new_scores(img,maps,a,b,evidence):
    """bank_spread and combined exactly as ensemble-118 forms them (frozen tables); three readings of the network maps at the weaker endpoint"""
    x=E.scale(img).astype(float);bank=[E.norm(ndi.gaussian_filter(x,s)) for s in E.BANK];_,Lb=E.read(bank,a,b);bs=-float(Lb.std())
    H,_=E.read(maps,a,b);out=dict(bank_spread=bs,combined=position('bank_spread',bs)+position('evidence',evidence),ens_height=float(H.mean()),ens_min=float(H.min()))
    out['mean_height']=float(E.read([maps.mean(0)],a,b)[0][0]);return out
def anyof(r,F):
    """the lowest of the three positions among the real development cutoff losses; a spacing is cleared when any one of them is very low"""
    return float(min(np.searchsorted(F['tables'][c],r[c],side='right')/len(F['tables'][c]) for c in F['components']))
def frame_a(img,shift,C,maps):
    """stress.frame_a line for line, with the two raw endpoints kept so the new scores can be read at them"""
    r=SF.predict(img,0.,4,CUT);s=SF.predict(img,1.,4,CUT);f=SF.predict(ndi.gaussian_filter(img,1.),0.,4,CUT)['xy'];raw=r['xy'];rows=[]
    if len(raw)<2:return rows
    e,_=T.pairs_of(raw);lk=T.links(raw,s['xy']);back=T.links(raw,f);mg=np.empty(len(raw));h,w=img.shape
    for k,(x,y) in enumerate(raw):
        c,q=int(round(x)),int(round(y));mg[k]=s['processed'][max(0,q-2):min(h,q+3),max(0,c-2):min(w,c+3)].max()-CUT
    lab,col=S.sites(raw,shift,C,R.MATCH,R.AMBIG);lo,hi=np.percentile(img,[1,99]);sc=(img-lo)/max(hi-lo,1e-12)
    med=float(np.median([np.hypot(*(raw[i]-raw[j])) for i,j in e]))          # label-free: every raw nearest-neighbour pair of the frame
    for i,j in e:
        L=float(np.hypot(*(raw[i]-raw[j])))
        if L<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
        if lab[i]<0 or lab[j]<0:continue
        un=[k for k in(i,j) if lk[k]<0];ev=R.evidence(sc,raw[i],raw[j],W)
        d=dict(real=int(lab[i]==1 and lab[j]==1 and col[i]!=col[j]),cutoff_loss=int(all(mg[k]<0 for k in un)),returns=int(all(back[k]>=0 for k in un)),
            evidence=ev,confidence=float(min(r['confidence'][i],r['confidence'][j])),margin=float(min(mg[i],mg[j])),length=L,len_dev=-abs(L-med))
        d.update(new_scores(img,maps,raw[i],raw[j],ev));rows.append(d)
    return rows
def collect(blocks,ms):
    rows=[];info=[]
    for cohort,get,b,first in blocks:
        C=R.consensus(get,b,first);ok=bool(len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes']);n=0
        if ok:
            for k in C['test']:
                img=C['imgs'][k];maps=np.stack([E.norm(D) for D in E.apply(ms,img)])
                for q in frame_a(img,C['shifts'][k],C,maps):rows.append(dict(q,cohort=cohort,block=b,frame=int(k)));n+=1
        info.append(dict(cohort=cohort,block=b,scored=ok,candidates=n));print(info[-1],flush=True)
    return rows,info
ANY=('evidence','ens_min','len_dev')
def pilot():
    """development blocks 1 and 2 only. Writes the pilot rows, the pilot table and frozen.json (every threshold and table used later)."""
    ms=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');rows,info=collect([('zhang',R.frames(),b,None) for b in(1,2)],ms)
    old=json.loads((ROOT/'repeat-118'/'stress'/'pilot.json').read_text());real=np.array([r['real'] for r in rows],bool);cl=np.array([r['cutoff_loss'] for r in rows],bool)
    assert len(rows)==old['candidates'] and int(real.sum())==old['real'] and int(cl.sum())==old['cutoff_loss'] and int((cl&real).sum())==old['cutoff_loss_real'],'pilot population differs from the stress pilot'
    F=dict(components=list(ANY),tables={c:sorted(float(r[c]) for r,k,y in zip(rows,cl,real) if k and y) for c in ANY})
    for r in rows:r['anyof']=anyof(r,F)
    out=dict(cutoff=CUT,blocks=info,candidates=len(rows),real=int(real.sum()),cutoff_loss=int(cl.sum()),cutoff_loss_real=int((cl&real).sum()),thresholds={},kept_real={},cleared_spurious={},auc={})
    for n in('evidence','len_dev')+NEW+('anyof',):
        v=np.array([r[n] for r in rows]);t=float(np.quantile(v[cl&real],.01));out['thresholds'][n]=t
        out['kept_real'][n]=round(float((v[cl&real]>=t).mean()),4);out['cleared_spurious'][n]=round(float((v[cl&~real]<t).mean()),4);out['auc'][n]=R.auc(v[cl],real[cl])
    assert abs(out['thresholds']['evidence']-old['thresholds']['evidence'])<1e-9
    out['table_saturation']={c:dict(bottom=round(float(np.mean([position(c,r[c])==0 for r,k in zip(rows,cl) if k])),4),top=round(float(np.mean([position(c,r[c])==1 for r,k in zip(rows,cl) if k])),4)) for c in CH['components']}
    F['thresholds']=out['thresholds'];F['note']='fixed on Zhang blocks 1 and 2: each threshold is the 1st percentile of the real cutoff losses there; tables are their sorted values'
    (HERE/'pilot_rows.json').write_text(json.dumps(rows));(HERE/'pilot.json').write_text(json.dumps(out,indent=1));(HERE/'frozen.json').write_text(json.dumps(F))
    print(json.dumps({k:v for k,v in out.items() if k!='blocks'},indent=1))
def locked():
    lock=json.loads((HERE/'protocol.lock.json').read_text())
    for f,h in lock['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
def run():
    """sealed blocks, once. The candidates must be those of the stress study, row for row."""
    locked();assert not (HERE/'rows_a.json').exists(),'the sealed run was already made'
    F=json.loads((HERE/'frozen.json').read_text());ms=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt')
    rows,info=collect([('zhang',R.frames(),b,None) for b in range(3,20)]+[('vasudevan',R.stack(),0,0)],ms)
    old=list(csv.DictReader((ROOT/'repeat-118'/'stress'/'rows_a.csv').open()))
    assert len(old)==len(rows) and all(o['cohort']==r['cohort'] and int(o['block'])==r['block'] and int(o['frame'])==r['frame'] and int(o['real'])==r['real'] and int(o['cutoff_loss'])==r['cutoff_loss'] and abs(float(o['evidence'])-r['evidence'])<1e-9 for o,r in zip(old,rows)),'rows differ from the stress study'
    for r in rows:r['anyof']=anyof(r,F)
    (HERE/'rows_a.json').write_text(json.dumps(dict(blocks=info,rows=rows)))
def ten_rows(frames,ms):
    """ranking-frames-118 rows for the measurable spacings, with the new scores and the border distance of ranking-frames-118/border.py"""
    import ten118 as M
    rows=[]
    for k,(img,xy) in enumerate(frames,1):
        r,info=M.frame_rows(img,xy);raw=T.detect(img)['raw'];maps=np.stack([E.norm(D) for D in E.apply(ms,img)]);h,w=img.shape
        edge=lambda p:float(min(p[0],p[1],w-1-p[0],h-1-p[1]))
        for x in r:
            x=dict(x,block=k)
            if x['state']=='measurable':
                a,b=raw[x['i']],raw[x['j']];x.update(new_scores(img,maps,a,b,x['evidence']));x['border']=min(edge(a),edge(b));x['interior']=bool(x['border']>=info['median_raw_spacing_px'])
            rows.append(x)
    return rows
def ten():
    """the ten experimental frames, once. The rows must be those of ranking-frames-118."""
    import ten118 as M
    locked();assert not (HERE/'rows_ten.json').exists(),'the ten-frame run was already made'
    rows=ten_rows(M.load(),E.load(ROOT/'ensemble-118'/'weights-synthetic.pt'));old=json.loads((ROOT/'ranking-frames-118'/'rows.json').read_text())['rows']
    assert len(old)==len(rows) and all(o['block']==r['block'] and o['i']==r['i'] and o['j']==r['j'] and o['state']==r['state'] and abs(o.get('evidence',0)-r.get('evidence',0))<1e-9 for o,r in zip(old,rows)),'rows differ from ranking-frames-118'
    (HERE/'rows_ten.json').write_text(json.dumps(rows))
if __name__=='__main__':{'pilot':pilot,'run':run,'ten':ten}[sys.argv[1]]()
