"""Two follow-up experiments on the repeated-scan truth of ../repeat118.py. NumPy and SciPy only.
A: cutoff stress. The starter is run raw, smoothed and filtered first at a raised cutoff, where smoothing drops real columns.
B: match radius. The registered primary of the parent study is rescored with a match radius of 1.5 and of 3 px and no ambiguous band.
Usage: python -E -B stress.py pilot | run | analyze   (pilot and run need ZHANG118 and VASUDEVAN118)"""
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
import repeat118 as R
T=R.T;SF=T.starter_fast;CUT=0.55;S=3.0
A=('cohort','block','frame','real','cutoff_loss','returns','evidence','confidence','margin','length')
Bf=('cohort','block','frame','radius','real','evidence','length_error')
def sites(raw,shift,C,match,ambig):
    """as repeat118.label_sites, with the match radius and the outer radius of the ambiguous band given"""
    p=raw+shift[::-1];lab=np.zeros(len(raw),int);col=np.full(len(raw),-1)
    if not len(raw):return lab,col
    d,j=cKDTree(C['cols']).query(p);dn,jn=cKDTree(p).query(C['cols']);first=np.zeros(len(raw),bool);first[jn[dn<=match]]=True
    ok=(d<=match)&first;lab[ok]=1;col[ok]=j[ok];lab[(d>match)&(d<=ambig)]=-1
    m=C['margin'];h,w=C['mean'].shape;lab[(p<m).any(1)|(p[:,0]>w-1-m)|(p[:,1]>h-1-m)]=-1
    if len(C['unconfirmed']):lab[cKDTree(C['unconfirmed']).query(p)[0]<=R.NODE+1]=-1
    return lab,col
def frame_a(img,shift,C):
    r=SF.predict(img,0.,4,CUT);s=SF.predict(img,1.,4,CUT);f=SF.predict(ndi.gaussian_filter(img,1.),0.,4,CUT)['xy'];raw=r['xy'];rows=[]
    if len(raw)<2:return rows
    e,_=T.pairs_of(raw);lk=T.links(raw,s['xy']);back=T.links(raw,f);mg=np.empty(len(raw));h,w=img.shape
    for k,(x,y) in enumerate(raw):
        c,q=int(round(x)),int(round(y));mg[k]=s['processed'][max(0,q-2):min(h,q+3),max(0,c-2):min(w,c+3)].max()-CUT
    lab,col=sites(raw,shift,C,R.MATCH,R.AMBIG);lo,hi=np.percentile(img,[1,99]);sc=(img-lo)/max(hi-lo,1e-12)
    for i,j in e:
        L=float(np.hypot(*(raw[i]-raw[j])))
        if L<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
        if lab[i]<0 or lab[j]<0:rows.append(None);continue
        un=[k for k in(i,j) if lk[k]<0]
        rows.append(dict(real=int(lab[i]==1 and lab[j]==1 and col[i]!=col[j]),cutoff_loss=int(all(mg[k]<0 for k in un)),returns=int(all(back[k]>=0 for k in un)),
            evidence=R.evidence(sc,raw[i],raw[j],S),confidence=float(min(r['confidence'][i],r['confidence'][j])),margin=float(min(mg[i],mg[j])),length=L))
    return rows
def frame_b(img,shift,C,radius):
    det=T.detect(img);sg=T.signals(det);lk=sg['link'];raw=det['raw'];lab,col=sites(raw,shift,C,radius,radius);lo,hi=np.percentile(img,[1,99]);sc=(img-lo)/max(hi-lo,1e-12);rows=[]
    for q,(i,j) in enumerate(sg['e']):
        if sg['length'][q]<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
        if lab[i]<0 or lab[j]<0:rows.append(None);continue
        real=int(lab[i]==1 and lab[j]==1 and col[i]!=col[j]);err=abs(float(sg['length'][q])-float(np.hypot(*(C['cols'][col[i]]-C['cols'][col[j]])))) if real else ''
        rows.append(dict(radius=radius,real=real,evidence=R.evidence(sc,raw[i],raw[j],S),length_error=err))
    return rows
def collect(blocks,parts):
    ra=[];rb=[];info=[]
    for cohort,get,b,first in blocks:
        C=R.consensus(get,b,first);ok=bool(len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes']);d=dict(cohort=cohort,block=b,scored=ok,a_candidates=0,a_excluded=0)
        if ok:
            for k in C['test']:
                if 'a' in parts:
                    for q in frame_a(C['imgs'][k],C['shifts'][k],C):
                        d['a_candidates']+=1
                        if q is None:d['a_excluded']+=1
                        else:ra.append(dict(q,cohort=cohort,block=b,frame=k))
                if 'b' in parts:
                    for rad in(1.5,3.0):
                        for q in frame_b(C['imgs'][k],C['shifts'][k],C,rad):
                            if q is not None:rb.append(dict(q,cohort=cohort,block=b,frame=k))
        info.append(d);print(d,flush=True)
    return ra,rb,info
def shares(keep,real):return float(keep[real].mean()) if real.any() else float('nan'),float((~keep[~real]).mean()) if (~real).any() else float('nan')
def boot(g):
    ids=np.unique(g);idx=[np.nonzero(g==i)[0] for i in ids];rng=np.random.default_rng(118);return [np.concatenate([idx[j] for j in rng.integers(0,len(ids),len(ids))]) for _ in range(10000)]
def ci(v):return np.round(np.nanquantile(np.array(v,float),[.025,.975],axis=0),4).tolist()
def pilot():
    ra,_,info=collect([('zhang',R.frames(),b,None) for b in(1,2)],'a');real=np.array([r['real'] for r in ra],bool);cl=np.array([r['cutoff_loss'] for r in ra],bool);ret=np.array([r['returns'] for r in ra],bool)
    out=dict(cutoff=CUT,width_px=S,blocks=info,candidates=len(ra),real=int(real.sum()),cutoff_loss=int(cl.sum()),cutoff_loss_real=int((cl&real).sum()),returns=int((cl&ret).sum()),returns_real=int((cl&ret&real).sum()),thresholds={},cleared_at_threshold={})
    for n in('evidence','confidence','margin','length'):
        v=np.array([r[n] for r in ra]);t=float(np.quantile(v[cl&real],.01));out['thresholds'][n]=t;out['cleared_at_threshold'][n]=round(float(((v<t)&cl&~real).sum()/max(1,(cl&~real).sum())),4)
    (HERE/'pilot.json').write_text(json.dumps(out,indent=1));print(json.dumps({k:v for k,v in out.items() if k!='blocks'},indent=1))
def run():
    lock=json.loads((HERE/'protocol.lock.json').read_text())
    for f,h in lock['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
    z=R.frames();ra,rb,info=collect([('zhang',z,b,None) for b in range(3,20)]+[('vasudevan',R.stack(),0,0)],'ab')
    for name,F,rows in(('rows_a.csv',A,ra),('rows_b.csv',Bf,rb)):
        with (HERE/name).open('w',newline='') as f:
            w=csv.DictWriter(f,F,extrasaction='ignore');w.writeheader();w.writerows(rows)
    (HERE/'blocks.json').write_text(json.dumps(info,indent=1))
def analyze():
    P=json.loads((HERE/'pilot.json').read_text());PP=json.loads((HERE.parent/'pilot.json').read_text());res={'cutoff':CUT,'blocks':json.loads((HERE/'blocks.json').read_text())}
    ra=list(csv.DictReader((HERE/'rows_a.csv').open()));rb=list(csv.DictReader((HERE/'rows_b.csv').open()))
    for cohort,unit in(('zhang','block'),('vasudevan','frame')):
        D=[r for r in ra if r['cohort']==cohort];real=np.array([r['real']=='1' for r in D]);cl=np.array([r['cutoff_loss']=='1' for r in D]);ret=np.array([r['returns']=='1' for r in D]);g=np.array([int(r[unit]) for r in D]);dr=boot(g)
        o=dict(candidates=len(D),real=int(real.sum()),cutoff_loss=int(cl.sum()),cutoff_loss_real=int((cl&real).sum()),link_loss=int((~cl).sum()),link_loss_real=int((~cl&real).sum()))
        q=cl&ret;o['returns']=dict(n=int(q.sum()),real=int((q&real).sum()),share_real=round(float(real[q].mean()),4) if q.any() else None,ci=ci([real[d][q[d]].mean() if q[d].any() else np.nan for d in dr]),
            share_of_real_cutoff_losses_returned=round(float((q&real).sum()/max(1,(cl&real).sum())),4))
        o['rules']={}
        for n in('evidence','confidence','margin','length'):
            v=np.array([float(r[n]) for r in D]);k=v>=P['thresholds'][n];a,b=shares(k[cl],real[cl]);bs=[shares(k[d][cl[d]],real[d][cl[d]]) for d in dr]
            o['rules'][n]=dict(kept_real=int((k&cl&real).sum()),real=int((cl&real).sum()),cleared_spurious=int((~k&cl&~real).sum()),spurious=int((cl&~real).sum()),share_real_kept=round(a,4),share_spurious_cleared=round(b,4),share_real_kept_ci=ci([x[0] for x in bs]),share_spurious_cleared_ci=ci([x[1] for x in bs]),auc=R.auc(v[cl],real[cl]))
        e=o['rules']['evidence']
        if cohort=='zhang':
            o['a1_returns_passes']=bool(o['returns']['share_real'] is not None and o['returns']['share_real']>=.90 and o['returns']['ci'][0]>=.85)
            o['a2_evidence_passes']=bool(e['share_real_kept']>=.95 and e['share_spurious_cleared']>=.80 and e['share_real_kept_ci'][0]>=.90 and e['share_spurious_cleared_ci'][0]>=.70)
        res['a_'+cohort]=o
        ob={}
        for rad in('1.5','3.0'):
            Db=[r for r in rb if r['cohort']==cohort and r['radius']==rad];rl=np.array([r['real']=='1' for r in Db]);ev=np.array([float(r['evidence']) for r in Db]);k=ev>=PP['thresholds']['evidence'];gb=np.array([int(r[unit]) for r in Db]);db=boot(gb);a,b=shares(k,rl);bs=[shares(k[d],rl[d]) for d in db]
            err=np.array([float(r['length_error']) if r['length_error']!='' else np.nan for r in Db])
            ob[rad]=dict(candidates=len(Db),real=int(rl.sum()),share_real_kept=round(a,4),share_spurious_cleared=round(b,4),share_real_kept_ci=ci([x[0] for x in bs]),share_spurious_cleared_ci=ci([x[1] for x in bs]),
                median_length_error_real_kept=round(float(np.nanmedian(err[rl&k])),3) if (rl&k).any() else None,median_length_error_real_cleared=round(float(np.nanmedian(err[rl&~k])),3) if (rl&~k).any() else None,
                p90_length_error_real_kept=round(float(np.nanquantile(err[rl&k],.9)),3) if (rl&k).any() else None,p90_length_error_real_cleared=round(float(np.nanquantile(err[rl&~k],.9)),3) if (rl&~k).any() else None,
                meets_bar=bool(a>=.95 and b>=.80))
        res['b_'+cohort]=ob
    (HERE/'results.json').write_text(json.dumps(res,indent=1))
    for k in('a_zhang','a_vasudevan'):
        o=res[k];print(k,{x:o[x] for x in('candidates','real','cutoff_loss','cutoff_loss_real','link_loss','link_loss_real')});print('  returns',o['returns'])
        for n,r in o['rules'].items():print('  %-10s kept %d/%d %.3f %s cleared %d/%d %.3f %s auc %.3f'%(n,r['kept_real'],r['real'],r['share_real_kept'],r['share_real_kept_ci'],r['cleared_spurious'],r['spurious'],r['share_spurious_cleared'],r['share_spurious_cleared_ci'],r['auc']))
    print('A1 passes',res['a_zhang']['a1_returns_passes'],'A2 passes',res['a_zhang']['a2_evidence_passes'])
    for k in('b_zhang','b_vasudevan'):print(k,json.dumps(res[k]))
if __name__=='__main__':{'pilot':pilot,'run':run,'analyze':analyze}[sys.argv[1]]()
