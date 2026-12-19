"""A detector as the judge of cutoff losses: a spacing the starter's raised cutoff dropped is kept as real when the retrained ensemble of
../wide-118 has a detection within RADIUS px of both of its raw peaks. Candidates, truth and bar are those of ../repeat-118/stress, experiment A,
through ../score-118, imported unchanged.
Usage: python -E -B judge118.py pilot | run     (ZHANG118, VASUDEVAN118 and the GPU)"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'score-118'))
import score118 as Q
E=Q.E;R=Q.R;T=Q.T;S=Q.S;SF=Q.SF;CUT=Q.CUT
RADIUS=2.25;FAR=99.
def reach(raw,det):
    """for each raw peak, the distance to the nearest detection if the two are mutual nearest neighbours, else FAR"""
    det=np.asarray(det,float).reshape(-1,2);out=np.full(len(raw),FAR)
    if len(det):
        d,j=cKDTree(det).query(raw);_,i=cKDTree(raw).query(det);ok=i[j]==np.arange(len(raw));out[ok]=d[ok]
    return out
def collect(blocks):
    old=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');new=E.load(ROOT/'wide-118'/'weights-wide.pt');rows=[]
    for cohort,get,b,first in blocks:
        C=R.consensus(get,b,first);n0=len(rows)
        if len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes']:
            for k in C['test']:
                img=C['imgs'][k];shift=C['shifts'][k];mo=np.stack([E.norm(D) for D in E.apply(old,img)]);mw=np.stack([E.norm(D) for D in E.apply(new,img)])
                base=Q.frame_a(img,shift,C,mo)          # the candidates of score-118, in its order
                raw=SF.predict(img,0.,4,CUT)['xy'];s=SF.predict(img,1.,4,CUT);e,_=T.pairs_of(raw);lk=T.links(raw,s['xy']);lab,col=S.sites(raw,shift,C,R.MATCH,R.AMBIG)
                dw=reach(raw,E.arms(img,mw,*E.DET)['ensemble']);do=reach(raw,E.arms(img,mo,*E.DET)['ensemble']);dn=reach(raw,E.arms(img,mw,E.DET[0],0.)['ensemble']);n=0
                for i,j in e:
                    L=float(np.hypot(*(raw[i]-raw[j])))
                    if L<=T.LINK or (lk[i]>=0 and lk[j]>=0):continue
                    if lab[i]<0 or lab[j]<0:continue
                    d=base[n];n+=1;assert abs(d['length']-L)<1e-9
                    rows.append(dict(cohort=cohort,block=b,frame=int(k),real=d['real'],cutoff_loss=d['cutoff_loss'],evidence=d['evidence'],wide=float(max(dw[i],dw[j])),first=float(max(do[i],do[j])),wide_no_vote=float(max(dn[i],dn[j]))))
                assert n==len(base)
        print(cohort,b,len(rows)-n0,flush=True)
    return rows
def same(rows,old):return len(rows)==len(old) and all(o['cohort']==r['cohort'] and o['block']==r['block'] and o['frame']==r['frame'] and o['real']==r['real'] and o['cutoff_loss']==r['cutoff_loss'] and abs(o['evidence']-r['evidence'])<1e-9 for o,r in zip(old,rows))
def pilot():
    rows=collect([('zhang',R.frames(),b,None) for b in(1,2)]);assert same(rows,json.loads((ROOT/'score-118'/'pilot_rows.json').read_text())),'pilot rows differ from score-118'
    (HERE/'pilot_rows.json').write_text(json.dumps(rows))
def run():
    lock=json.loads((HERE/'protocol.lock.json').read_text())
    for f,h in lock['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
    assert not (HERE/'rows.json').exists(),'the sealed run was already made'
    rows=collect([('zhang',R.frames(),b,None) for b in range(3,20)]+[('vasudevan',R.stack(),0,0)]);assert same(rows,json.loads((ROOT/'score-118'/'rows_a.json').read_text())['rows']),'rows differ from score-118'
    (HERE/'rows.json').write_text(json.dumps(rows))
if __name__=='__main__':{'pilot':pilot,'run':run}[sys.argv[1]]()
