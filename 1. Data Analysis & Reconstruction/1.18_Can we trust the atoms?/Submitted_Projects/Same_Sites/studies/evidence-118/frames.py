"""Failure example, per-image trade-off, nesting check and warnings table. NumPy and SciPy only.
Usage: python -E -B frames.py   (writes frames.json, per_image.csv, nesting.json, warnings.json)"""
import json,hashlib,sys,csv
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,maximum_filter
here=Path(__file__).resolve().parent;root=here.parent;inp=root/'identity'/'inputs';den=root/'denoisers-118'
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
L=json.loads((here/'protocol.lock.json').read_text())
for n,h in L['sha256'].items():assert H(here/n)==h,n
for n,h in json.loads((den/'detections.sha256.json').read_text()).items():assert H(den/'detections'/n)==h,n
sys.path.insert(0,str(root/'benchmark'/'study'));import matching
ARMS=['raw','gauss_archived','gauss_first'];NAME={'raw':'raw','gauss_archived':'starter pipeline','gauss_first':'filtered first'}
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def edges(xy):   # same rule as denoisers-118/score.py
    if len(xy)<2:return np.empty((0,2),int)
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2)
def processed(x,arm):
    """the image the finder thresholds at 0.25"""
    if arm=='gauss_first':x=gaussian_filter(x,1.)
    lo,hi=np.percentile(x,[1,99]);s=(x-lo)/max(hi-lo,1e-12)
    return gaussian_filter(s,1.) if arm=='gauss_archived' else s
def load():
    det=rd(den/'detections'/'experimental.npz');ref=rd(inp/'experimental'/'reference.npz');im=rd(inp/'experimental'/'images.npz');idx=json.loads((inp/'experimental'/'index.json').read_text());F=[]
    for i,shape in enumerate(im['shape']):
        x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float);xy=ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float);e=edges(xy);Lr=np.hypot(*(xy[e[:,0]]-xy[e[:,1]]).T)
        f=dict(i=i,id=idx[i].get('image_id',str(i)),x=x,xy=xy,e=e,arm={})
        for a in ARMS:
            p=det[a][det[a+'_cut'][i]:det[a+'_cut'][i+1],:2];ix,dist=matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            ok=(asg[e[:,0]]>=0)&(asg[e[:,1]]>=0);er=np.full(len(e),np.nan);er[ok]=np.abs(np.hypot(*(p[asg[e[ok,0]]]-p[asg[e[ok,1]]]).T)-Lr[ok])
            f['arm'][a]=dict(p=p,asg=asg,ok=ok,er=er,tp=len(ix),fp=len(p)-len(ix),fn=len(xy)-len(ix),pos=float(dist.mean()) if len(ix) else None)
        F.append(f)
    return F
def main():
    F=load();rows=[];tot={a:dict(m=0,tp=0,fp=0,fn=0) for a in ARMS};sh_n=0;sh={a:0. for a in ARMS};ret_per=[]
    for f in F:
        A=f['arm'];shared=A['raw']['ok']&A['gauss_archived']['ok']&A['gauss_first']['ok'];sh_n+=int(shared.sum())
        f['returned']=A['raw']['ok']&~A['gauss_archived']['ok']&A['gauss_first']['ok'];f['lost_both']=A['raw']['ok']&~A['gauss_archived']['ok']&~A['gauss_first']['ok'];ret_per.append(int(f['returned'].sum()))
        for a in ARMS:
            r=A[a];tp,fp,fn=r['tp'],r['fp'],r['fn'];tot[a]['m']+=int(r['ok'].sum());tot[a]['tp']+=tp;tot[a]['fp']+=fp;tot[a]['fn']+=fn;sh[a]+=float(r['er'][shared].sum())
            rows.append(dict(frame=f['i']+1,image_id=f['id'],arm=NAME[a],reference_spacings=len(f['e']),measurable=int(r['ok'].sum()),coverage=round(float(r['ok'].mean()),4),shared_three_arm=int(shared.sum()),
                agreement_px=round(float(r['er'][shared].mean()),4),precision=round(tp/max(1,tp+fp),4),recall=round(tp/max(1,tp+fn),4),f1=round(2*tp/max(1,2*tp+fp+fn),4),missing=fn,extra=fp,
                lost_vs_raw=int((A['raw']['ok']&~r['ok']).sum()),gained_vs_raw=int((~A['raw']['ok']&r['ok']).sum())))
    with (here/'per_image.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    # frame and crop by the registered rule
    k=int(np.argmax(ret_per));f=F[k];mid=(f['xy'][f['e'][:,0]]+f['xy'][f['e'][:,1]])/2;m=mid[f['returned']];h,w_=f['x'].shape;best=(-1,0,0)
    for r0 in range(0,h-96+1,8):
        for c0 in range(0,w_-96+1,8):
            n=int(((m[:,0]>=c0)&(m[:,0]<c0+96)&(m[:,1]>=r0)&(m[:,1]<r0+96)).sum())
            if n>best[0]:best=(n,r0,c0)
    # peak height of each reference column against the cutoff, chosen frame
    hts={}
    for a in('gauss_archived','gauss_first'):
        P=maximum_filter(processed(f['x'],a),size=5);rc=np.clip(np.rint(f['xy'][:,::-1]).astype(int),0,[h-1,w_-1]);hts[a]=P[rc[:,0],rc[:,1]].tolist()
    A=f['arm'];lostcol=(A['raw']['asg']>=0)&(A['gauss_archived']['asg']<0)
    pooled={NAME[a]:dict(measurable=tot[a]['m'],coverage=round(tot[a]['m']/sum(len(g['e']) for g in F),4),agreement_px=round(sh[a]/sh_n,4),precision=round(tot[a]['tp']/(tot[a]['tp']+tot[a]['fp']),4),recall=round(tot[a]['tp']/(tot[a]['tp']+tot[a]['fn']),4),missing=tot[a]['fn'],extra=tot[a]['fp']) for a in ARMS}
    out=dict(reference_spacings=sum(len(g['e']) for g in F),shared_three_arm=sh_n,pooled=pooled,returned_per_frame=ret_per,lost_both_per_frame=[int(g['lost_both'].sum()) for g in F],
        chosen_frame=k+1,chosen_id=f['id'],crop=dict(row0=best[1],col0=best[2],size=96,returned_in_crop=best[0]),
        chosen=dict(columns=len(f['xy']),columns_found_raw=int((A['raw']['asg']>=0).sum()),columns_lost_starter=int(lostcol.sum()),columns_lost_starter_found_first=int((lostcol&(A['gauss_first']['asg']>=0)).sum()),
            height_starter=hts['gauss_archived'],height_first=hts['gauss_first'],found_raw=(A['raw']['asg']>=0).tolist(),found_starter=(A['gauss_archived']['asg']>=0).tolist(),found_first=(A['gauss_first']['asg']>=0).tolist()))
    (here/'frames.json').write_text(json.dumps(out,indent=1))
    # nesting: identical-coordinate detections across the two orders, every cohort
    nest={}
    for ds in('experimental','synthetic','wei','dev'):
        d=rd(den/'detections'/(ds+'.npz'));n=len(d['raw_cut'])-1;c=dict(images=n,starter=0,first=0,starter_in_first=0,first_in_starter=0,images_starter_subset=0,images_first_subset=0,images_equal=0)
        for i in range(n):
            a=d['gauss_archived'][d['gauss_archived_cut'][i]:d['gauss_archived_cut'][i+1],:2];b=d['gauss_first'][d['gauss_first_cut'][i]:d['gauss_first_cut'][i+1],:2]
            if len(a) and len(b):
                da,_=cKDTree(b).query(a);db,_=cKDTree(a).query(b);x=int((da<1e-6).sum());y=int((db<1e-6).sum())
            else:x=y=0
            c['starter']+=len(a);c['first']+=len(b);c['starter_in_first']+=x;c['first_in_starter']+=y;c['images_starter_subset']+=x==len(a);c['images_first_subset']+=y==len(b);c['images_equal']+=(x==len(a) and y==len(b))
        nest[ds]={k_:int(v) for k_,v in c.items()}
    (here/'nesting.json').write_text(json.dumps(nest,indent=1))
    # warnings, read from the shipped-tool record
    S=json.loads((root/'trust-118'/'shipped.json').read_text());W={}
    for ds in('synthetic','wei','experimental','bfo'):
        s=S[ds];W[ds]=dict(candidates=s['changed'],failures=s['real'],warnings=s['flagged'],caught=s['flagged_real'],missed=s['rejected_real'],false_alarms=s['flagged']-s['flagged_real'],
            share_of_failures_caught=round(s['flagged_real']/s['real'],4),share_of_warnings_false=round(1-s['flagged_real']/s['flagged'],4),cleared=s['rejected'],warn_on_everything_false_share=round(1-s['real']/s['changed'],4))
    (here/'warnings.json').write_text(json.dumps(W,indent=1))
    return F,out,nest,W
if __name__=='__main__':
    F,out,nest,W=main()
    print('returned per frame',out['returned_per_frame'],'lost in both',out['lost_both_per_frame']);print('chosen frame',out['chosen_frame'],out['chosen_id'],out['crop']);print('chosen frame columns',{k:v for k,v in out['chosen'].items() if not isinstance(v,list)})
    for k,v in out['pooled'].items():print(' ',k,v)
    print('three-arm shared spacings',out['shared_three_arm'],'of',out['reference_spacings'])
    for ds,c in nest.items():print(' nesting',ds,c)
    for ds,c in W.items():print(' warnings',ds,c)
    import io;print(open(here/'per_image.csv').read())
