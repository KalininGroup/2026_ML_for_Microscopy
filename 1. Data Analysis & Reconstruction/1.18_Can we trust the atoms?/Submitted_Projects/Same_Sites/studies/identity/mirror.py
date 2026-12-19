"""Falsification diagnostic only. Local mirror symmetry is neither necessary nor sufficient for site identity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from common import *
from scipy.stats import rankdata
def mirror(P,shape,Z=None,exclude=None):
    # For each real or decoy centre exclude the source row then select a and c.
    if Z is None:Z=P;exclude=np.arange(len(P))
    n=len(Z)
    f=np.full(n,np.nan);pitch=f.copy()
    if not n or len(P)<3:return f,pitch
    tree=cKDTree(P)
    def closest(pt,ban):
        # up to 2 excluded, break equal-distance ties in row order
        d,j=tree.query(pt,k=min(4,len(P)))
        ok=(j[:,:,None]!=ban[:,None,:]).all(2)
        k=ok.argmax(1);m=np.arange(len(pt))
        best=j[m,k];dist=d[m,k]
        ties=(ok&(d<=dist[:,None]+1.e-10)).sum(1)>1
        for t in np.flatnonzero(ties):
            valid=set(tree.query_ball_point(pt[t],dist[t]+1e-9))-set(ban[t])
            best[t]=min(valid,key=lambda h:(np.linalg.norm(P[h]-pt[t]),h))
        return best
    near=closest(Z,exclude[:,None])
    a=P[near];T=2*Z-a
    pitch=np.linalg.norm(a-Z,axis=1)
    witness=closest(T,np.column_stack([exclude,near]))
    ok=((T>=0)&(T<=np.array(shape[::-1])-1)).all(1)&(pitch>0)
    f[ok]=np.linalg.norm(P[witness[ok]]-T[ok],axis=1)/pitch[ok]
    return f,pitch
def auc(a,b):
 if not len(a) or not len(b):return np.nan
 n=len(a)
 v=rankdata(np.r_[a,b])[:n].sum()-n*(n+1)/2.
 return 1.-v/(n*len(b))
def probe(ds,tag):
 # Each flagged centre and its nearby decoy use exactly the same neighbours, excluding the flagged row.
 arrays={};row=[]
 for meta,X,(A,B,e,link),(y,ids)in zip(idx(ds),scans(ds),predictions(ds,tag),ground(ds,tag),strict=True):
    P=A[:,:2];h,w=X.shape
    key=meta['group_id'];name=meta['image_id']
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(('118/'+ds+'/'+name).encode()).digest()[:8],'little'))
    ii=ids[:,0];known=np.isin(np.arange(len(A)),ii[ii>=0])
    f,pitch=mirror(P,X.shape)
    sets0={'observed':(known,~known)}
    if ds=='synthetic':
        phi=rng.uniform(0,2*np.pi);proj=P@np.array([np.cos(phi),np.sin(phi)])
        part=np.flatnonzero(known)
        hide=part[np.argsort(proj[part],kind='stable')[:int(np.ceil(len(part)*.3))]]
        masked=np.isin(np.arange(len(A)),hide)
        sets0['masked']=(known&~masked,masked)
    for mode,(used,bad)in sets0.items():
        ind=np.flatnonzero(bad)
        if not len(P):continue
        for null in ['disc','uniform']:
            if null=='disc':
                angle=rng.uniform(0,np.pi*2,len(ind));radius=np.sqrt(rng.random(len(ind)))*pitch[ind]
                Z=P[ind]+radius[:,None]*np.column_stack([np.cos(angle),np.sin(angle)])
            else: Z=rng.random((len(ind),2))*[w-1,h-1]
            dec=np.full(len(ind),np.nan)
            ok=((Z>=0)&(Z<=[w-1,h-1])).all(1)
            dec[ok]=mirror(P,X.shape,Z[ok],ind[ok])[0]
            vals=[f[used],f[bad],dec]
            pts=arrays.setdefault((key,mode,null),[[],[],[]])
            for i,v in enumerate(vals):pts[i].extend(v[np.isfinite(v)].tolist())
            row.append(dict(group=key,field=name,scenario=mode,null=null,**{k:int(a)for k,a in zip(['known','unknown','control','known_excluded','unknown_excluded','control_excluded'],[np.isfinite(v).sum()for v in vals]+[np.isnan(v).sum()for v in vals])}))
 return arrays,row
def examine(ds,tag):
 arrays,rr=probe(ds,tag)
 table=[]
 for (g,mode,null),ss in sorted(arrays.items()):
    a,b,c=ss
    md=auc(a,c);ud=auc(b,c);fake=auc(c[::2],c[1::2])
    ok=min(map(len,ss))>=30 and md>=.9
    table.append(dict(ds=ds,tag=tag,group=g,mode=mode,null=null,n_matched=len(a),n_unknown=len(b),n_control=len(c),
       A_md=md,A_ud=ud,J=(ud-.5)/(md-.5)if ok else '',placebo=(fake-.5)/(md-.5)if ok else '',eligible=int(ok)))
 writecsv(out/(ds+'-'+tag+'-mirror-fields.csv'),rr)
 return table
def run():
 locked()
 assert (out/'scored.json').exists()
 table=[]
 for ds in ('synthetic','wei'):
    for tag in tags: table+=examine(ds,tag)
 writecsv(out/'mirror.csv',table)
 rows=[]
 for ds,tag,mode,null in sorted(set((r['ds'],r['tag'],r['mode'],r['null'])for r in table)):
    d=[r for r in table if (r['ds'],r['tag'],r['mode'],r['null'])==(ds,tag,mode,null)]
    g=[r for r in d if r['eligible']]
    stats=dict(ds=ds,tag=tag,mode=mode,null=null,groups=len(d),enough_counts=sum(min(r['n_matched'],r['n_unknown'],r['n_control'])>=30 for r in d),eligible=len(g))
    for label in ('J','placebo'):
        nums=np.array([r[label]for r in g])
        v=['','','']
        if len(nums)>0:
            med=np.median(nums)
            vals=np.random.default_rng(118).choice(nums,(10000,len(nums)))
            v=[med,*np.quantile(np.median(vals,axis=1),[.025,.975])]
        stats.update(zip([label,label+'_lo',label+'_hi'],v))
    rows.append(stats)
 writecsv(out/'mirror-screen.csv',rows)
if __name__=='__main__':run()
