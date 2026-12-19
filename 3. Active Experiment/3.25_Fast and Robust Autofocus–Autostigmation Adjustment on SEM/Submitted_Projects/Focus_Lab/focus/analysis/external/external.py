"""Independent feature validation. Usage from release root: python -I -B analysis/external/external.py ZIP_FOLDER NEW_RESULTS_FOLDER"""
import os,sys,zipfile,io,csv,json,hashlib
from pathlib import Path
import numpy as np
import cv2
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'code'))
from signals import optics,VOLS,read
from angular import unit,anis

md={0:'b203da30ffe73b37e237b0588e54b89e',2:'1bf7b423580a1474239ab76a7d50e969'}
features=['pair','base','minus','plus','average']
controls=features[1:]+['constant']
def rot(matrix):
    u,s,vt=np.linalg.svd(matrix)
    return u@vt
def raw_orientation():
    mats=[]
    for v in VOLS:
        a=anis(read(v)[2:-2,2:-2,2:-2])
        m=len(a)//2
        q=np.indices((len(a),len(a))).reshape(2,-1).T
        mats.append(unit((a[m+1]-a[m-1]).reshape(-1,2)).T@unit(m-q)/len(q))
    return rot(np.mean(mats,axis=0))
def extract(folder,idx):
    file=folder/f'deepfocus_dataset_{idx}.zip'
    with file.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==md[idx]
    rng=np.random.default_rng(325)
    rows=[];hashes=[];skips=[]
    with zipfile.ZipFile(file)as z:
        for path in sorted(k for k in z.namelist()if k.endswith('_summary.csv')):
            db=list(csv.DictReader(io.TextIOWrapper(z.open(path),encoding='utf-8-sig')))
            db=[r for r in db if not r['fname'].endswith('_focused_after.png')]
            by={r['fname']:r for r in db}
            assert len(db)==len(by)
            d=path.rsplit('/',1)[0]
            series='/'.join(d.split('/')[-2:])
            for k,r in by.items():
                if not k.endswith('_base.png'):continue
                delta=float(r['target_wd'])*1e6-float(r['wd'])*1e6
                target=[float(r['target_astig'+axis])-float(r['astigm'+axis])for axis in 'xy']
                if np.linalg.norm(target)==0:skips.append((series,k));continue
                h={};sigmas=(0,2,8)if idx==2 and abs(delta)<5 else (0,)
                for suffix,offset in [('base',0),('pert-5000',-5),('pert5000',5)]:
                    name=k.replace('_base.png','_'+suffix+'.png')
                    p=by[name]
                    assert abs((float(p['wd'])-float(r['wd']))*1e6-offset)<.001
                    assert all(abs(float(p[key])-float(r[key]))<1e-6 for key in ['astigmx','astigmy','target_wd','target_astigx','target_astigy'])
                    im=cv2.imdecode(np.frombuffer(z.read(d+'/'+name),np.uint8),cv2.IMREAD_UNCHANGED)
                    assert im.ndim==2 and im.dtype==np.uint8, (im.shape,im.dtype)
                    hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
                    for s in sigmas:
                        a=im if not s else np.clip(np.rint(im+rng.normal(0,s,im.shape)),0,255).astype(np.uint8)
                        b=optics(a).reshape(4,4)
                        h[s,offset]=(b[:,0::2]-b[:,1::2]).mean(axis=0)
                for s in sigmas:
                    p,m=h[s,5],h[s,-5]
                    rows.append(dict(series=series,basefile=k,noise=s,wd=delta,target=target,
                              pair=p-m,base=h[s,0],minus=m,plus=p,average=(m+p)/2))
    print('Archive',idx,'clean settings',sum(r['noise']==0 for r in rows),'excluded',skips,'duplicate frames',len(hashes)-len(set(hashes)),flush=True)
    return rows,hashes

def groups(rows):
    a=np.array([r['series']for r in rows])
    return {g:np.where(a==g)[0]for g in sorted(set(a.tolist()))}
def matrix(rows,k):
    return unit(np.array([r[k]for r in rows]))
def score(train,test):
    train=[r for r in train if abs(r['wd'])<5]
    test=[r for r in test if not r['noise']]+[r for r in test if r['noise']]
    cal=groups(train)
    weight=np.zeros(len(train))
    for ix in cal.values():weight[ix]=1/len(ix)/len(cal)
    y0=matrix(train,'target');y=matrix(test,'target')
    trans={k:rot((weight[:,None]*matrix(train,k)).T@y0)for k in features}
    trans['raw']=raw_orientation()
    pred={k:matrix(test,k)@trans[k]for k in features}
    pred['raw']=matrix(test,'pair')@trans['raw']
    pred['constant']=np.tile(unit(weight[None,:]@y0),(len(test),1))
    cos={k:(p*y).sum(axis=1)for k,p in pred.items()}
    truth=np.array([r['target']for r in test])
    ok={k:np.sign(p)==np.sign(y)for k,p in pred.items()}
    def summary(ix):
        result={'n':len(ix)}
        for k in pred:
            result[k]=float(np.mean(cos[k][ix]))
            signacc=[]
            for j in range(2):
                block=[ok[k][ix,j][np.sign(y[ix,j])==s]for s in [-1,1]]
                if all(len(x)>0 for x in block):signacc.append(float(np.mean([x.mean()for x in block])))
            result[k+'_balanced']=float(np.mean(signacc))if len(signacc)==2 else None
        return result
    bracket=np.array([abs(r['wd'])<5 for r in test]);noise=np.array([r['noise']for r in test])
    g=groups(test)
    blocks={}
    for name,mask in [('primary',bracket&(noise==0)),('all',noise==0),('outside',~bracket&(noise==0)),('G2',noise==2),('G8',noise==8)]:
        per={k:summary(ix[mask[ix]])for k,ix in g.items()if mask[ix].any()}
        avg={k:float(np.mean([r[k]for r in per.values()]))for k in pred}
        winner=max(controls,key=avg.get)
        gain=avg['pair']-avg[winner]
        pooled=summary(np.where(mask)[0])
        blocks[name]=dict(series=per,means=avg,best=winner,gain=gain,pooled=pooled)
        print(name,pooled['n'],avg,'gain',gain,flush=True)
    primary=blocks['primary'];per=primary['series']
    assert len(per)==7 and primary['pooled']['n']==29 and blocks['all']['pooled']['n']==130
    omit={k:min(float(np.mean([v['pair']-v[c]for b,v in per.items() if b!=k]))for c in controls)for k in g}
    wins=sum(v['pair']>v[primary['best']]for v in per.values())
    w=np.zeros(len(test))
    primary_mask=bracket&(noise==0)
    for ix in g.values():
        sub=ix[primary_mask[ix]];w[sub]=1/len(g)/len(sub)
    rng=np.random.default_rng(325)
    p0=(weight[:,None]*matrix(train,'pair')).T
    q=matrix(test,'pair')
    null=np.array([w@((q@rot(p0@y0[rng.permutation(len(y0))]))*y).sum(axis=1) for i in range(999)])
    high=float(np.quantile(null,.95))
    passed=bool(primary['means']['pair']>max(0,high) and primary['gain']>=.10 and wins>=5 and min(omit.values())>0)
    sign={}
    for name,cond in [('small',abs(truth)<1),('large',abs(truth)>=1)]:
        mask=primary_mask[:,None] & (truth!=0) & cond
        sign[name]=dict(n=int(mask.sum()),**{k:int(a[mask].sum())for k,a in ok.items()})
    return dict(blocks=blocks,calibration_series=len(cal),calibration_n=len(train),aligned={k:v.tolist()for k,v in trans.items()},wins=wins,leave_out=omit,shuffle95=high,sign=sign,passed=passed)
if __name__=='__main__':
    cv2.setNumThreads(1)
    directory,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False,parents=True)
    train,h1=extract(directory,0);test,h2=extract(directory,2)
    assert not set(h1)&set(h2)
    result=score(train,test)
    result['repeated_images']=[len(h)-len(set(h)) for h in (h1,h2)]
    (out/'decision.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print('PASS',result['passed'],result['wins'],result['shuffle95'])

