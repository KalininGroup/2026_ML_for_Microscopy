from pathlib import Path
import os,json,sys,csv,io,zipfile,hashlib
import metadata
import numpy as np,cv2,pandas as pd
from scipy.stats import spearmanr
D=Path(__file__).parent
P=Path(os.environ['PACK325'])
sys.path[:0]=[str(P/'code'),os.environ['KG_UP']]
from signals import one,read,VOLS
from sem_fastgym.features import fft_polar_features,DEFAULT_POLAR_CONFIG,steer_lmin
from dataclasses import replace
cv2.setNumThreads(1)
names=['search','multiscale','fft','laplacian']
def digest(file,algorithm='sha256'):
    with file.open('rb') as f:return hashlib.file_digest(f,algorithm).hexdigest()
def scores(a):
    assert a.dtype==np.uint8 and a.ndim==2
    data=one(a)
    assert len(data)==19
    return np.array([data[17],data[0],data[18],np.log(max(1e-12,cv2.Laplacian(a,cv2.CV_64F).var()))])
def verify_indices():
    a=np.random.default_rng(325).integers(0,256,(388,388),dtype=np.uint8)
    search,ms,fft,lap=scores(a)
    f=fft_polar_features(a,polar=replace(DEFAULT_POLAR_CONFIG,lmin_first=False))
    assert len(f)==1
    assert np.isclose(search,np.log(steer_lmin(a,2.0)),atol=1e-6,rtol=0)
    assert np.isclose(fft,np.log(f[0]),atol=1e-6,rtol=0)
    levels=[];x=a.astype(np.float32)
    for k in range(4):
        dx=cv2.Sobel(x,cv2.CV_32F,1,0);dy=cv2.Sobel(x,cv2.CV_32F,0,1)
        levels.append(np.log(np.mean(dx*dx+dy*dy,dtype=float)));x=cv2.pyrDown(x)
    assert abs(ms-np.mean(levels))<1e-6
    print('Features 0,17,18 verified with known input',flush=True)
def crop(a):
    y,x=(np.array(a.shape[:2])-388)//2
    assert min(y,x)>=0
    b=a[y:y+388,x:x+388]
    if b.ndim==3:
        assert np.ptp(b,axis=2).max()==0
        b=b[:,:,0]
    return np.ascontiguousarray(b)
def avg(t):
    return float(t.groupby('offset').correct.mean().mean())
def balanced(t):
    tmp=t.groupby(['series','sign']).correct.mean().unstack()
    assert tmp.notna().all().all(),tmp
    return float(tmp.mean(axis=1).mean())
def focus():
    src=Path(os.environ['EX_DATA'])/'deepfocus_dataset_2.zip'
    assert digest(src,'md5')=='1bf7b423580a1474239ab76a7d50e969'
    data=[];equidistant=0
    with zipfile.ZipFile(src)as z:
        for path in sorted(k for k in z.namelist()if k.endswith('_summary.csv')):
            folder=path.rsplit('/',1)[0]
            series='/'.join(folder.split('/')[-2:]);material=series.split('/')[0]
            items=[r for r in csv.DictReader(io.TextIOWrapper(z.open(path),encoding='utf-8-sig')) if not r['fname'].endswith('_focused_after.png')]
            index={r['fname']:r for r in items};assert len(index)==len(items)
            for k,base in index.items():
                if not k.endswith('_base.png'):continue
                delta=(float(base['target_wd'])-float(base['wd']))*1e6
                off=tuple(round(q,5) for q in (delta,*(float(base['target_astig'+axis])-float(base['astigm'+axis])for axis in 'xy')))
                if abs(delta)<1e-9:equidistant+=1;continue
                results={};distance={}
                for side in (-1,1):
                    name=k.replace('_base.png',f'_pert{side*5000}.png')
                    r=index[name]
                    assert abs((float(r['wd'])-float(base['wd']))*1e6-side*5)<1e-5
                    assert all(abs(float(r[c])-float(base[c]))<1e-8 for c in ('astigmx','astigmy','target_wd','target_astigx','target_astigy'))
                    distance[side]=abs(float(r['wd'])-float(r['target_wd']))
                    a=cv2.imdecode(np.frombuffer(z.read(folder+'/'+name),np.uint8),-1)
                    assert a.shape==(1536,2048)
                    results[side]=dict(crop=scores(crop(a)),full=scores(a))
                right=1 if distance[1]<distance[-1]else -1
                assert np.sign(delta)==right
                for view in ('crop','full'):
                    for j,metric in enumerate(names+['constant_minus','constant_plus']):
                        diff=float(results[1][view][j]-results[-1][view][j]) if j<4 else (-1.0 if j==4 else 1.0)
                        data.append(dict(series=series,material=material,base=k,offset=str(off),sign=right,delta_um=delta,bracket=abs(delta)<5,metric=metric,view=view,diff=diff,correct=(1+np.sign(diff)*right)/2))
            print(series,'complete',flush=True)
    t=pd.DataFrame(data);t.to_csv(D/'focus_pairs.csv',index=False)
    assert len(t)==(130-equidistant)*12 and t.offset.nunique()==90
    print('equidistant',equidistant,flush=True)
    t.groupby(['view','metric','series','sign']).correct.agg(['mean','size']).to_csv(D/'series.csv')
    report=[]
    for (view,metric),g in t.groupby(['view','metric']):
        drop=[avg(g[g.series!=s])for s in sorted(g.series.unique())]
        report.append(dict(view=view,metric=metric,distinct=avg(g),series_balanced=balanced(g),pooled=g.correct.mean(),tin=avg(g[g.material=='tin_on_carbon']),neural=avg(g[g.material=='neural_tissue']),bracket=avg(g[g.bracket]),outside=avg(g[~g.bracket]),median_change=g['diff'].abs().groupby(g.offset).mean().median(),omit_min=min(drop),omit_max=max(drop),ties=int((g.correct==.5).sum())))
    df=pd.DataFrame(report);df.to_csv(D/'focus_summary.csv',index=False); print(df.round(4).to_string(index=False),flush=True)
    return df
def acquisition():
    records=[]
    with metadata.archive()as z:
        ix=metadata.lookup(z)
        assert len(ix)==200
        for mode,lo,hi in [('line','Noisy','Clean'),('dwell','low','high')]:
            for i in range(1,51):
                raw=[z.read(ix[g,i])for g in (lo,hi)]
                x,y=map(metadata.tags,raw)
                for k in ('WD','StigmatorX','StigmatorY','StageX','StageY','HV','ScanRotation','PixelWidth','Spot'):
                    assert x[k]==y[k]
                u,v=[scores(crop(cv2.imdecode(np.frombuffer(r,np.uint8),-1)[:442]))for r in raw]
                for j,metric in enumerate(names):
                    records.append(dict(mode=mode,field=i,metric=metric,noisy=u[j],reference=v[j],delta=u[j]-v[j]))
    d=pd.DataFrame(records);d.to_csv(D/'acquisition_pairs.csv',index=False)
    return d
def noise(d,df):
    hit={k:[]for k in names[:3]}
    for v in VOLS:
        a=read(v);m=len(a)//2
        for k,j in zip(names,[17,0,18]):
            hit[k].append(float(np.mean(abs(a[[m-1,m+1],m,m,j]-a[m,m,m,j]))))
    refs=df[df.view=='crop'].set_index('metric')
    rng=np.random.default_rng(325);report=[]
    for mode in ['line','dwell']:
        draw=rng.integers(0,50,size=(10000,50))
        for metric in names:
            g=d[(d['mode']==mode)&(d.metric==metric)].sort_values('field')
            assert len(g)==g.field.nunique()==50
            dt=g.delta.to_numpy()
            abs_med=np.median(abs(dt));lo,hi=np.percentile(np.median(abs(dt[draw]),axis=1),[2.5,97.5])
            rho=spearmanr(g.noisy,g.reference).statistic
            external=float(refs.loc[metric,'median_change'])
            report.append(dict(mode=mode,metric=metric,n=len(g),signed=np.median(dt),absolute=abs_med,lo=lo,hi=hi,noisy_higher=int((dt>0).sum()),rho=rho,external=external,hitachi=np.median(hit[metric])if metric in hit else None,warning=abs_med>=external or rho<.5))
    a=pd.DataFrame(report)
    a.to_csv(D/'noise_summary.csv',index=False);print(a.round(5).to_string(index=False))
if __name__=='__main__':
    verify_indices()
    d=acquisition()
    df=focus()
    noise(d,df)

