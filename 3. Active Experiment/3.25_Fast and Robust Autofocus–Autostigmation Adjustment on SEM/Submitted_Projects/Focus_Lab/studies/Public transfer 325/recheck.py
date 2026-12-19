"""Independent score implementation. Additional archive and score decomposition are descriptive only.
Repeat the same centre-crop, +/-5 um test in archive 0 and 1 without training or selection.
Record accuracy of each gradient scale to diagnose return-score failures. Do not mix with archive 2.
"""
import os,json,hashlib,io,zipfile
from pathlib import Path
import metadata
import cv2,numpy as np,pandas as pd
from PIL import Image
D=Path(__file__).parent
cv2.setNumThreads(1)
def lock():
    for item in json.loads((D/'prescore.lock').read_text(encoding='utf-8-sig')):
        f=item['file']
        p={'signals.py':Path(os.environ['PACK325'])/'code','features.py':Path(os.environ['KG_UP'])/'sem_fastgym'}.get(f,D)/f
        assert hashlib.sha256(p.read_bytes()).hexdigest().upper()==item['Hash']
def diagnostic(arr):
    # Direct formula for the small eigenvalue, without calling upstream features.
    a=arr.astype('float32')
    def energy(x):
        dx=cv2.Sobel(x,cv2.CV_32F,1,0).astype(float)
        dy=cv2.Sobel(x,cv2.CV_32F,0,1).astype(float)
        u,v,w=np.mean(dx**2),np.mean(dy**2),np.mean(dx*dy)
        return np.log([(u+v-np.hypot(u-v,2*w))/2,u+v])
    search,total=energy(cv2.GaussianBlur(a,(0,0),2))
    ts=[]
    for j in range(4):
        ts.append(energy(a)[1])
        a=cv2.pyrDown(a)
    return np.array([search,np.mean(ts),total,*ts])
def test(i):
    path=Path(os.environ['EX_DATA'])/f'deepfocus_dataset_{i}.zip'
    cols=['search','multiscale','smooth_total','scale1','scale2','scale4','scale8']
    details=[]
    with zipfile.ZipFile(path) as z:
        for path in sorted(f for f in z.namelist() if f.endswith('_summary.csv')):
            s=path.rsplit('/',1)[0]
            series='/'.join(s.split('/')[-2:])
            df=pd.read_csv(z.open(path),float_precision='round_trip')
            q=df[df.fname.str.endswith(('_pert5000.png','_pert-5000.png'))]
            for prefix,g in q.groupby(q.fname.str.replace(r'_pert-?5000.png$','',regex=True)):
                assert len(g)==2 and g.astigmx.nunique()==g.astigmy.nunique()==g.target_wd.nunique()==1
                lo,hi=g.sort_values('wd').itertuples(index=False)
                assert abs(hi.wd-lo.wd-1e-5)<1e-10
                near,far=sorted([lo,hi],key=lambda r:abs(r.wd-r.target_wd))
                def read(r):
                    im=Image.open(io.BytesIO(z.read(s+'/'+r.fname)))
                    assert im.mode=='L'
                    x,y=im.width//2,im.height//2
                    return diagnostic(np.asarray(im.crop((x-194,y-194,x+194,y+194))))
                diff=read(near)-read(far)
                off=str(tuple(float(round(v,5))for v in [1e6*(lo.target_wd-(lo.wd+hi.wd)/2),lo.target_astigx-lo.astigmx,lo.target_astigy-lo.astigmy]))
                details.append(dict(series=series,base=prefix+'_base.png',offset=off,bracket=lo.wd<lo.target_wd<hi.wd,near_plus=near.wd>far.wd,**dict(zip(cols,diff))))
    d=pd.DataFrame(details)
    assert len(d)==[230,170,130][i]
    if i==2:
        t=pd.read_csv(D/'focus_pairs.csv')
        for metric in cols[:2]:
            left=t[(t.metric==metric)&(t.view=='crop')]
            joined=d.merge(left,on=['series','base','offset','bracket'],validate='one_to_one')
            assert len(joined)==130
            assert np.max(abs(joined[metric]-joined['diff']*joined.sign))<2e-6
            assert np.all((joined[metric]>0)==(joined.correct==1))
    d.to_csv(D/f'check_{i}.csv',index=False)
    ok=(np.sign(d[cols])+1)/2
    print(i,len(d),d.offset.nunique(),ok.groupby(d.offset).mean().mean().round(4).to_dict(),flush=True)
    print(ok.groupby([d.series,d.near_plus]).mean().groupby(level=0).mean().mean().round(5).to_dict(),flush=True)
    for k,g in d.groupby('bracket'):
        print(k,len(g),g.offset.nunique(),(g.search>0).sum(),(g.search>0).groupby(g.offset).mean().mean(),flush=True)
def acquisition():
    d=pd.read_csv(D/'acquisition_pairs.csv')
    r=pd.read_csv(D/'noise_summary.csv')
    with metadata.archive()as z:
        lookup=metadata.lookup(z)
        for k,l in [('line',['Noisy','Clean']),('dwell',['low','high'])]:
            vals=[]
            for j in range(1,51):
                noisy,clean=[diagnostic(np.asarray(Image.open(io.BytesIO(z.read(lookup[g,j]))).crop((62,27,450,415)).convert('L'))) for g in l]
                vals.append(noisy-clean)
            for u,metric in enumerate(['search','multiscale']):
                a=d[(d['mode']==k)&(d.metric==metric)].sort_values('field')
                b=r[(r['mode']==k)&(r.metric==metric)].iloc[0]
                x=np.array(vals)[:,u]
                assert max(abs(x-a.delta))<2e-6
                assert abs(np.median(abs(x))-b.absolute)<2e-6
                assert int((x>0).sum())==b.noisy_higher
                print(k,metric,len(x),np.exp(np.median(x)),flush=True)
if __name__=='__main__':
    lock()
    acquisition()
    for i in [2,0,1]:test(i)

