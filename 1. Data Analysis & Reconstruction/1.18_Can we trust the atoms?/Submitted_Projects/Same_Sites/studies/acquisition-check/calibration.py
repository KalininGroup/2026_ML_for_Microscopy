"""Only diagnostic calibration on already opened frames. No external ground truth."""
import sys
from pathlib import Path
w=Path(__file__).parent
sys.path.insert(0,str(w))
from fit import rows,write,obs,prior,d,size,P
import numpy as np
from scipy.stats import kstest,chi2
o=w/'noise'
p=np.load(o/'estimates.npz')['pred']
f=np.load(o/'fits.npz');ok=f['ok'].all(0);v=f['v'][:,ok]
noise=v.var(0,ddof=1).sum(1)
rms=np.sqrt(noise.mean());pred=np.sqrt(2*np.mean(f['sd'][:,ok]**2))
print('RMS predicted vs observed pm',pred,rms,pred/rms)
print('CV of variances vs iid gaussian',noise.std()/noise.mean(),np.sqrt(2/48))
print('Observed and ideal variance ratio quartiles',np.quantile(noise/noise.mean(),[.1,.5,.9]),chi2.ppf([.1,.5,.9],48)/48)
ref=dict(np.load(prior/'reference.npz'))
for k,g in [('a',[1,3]),('b',[2,4])]:
    z=d(ref['p'+k][ref['i'+k],:2])[ok]*P
    ts=[i for i in range(25) if i%5 in g]
    print('fit of mean vs mean of fits',k,np.quantile(size(z-v[ts].mean(0)),[.5,.9]))
raw=sorted(rows(obs/'paired.csv'),key=lambda r:(int(r['image']),int(r['cell'])))
def col(k):return np.array([float(r[k])for r in raw]).reshape(5,-1)
norm=size(p[:,:,:2]);assert np.allclose(norm,col('amplitude'))
def loss(r,y):return np.maximum(.9*(y-r),.1*(r-y))
def q(v):return np.quantile(v,.9,method='higher')
arms=[];forecasts=[]
for target in ['A','B']:
 y=col(target)
 for name,z in [('learned',p[:,:,7]),('magnitude',norm),('neighbor',p[:,:,4]),('shrink',p[:,:,5]),('distant',p[:,:,6])]:
    for j in range(5):forecasts.append(dict(target=target,method=name,frame=5*j,mae=abs(y[j]-z[j]).mean()))
 for j in range(5):
    train=np.arange(5)!=j
    yt=y[train]
    amp=norm[j]+q(yt-norm[train])
    nominal=p[j,:,8];phys=p[j,:,2]
    phys_adj=phys*q(yt/p[train,:,2])
    rad={'learned_original':nominal,'empirical_flat':np.full(493,q(yt)),'gaussian_flat':np.full(493,np.sqrt(np.mean(yt**2)*np.log(10))),'amplitude_plus':amp,'jacobian':phys,'jacobian_adj':phys_adj,'learned_adj':nominal*q(yt/p[train,:,8]),'permuted_jacobian':np.random.default_rng(4118+j).permutation(phys_adj)}
    for name,r in rad.items():
        covered=(r>=y[j]).sum()
        arms.append(dict(target=target,frame=j*5,method=name,radius=r.mean(),cover=covered/493,worst_cover=covered/501,loss=loss(r,y[j]).mean()))
write(o/'calibration.csv',arms);write(o/'point.csv',forecasts)
for name in rad:
 print(name,[np.round(np.mean([[r[k]for k in ['loss','cover','radius']] for r in arms if r['method']==name and r['target']==t],0),4).tolist()for t in ['A','B']])
for name in sorted(set(r['method'] for r in forecasts)):
 print(name,[round(np.mean([r['mae'] for r in forecasts if r['method']==name and r['target']==t]),4)for t in ['A','B']])
