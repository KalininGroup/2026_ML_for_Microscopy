# Inspect before running. Requires the public kit. Run from repository root.
from pathlib import Path
import sys, os
import numpy as np
import scipy
from scipy import fft, ndimage, optimize, signal, special, stats
sys.path.insert(0,str(Path('data/vendor/TEM-view-hackathon-2026/kit').resolve()))
os.environ.setdefault('TEMVIEW_ROOT',str(Path('data/vendor/TEM-view').resolve()))
import temview_kit
tem=temview_kit.connect()
import numpy as np
from scipy.ndimage import maximum_filter, gaussian_filter
a=5.431; B=0.46; lam=0.025079; K=1/lam; gam=1+200/511.0
base=np.array([[0,0,0],[.5,.5,0],[.5,0,.5],[0,.5,.5]]); pos=np.vstack([base,base+0.25])
def fe(s):
    return sum(x*np.exp(-y*s*s) for x,y in zip([2.1293,2.5333,0.8349,0.3216],[57.7748,16.4756,2.8796,0.3860]))
def U(h):
    h=np.asarray(h,float); s=np.linalg.norm(h)/a/2
    return gam*fe(s)*np.exp(-B*s*s)*np.sum(np.exp(-2j*np.pi*pos@h))/(np.pi*a**3)
names={'111':(1,-1,1),'002':(0,0,2),'220':(2,-2,0),'004':(0,0,4),'222':(2,-2,2)}
def bloch(gmax,ts):
    G=[(h,-h,l) for h in range(-12,13) for l in range(-16,17) if np.hypot(h*np.sqrt(2),l)/a<gmax]
    n=len(G); Ga=np.array(G); M=np.zeros((n,n),complex)
    for i in range(n):
        for j in range(n):
            M[i,j]=-(np.dot(Ga[i],Ga[i])/a**2) if i==j else U(Ga[i]-Ga[j])
    M=(M+M.conj().T)/2; w,C=np.linalg.eigh(M); i0=G.index((0,0,0)); out={}
    for t in ts:
        I=np.abs(C@(np.exp(2j*np.pi*w/(2*K)*t)*C[i0].conj()))**2
        out[t/10]={k:I[G.index(v)] for k,v in names.items()}; out[t/10]['sum']=I.sum()
    return n,out
n1,ref1=bloch(2.0,[200,500,1000]); n2,ref=bloch(2.5,[200,500,1000])
res={}
for t in [20,50,100]:
    tem.set(mode='diff', specimen='si', kV=200, thickness_nm=t, realistic=False, holder='room'); tem.set(zone_axis=[1,1,0])
    acq=tem.acquire(); pat=np.asarray(acq.arrays['pattern'],float); kpx=acq.meta['calibration']['k_per_px_invA']
    r111=(np.sqrt(3)/a)/kpx; yy,xx=np.indices(pat.shape); rc=np.hypot(yy-127.5,xx-127.5)
    sm=gaussian_filter(pat,1); ys,xs=np.nonzero((sm==maximum_filter(sm,size=7))&(np.abs(rc-r111)<5))
    o=np.argsort(-sm[ys,xs])[:4]; P=[]
    for y,x in zip(ys[o],xs[o]):
        w=pat[y-2:y+3,x-2:x+3]; gy,gx=np.mgrid[-2:3,-2:3]; P.append([y+(w*gy).sum()/w.sum(),x+(w*gx).sum()/w.sum()])
    P=np.array(P); c=P.mean(0); V=P-c; ga=V[0]; cs=[np.dot(ga,v)/np.hypot(*ga)/np.hypot(*v) for v in V]
    j=[i for i,cv in enumerate(cs) if abs(abs(cv)-1/3)<0.1][0]; gb=V[j]*(1 if cs[j]>0 else -1)
    def integ(p):
        r=np.hypot(yy-p[0],xx-p[1]); return float((pat[r<=3]-np.median(pat[(r>5)&(r<8)])).sum())
    site={'111':[ga,-ga,gb,-gb],'002':[ga-gb,gb-ga],'220':[ga+gb,-ga-gb],'004':[2*(ga-gb),2*(gb-ga)],'222':[2*ga,-2*ga,2*gb,-2*gb],'offlattice':[0.5*(ga-gb)+0.25*(ga+gb),-0.5*(ga-gb)-0.25*(ga+gb)]}
    I={k:np.mean([integ(c+v) for v in vs if (np.abs(c+v-127.5)<118).all()]) for k,vs in site.items()}
    res[t]=max(I['002'],0)/I['111']
    print('t nm',t,state:=tem.state()['specimen_name'],'| r111 px',round(np.hypot(*ga),2),'expected',round(r111,2),'| sim I/I111',{k:float('%.3g'%(I[k]/I['111'])) for k in I},'| Bloch',{k:float('%.3g'%(ref[float(t)][k]/ref[float(t)]['111'])) for k in names},'| Bloch 002/111 with',n1,'beams',round(ref1[float(t)]['002']/ref1[float(t)]['111'],3),'unitarity',round(ref[float(t)]['sum'],4))
metric=float(np.mean([np.log10((res[t]+1e-6)/(ref[float(t)]['002']/ref[float(t)]['111']+1e-6)) for t in (20,50,100)]))
print('R_sim',res,'metric decades',metric,'tolerance 1')

assert abs(metric) <= 1, metric
