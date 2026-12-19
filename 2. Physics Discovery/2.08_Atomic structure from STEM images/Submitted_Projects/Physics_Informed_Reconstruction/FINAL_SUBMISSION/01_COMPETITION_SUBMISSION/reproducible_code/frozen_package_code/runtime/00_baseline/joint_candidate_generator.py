import json,numpy as np,sys,time,math,pickle,gzip,re,traceback,multiprocessing as mp
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import permutations
from scipy.fft import rfft2,irfft2
from scipy.ndimage import gaussian_filter
from PIL import Image
from template import U,js
from physics import E,features
from solver import search
from scattering_model_v2 import rerank
from geometry import geometry
from imaging import Cell,wrap,norm,rms,kernel,look,X
from blind_solver import reduce2
from complete_structure_generator import complete
from weak_column_matched_filter import residual
from wyckoff_orbit_completion import complete_orbits
from build import fold
N=36;Q=np.indices((N,N)).reshape(2,-1).T/N;sh=np.indices((3,3)).reshape(2,-1).T-1
@lru_cache(None)
def models(f):
 a=pickle.load(open('models/f%d.pkl'%f,'rb'));p=pickle.load(open('models/priors'+('' if f==3 else str(f))+'.pkl','rb'))
 return a,p
def hnf(B):
 for n in range(1,5):
  for d in range(1,n+1):
   if n%d:continue
   for b in range(d):
    H=np.array([[d,0],[b,n//d]]);yield H,reduce2(H@B)
def foldimg(im,L):
 # Pixel fold and calibrated mixed probe on a periodic fractional grid
 v=X@np.linalg.inv(L)*.05;j=(np.rint(v*N).astype(int)%N)@[N,1]
 def hist(a):return np.bincount(j,a,minlength=N*N).reshape(N,N)
 w=hist(None);y=hist(im.ravel())/np.maximum(1,w)
 K=sum(kernel(norm((wrap(Q)+b)@L)) for b in sh).reshape(N,N)
 ss=np.mean((y.ravel()[j]-im.ravel())**2)
 return rfft2(y-y.mean()),rfft2(K),np.mean((y-y.mean())**2),ss
def imagefit(cache,arr):
 # Cross-correlate all simulated templates with the entire folded image, using one translation per crystal.
 F,K,var,ss=cache;n=len(arr);a=np.zeros((n,N,N))
 for i,(x,w) in enumerate(arr):
  v=(x%1)*N;u=v.astype(int);r=v-u
  for j,k in [(0,0),(1,0),(0,1),(1,1)]:np.add.at(a[i],((u[:,0]+j)%N,(u[:,1]+k)%N),w*(1-abs(r[:,0]-j))*(1-abs(r[:,1]-k)))
 D=rfft2(a)*K;D[:,0,0]=0;sim=irfft2(D);den=(sim**2).mean((1,2)).clip(1e-12)
 C=irfft2(F*D.conj())/N**2;idx=C.reshape(n,-1).argmax(1);i=np.arange(n);b,c=idx//N,idx%N;mx=C[i,b,c];delta=[];peak=mx.copy()
 for j,k in [(1,0),(0,1)]:
  l=C[i,(b-j)%N,(c-k)%N];r=C[i,(b+j)%N,(c+k)%N];o=np.clip(.5*(l-r)/(l+r-2*mx-1e-14),-.5,.5);delta.append(o);peak+=.25*(r-l)*o
 return np.sqrt(np.maximum(0,var-peak**2/den)+ss),Q[idx]+np.array(delta).T/N
def templates(store,el,v):
 out=[]
 for t in store['templates']:
  e=t['e']
  if sorted(v)!=e['stoich']:continue
  for perm in permutations(range(len(v))):
   if [v[i] for i in perm]!=e['stoich']:continue
   names=[el[perm[ord(e['role_alternatives'][0][s])-65]] for s in e['names']]
   r=np.mean([E[s][1] for s in names]);Y=np.zeros((e['M'],len(el)),int)
   for a,b in zip(e['overlap'],names):Y[a,el.index(b)]+=1
   w=(Y>0)@np.array([E[i][0] for i in el])**1.8
   out.append((t,names,Y,w,t['area']*(r/t['radius'])**2))
 return out
def center(x,ov):
 p=x[[ov.index(i) for i in range(max(ov)+1)]]
 return p+np.array([wrap(x[np.array(ov)==i]-b).mean(0) for i,b in enumerate(p)])
def shortlist(L,opts,limit):
 if not opts:return [],[]
 G=U@L;area=abs(np.linalg.det(L));grams=G@G.transpose(0,2,1)/area;rows=[];audit=[]
 for j,(t,names,Y,w,aim) in enumerate(opts):
  e=t['e'];err=np.linalg.norm(grams-t['L']@t['L'].T/t['area'],axis=(1,2));idx=err.argmin()
  areaerr=abs(np.log(area/aim));loss=err[idx]*3+areaerr*1.8-.18*np.log(t['n'])
  audit.append([j,err[idx],areaerr,loss]);rows.append((loss,j,err))
 keep=[]
 for _,j,err in sorted(rows)[:limit]:
  # retain different in-plane basis embeddings, identifying inversion-related duplicates only via image score
  for i in np.argsort(err)[:8]:
   if err[i]>err.min()+.035:break
   keep.append((j,U[i],err[i],audit[j][2]))
 return keep,audit
def proto(L,opts,cache,store,j,period):
 keep,audit=shortlist(L,opts,12 if j<10 else 6);out=[]
 if not keep:return out,audit
 def pair(q,U,x):
  t,names,Y,w,aim=opts[q];return center(x,t['e']['overlap'])@U,w
 loss,shift=imagefit(cache,[pair(q,U,opts[q][0]['x']) for q,U,_,_ in keep])
 done=set()
 for h in np.argsort(loss):
  q,A,metric,area=keep[h]
  if q in done:continue
  done.add(q);t,names,Y,w,aim=opts[q];e=t['e'];x=t['x'];err=loss[h];off=shift[h];orig=err
  if len(done)<=3 and t['modes']:
   for step in [.04,.015,.006]:
    trials=[x]+[x+s*step*m for m in t['modes'] for s in (-1,1)]
    errs,offs=imagefit(cache,[pair(q,A,u) for u in trials]);i=errs.argmin();x=trials[i];err=errs[i];off=offs[i]
  u=pair(q,A,x)[0];xy=x@A
  d=complete(t,names,xy,L,store);bias=np.log((len(store['ids'])+1)/(t['n']+.5))
  orbs=[(sorted(set(e['overlap'][i] for i in o['sites'])),int(o['xy']==0)) for o in e['orbits']]
  out.append(dict(kind='C',l=j,opt=q,layer=e['layer'],wp=e['L2'],gp=t['gid'],source=e['sid'],k=e['k'],letters=[o['letter'] for o in e['orbits']],orbits=orbs,sites=[o['sites'] for o in e['orbits']],elements=names,xy=xy%1,shift=off,uv=u%1,Y=Y,w=w/w.max(),rmse=err,pre=orig,period=period,area=area,prior=bias,metric=metric,complexity=e['dxy']+.15*e['N'],chem=0,scatter=0,U=A,**d))
 return out,audit
def backend(el,v,w,u,L,prior):
 z=np.array([E[e][0] for e in el])
 if not 0<len(w)<=12 or sum(w)<=0:return None
 p=rerank(search(v,z,w),z,w)
 if not p:return None
 F=features(v,el,geometry(u,L),p,prior)
 return p[np.argmin(F@np.array([1,.01,.0001,.01,.01,.1]))]
def direct(kind,j,u,w,L,rmse,el,v,prior,store,period,cache):
 s=backend(el,v,w,u,L,prior)
 if s is None:return None
 loss,k,Y=s;wt=(Y>0)@np.array([E[e][0] for e in el])**1.8
 ref=imagefit(cache,[(u,wt)])[0][0];freq=store['km'][tuple(sorted(v)),k]
 return dict(kind=kind,l=j,k=k,uv=u,w=w,Y=Y,period=period,rmse=ref,fit=rmse,chem=0,scatter=loss**.5,prior=np.log((len(store['ids'])+1)/(freq+.5))+2,metric=.15,area=0,bond=1,coord=.6,complexity=2*len(u))
def task(token):
 path=Path('pred/'+token+'.gz')
 if path.exists():return
 st=time.perf_counter();a=json.load(open('inputs/'+token+'.json'));im=np.array(Image.open('inputs/'+token+'.png'),float)
 f=fold(a['q']) if token.startswith('cv') else 3;store,prior=models(f)
 keys=re.findall(r'([A-Z][a-z]?)(\d+)',a['q']);el=[e for e,h in keys];v=[int(h) for e,h in keys]
 opts=templates(store,el,v);rows=a['rows'];lat=[dict(L=np.array(r['L']),H=None) for r in rows]
 # smallest high-periodicity candidate, consistent across all materials
 b=min(range(len(rows)),key=lambda i:rows[i]['fold']+.035*abs(np.linalg.det(lat[i]['L']))+.13*rows[i]['RMSE'])
 Hs=[]
 for H,L in hnf(lat[b]['L']):
  ix=next((i for i,l in enumerate(lat) if np.max(abs(wrap(L@np.linalg.inv(l['L']))))<.025 and abs(abs(np.linalg.det(L)/np.linalg.det(l['L']))-1)<.04),len(lat))
  if ix==len(lat):lat.append(dict(L=L,H=H))
  Hs.append([H,ix])
 C=[];aud=[];caches=[];st1=time.perf_counter()
 for j,l in enumerate(lat):
  L=l['L'];cache=foldimg(im,L);caches.append(cache);period=cache[-1]**.5;l['period']=period
  candidates,audit=proto(L,opts,cache,store,j,period);aud.append(audit);C+=candidates
  if j<len(rows):
   r=rows[j];z=direct('I',j,np.array(r['uv']),np.array(r['weights']),L,r['RMSE'],el,v,prior,store,period,cache)
   if z:C.append(z)
 st2=time.perf_counter()
 # weak branches for original and two best prototype-supported observed periods
 rot=sorted((c for c in C if c['kind']=='C' and c['l']<len(rows)),key=lambda c:c['rmse']+.65*c['prior']+2*c['area']+4*c['metric'])
 z=np.array([E[i][0] for i in el]);ratio=(z.min()/z.max())**1.8
 for j in list(dict.fromkeys([0]+[c['l'] for c in rot]))[:3]:
  L=lat[j]['L'];cell=Cell(im,L);p=np.array(rows[j]['uv']);u,peaks,R,threshold=residual(cell,p,ratio)
  trials=[('A',np.vstack([u]+peaks[:k])) for k in range(1,len(peaks)+1)]
  for h in [c for c in rot if c['l']==j][:2]:
   v0=complete_orbits(u,dict(h,uv=(h['uv']+h['shift'])%1),R,L)
   if len(v0)>len(u):trials.append(('B',v0))
  for kind,uv in trials:
   if len(uv)>12:continue
   x,w,y=cell.fit(uv,2 if kind=='A' else 0);w/=max(w.max(),1e-10)
   r=direct(kind,j,x,w,L,rms(cell.y-y),el,v,prior,store,lat[j]['period'],caches[j])
   if r:r.update(threshold=threshold,added=len(x)-len(u),support=look(R,x[len(u):])>threshold);C.append(r)
 info=dict(token=token,q=a['q'],fold=f,seconds=time.perf_counter()-st,front=a['seconds'],gen=st2-st1,lat=lat,b=b,Hs=Hs,opts=[[t['gid'],t['e']['L2'],t['e']['layer'],names] for t,names,*_ in opts],audit=aud,C=C)
 path.with_suffix('.tmp').write_bytes(gzip.compress(js(info).encode(),compresslevel=2));path.with_suffix('.tmp').rename(path)
 return len(C)
if __name__=='__main__':
 jobs=list(json.load(open('cv.json'))) if 'cv' in sys.argv else [p.stem for p in sorted(Path('inputs').glob('*.json')) if not p.stem.startswith('cv')]
 if 'small' in sys.argv:jobs=jobs[:5]
 with mp.get_context('fork').Pool(6) as p:
  for i,n in enumerate(p.imap_unordered(task,jobs)):
   if i%10==0:print(i,n,flush=True)
