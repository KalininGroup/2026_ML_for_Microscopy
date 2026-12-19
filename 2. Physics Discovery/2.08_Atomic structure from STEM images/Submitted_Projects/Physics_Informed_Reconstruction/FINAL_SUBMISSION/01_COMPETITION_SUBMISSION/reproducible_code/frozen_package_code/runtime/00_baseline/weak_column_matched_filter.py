import numpy as np
from scipy.fft import fft2,ifft2
from scipy.ndimage import maximum_filter
from imaging import Q,N,look,wrap,norm,rms
def residual(c,u,ratio):
 # Profile background, strong amplitudes and coordinate shifts before matched filtering.
 u,w,fit=c.fit(u,3);K=c.K-c.K.mean()
 def corr(y):
  f=c.fit(u,y=y)[2];res=y-f
  return ifft2(fft2(res)*fft2(K).conj()).real/(K*K).sum()
 A,B=corr(c.a),corr(c.b);C=corr(c.y);noise=np.median(abs(A-B))/.954
 threshold=max(noise*1.6,min(.04,ratio*.32)*w.max())
 cand=Q[np.flatnonzero((C==maximum_filter(C,5,mode='wrap'))&(C>threshold)&(A>0)&(B>0))]
 cand=[p for p in cand if norm(wrap(p-u)@c.L).min()>.46]
 cand.sort(key=lambda p:-look(C,p[None])[0])
 return u,cand[:3],C,threshold
