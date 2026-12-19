"""What the real maps look like far from the surface: ringing, background, noise colour. Writes real_stats.npz used by the tester's simulator. Run once, reads only real.npz."""
import numpy as np
from scipy.signal import savgol_filter
R=np.load('real.npz',allow_pickle=True); out={}
for i in range(3):
    g=lambda k:R['%d_%s'%(i,k)]; raw=g('raw0').astype(float)*float(g('nm')); n=raw.shape[1]; fw=g('fw').astype(float)
    F=np.fft.rfft(fw); t612=np.arange(n)*612/n; ph=2*np.pi*np.arange(len(F))[:,None]*t612[None]/612
    f=(F[:,None]*np.exp(1j*ph)).real; f[1:-1]*=2; f=f.sum(0)/612            # free wave at the raw sample times
    x=raw-f; per=float(g('period')); slope=g('slope')
    far=(t612<(125 if i==0 else 150))
    # background (constant + share of the free wave) and damped ringing: search of period and decay
    best=None; t=t612[far]; y=x[:,far]
    def design(p,tau): return np.stack([np.ones_like(t),f[far]/np.ptp(fw),np.exp(-t/tau)*np.cos(2*np.pi*t/p),np.exp(-t/tau)*np.sin(2*np.pi*t/p)],1)
    E=[];G=[(p,tau) for p in per*np.linspace(.85,1.15,25) for tau in (60,120,200,350,600,1500,1e5)]
    C=[]
    for p,tau in G:
        B=design(p,tau); c=y@np.linalg.pinv(B).T; E.append(((y-c@B.T)**2).sum(1)); C.append(c)
    E=np.array(E); j=E.argmin(0); C=np.array(C)[j,np.arange(len(y))]; amp=np.hypot(C[:,2],C[:,3]); P=np.array(G)[j]
    big=amp>np.percentile(amp,60)
    print(i,'period found',np.percentile(P[big,0],[10,50,90]).round(1),'given',round(per,1),' Q=pi*tau/T',np.percentile(np.pi*P[big,1]/P[big,0],[10,25,50,75,90]).round(0),' ring amp at 0',np.percentile(amp,[5,25,50,75,95]).round(2))
    print('  background: const',np.percentile(C[:,0],[5,50,95]).round(2),'share of free wave (nm over its full range)',np.percentile(C[:,1],[5,25,50,75,95]).round(2), 'by stiffness', [np.median(C[slope<np.median(slope),1]).round(2),np.median(C[slope>=np.median(slope),1]).round(2)])
    res=np.stack([y[k]-C[k]@design(*P[k]).T for k in range(len(y))]); sd=res.std(1)
    m=res.shape[1]; ac=np.array([np.mean(np.mean(res[:,:m-l]*res[:,l:],1)/sd**2) for l in range(13)]); 
    print('  residual sd',np.percentile(sd,[5,25,50,75,95]).round(3),'autocorr',ac.round(2), 'n far',m)
    out.update({'%d_sd'%i:sd,'%d_ac'%i:ac,'%d_bg'%i:C[:,:2],'%d_amp'%i:amp,'%d_slope'%i:slope,'%d_period'%i:np.median(P[big,0])})
np.savez('real_stats.npz',**out)
