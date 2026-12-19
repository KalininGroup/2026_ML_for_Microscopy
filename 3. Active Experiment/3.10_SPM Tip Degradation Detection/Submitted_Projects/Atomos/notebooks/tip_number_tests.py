"""Quick test of tip numbers T1 (apparent tip radius R = w^2/(4h) from bumps)
and T3-style hole numbers (here also as R; the notes say use plain width for holes).
Usage: python notebooks/tip_number_tests.py scan_train_056 scan_train_027
Prints the median robust z-score after onset+50 (damaged) or after line 200 (clean,
with the 99th percentile of |z|). Uses cache/rows (run tools/dump_rows.py first).
NumPy only. Written for damage_notes.md, section "Tip-number definitions".
"""
import numpy as np, sys
from pathlib import Path
C=Path('cache/rows')
def peak_widths_line(z,P):
    s=np.convolve(z,np.ones(3)/3,'same'); n=s.size
    i=np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    out=[]
    for k in i:
        h=s[k]; L=np.where(s[:k]>h)[0]; R=np.where(s[k+1:]>h)[0]
        l0=L[-1] if L.size else 0; r0=k+1+R[0] if R.size else n-1
        base=max(s[l0:k+1].min(), s[k:r0+1].min()); prom=h-base
        if prom<P: continue
        half=h-prom/2
        lb=np.where(s[:k]<half)[0]; rb=np.where(s[k+1:]<half)[0]
        if not lb.size or not rb.size: continue
        out.append(((k+1+rb[0])-lb[-1])**2/(4*prom))
    return out
def ac2(p):
    g=np.diff(p,axis=1); g=g-g.mean(1,keepdims=True); g/=g.std()+1e-9
    F=np.fft.rfft2(g,s=(2*g.shape[0],2*g.shape[1])); a=np.fft.irfft2(np.abs(F)**2); a/=a[0,0]; return np.fft.fftshift(a)
def peaky(a,pix,N):
    H,W=a.shape; yy,xx=np.mgrid[-H//2:H//2,-W//2:W//2]; r=np.hypot(yy,xx)*pix
    m=(r>=5)&(r<=45)&(np.abs(yy)<N*0.6)
    # local excess: value minus mean of a 9x9 neighbourhood (box filter via cumsum)
    k=4; P=np.pad(a,k,mode='edge'); S=P.cumsum(0).cumsum(1); S=np.pad(S,((1,0),(1,0)))
    box=(S[2*k+1:,2*k+1:]-S[:-2*k-1,2*k+1:]-S[2*k+1:,:-2*k-1]+S[:-2*k-1,:-2*k-1])/(2*k+1)**2
    return float((a-box)[m].max())
for sid in sys.argv[1:]:
    d=np.load(C/f'{sid}.npz'); t=d['trace'].astype(float)
    cls,on,pix=int(d['degradation_class']),int(d['onset_line']),float(d['pixel_size_nm'])
    z=t-np.median(t,1,keepdims=True)
    noise=1.4826*np.median(np.abs(np.diff(z[:97],axis=1)))/np.sqrt(2); P=max(5*noise,0.3)
    W=8 if pix==1 else 4
    lines=list(range(0,97))+list(range(100,1024,3))
    per={y:peak_widths_line(z[y],P) for y in lines}
    perh={y:peak_widths_line(-z[y],P) for y in lines}
    def series(pp):
        ys=[];v=[]
        for y in lines:
            if y<W: continue
            pool=[w for yy in lines if y-W<yy<=y for w in pp[yy]]
            if len(pool)>=3: ys.append(y); v.append(np.percentile(pool,10))
        return np.array(ys),np.array(v,float)
    out=[]
    for pp in (per,perh):
        ys,v=series(pp)
        b=v[ys<97]
        if b.size<10: out.append('   n/a'); continue
        med=np.median(b); mad=1.4826*np.median(np.abs(b-med)); mad=max(mad,0.05*med+1e-3)
        zz=(v-med)/mad
        sel=ys>=on+50 if on>=0 else ys>=200
        out.append(f"{np.median(zz[sel]):6.1f}" + (f" (p99|z| {np.percentile(np.abs(zz[sel]),99):4.1f})" if on<0 else ""))
    N=int(np.clip(round(48/pix),12,64)); y1=(on+N+10) if on>=0 else 600
    g0=g1=g2=0.0
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} P{P:.2f} | T1 radius z {out[0]} | hole radius z {out[1]}",flush=True)
