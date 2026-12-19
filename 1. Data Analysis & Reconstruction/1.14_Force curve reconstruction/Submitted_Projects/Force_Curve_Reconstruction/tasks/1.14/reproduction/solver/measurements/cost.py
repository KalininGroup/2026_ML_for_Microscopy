"""Data size, quantisation, calibration size, compression of full curves. DEV Forward, 7-block CV."""
from lib import *
import zlib, lzma, pickle, csv
C=dev("Forward"); F=C*C2N; f=measure(F)
rs=lambda e:(np.nanpercentile(e,84.135)-np.nanpercentile(e,15.865))/2
MK=("peak","adhesion","work","drive_slope")
fo=list(folds()); mods=[Model(F[tr]) for _,tr,_ in fo]
def score(R): q=measure(R); return [100*np.median(rmse(R,F))]+[rs(q[k]-f[k]) for k in MK]
print("A. quantising the kept samples (range fixed from training rows, +-10 %)\npoints method bits: rmse% | scatter vs full "+" ".join(MK)+" | clipped %")
qrows=[]
for n,m in (("gauss-u",15),("gauss-qr",15),("gauss-qr",25)):
    for bits in (16,12,10,8,6,4):
        R=np.zeros_like(F); clip=0
        for (b,tr,te),mo in zip(fo,mods):
            i=positions(mo,n,m); Y=C[te][:,i].astype(float)
            if bits<16:
                lo,hi=C[tr].min(),C[tr].max(); pad=.1*(hi-lo); lo-=pad; hi+=pad; st=(hi-lo)/(2**bits-1)
                q=np.round((Y-lo)/st); clip+=((q<0)|(q>2**bits-1)).sum(); Y=np.clip(q,0,2**bits-1)*st+lo
            else: st=1; assert (Y.astype("<i2")==C[te][:,i]).all()
            R[te]=mo.rec(Y*C2N,i,max(1e-3,(st*C2N)**2/12))
        s=score(R); qrows.append((n,m,bits,*s)); print(f"{m} {n:9s} {bits:2d}: {s[0]:.2f} | "+" ".join(f"{x:.3f}" for x in s[1:])+f" | {100*clip/(K*m):.3f}")
print("\nB. calibration curves needed, 15 points. rows = consecutive rows as far as possible from the test block; spread = random over all training rows (mean of 3 draws)")
lrows=[]; rng=np.random.default_rng(0)
for n in ("gauss-u","gauss-qr"):
    for how in ("rows","spread"):
        for nc in (25,50,100,200,500,1000,2000,4500):
            S=[]
            for rep in range(3 if how=="spread" and nc<4500 else 1):
                R=np.zeros_like(F)
                for (b,tr,te) in fo:
                    if how=="rows": o=tr[np.argsort(-np.abs(tr//100-(b*10+4.5)),kind="stable")][:nc]
                    else: o=rng.choice(tr,nc,replace=False)
                    mo=Model(F[o]); i=positions(mo,n,15); R[te]=mo.rec(F[te][:,i],i,1e-2 if nc<1000 else 1e-3)
                S.append(score(R))
            s=np.mean(S,0); lrows.append((n,how,nc,*s)); print(f"{n:9s} {how:6s} {nc:5d}: rmse {s[0]:.2f} | "+" ".join(f"{x:.3f}" for x in s[1:]))
lin=score(interp(F[:,uniform(15)],uniform(15),"linear")); print("linear 15:",np.round(lin,3))
print("\nC. storing full curves smaller (bytes per curve, 7000 curves; every scheme adds 2 B for the stored baseline value)")
z=lambda a:len(zlib.compress(a.tobytes(),9))/K
def shuf(a): return np.frombuffer(a.astype("<i2").tobytes(),"u1").reshape(-1,2).T.copy()
d=np.diff(C.astype(int),axis=1,prepend=0); d2=np.diff(d,axis=1,prepend=0); crow=[]
def add(n,b,s,measuring): crow.append((n,b+2,*s,measuring)); print(f"{n:46s} {b+2:7.1f} B  rmse {s[0]:.2f} | "+" ".join(f"{x:.3f}" for x in s[1:]))
zero=[0]*5
add("as stored: 2 channels int16",600,zero,150); add("drop the redundant deflection channel",300,zero,150)
add("  + zlib",z(C),zero,150); add("  + difference, byte shuffle, zlib",z(shuf(d)),zero,150); add("  + 2nd difference, shuffle, zlib",z(shuf(d2)),zero,150)
add("  + 2nd difference, shuffle, lzma",len(lzma.compress(shuf(d2).tobytes(),preset=9))/K,zero,150)
for r in (4,6,8,10,15,20,30):
    R=np.zeros_like(F); Q=np.zeros((K,r),"<i2")
    for (b,tr,te),mo in zip(fo,mods):
        st=.1; q=np.round((F[te]-mo.mu)@mo.Phi[:,:r]/st); assert abs(q).max()<32767     # step .1 nN per coefficient, near the noise
        R[te]=mo.mu+q*st@mo.Phi[:,:r].T
    mo=mods[0]; Q=np.round((F-mo.mu)@mo.Phi[:,:r]/.1).astype("<i2")                        # size measured with one basis
    add(f"PCA {r} coefficients, int16 + zlib",z(np.frombuffer(Q.T.copy().tobytes(),"u1").reshape(-1,2).T.copy()),score(R),150)
for n,m in (("gauss-u",8),("gauss-qr",8),("gauss-u",15),("gauss-qr",15),("gauss-u",25),("gauss-qr",25),("gauss-u",38),("gauss-qr",38)):
    R=np.zeros_like(F)
    for (b,tr,te),mo in zip(fo,mods): i=positions(mo,n,m); R[te]=mo.rec(F[te][:,i],i,1e-3)
    s=score(R); i=positions(mods[0],n,m); add(f"keep {m} int16, {n}",2*m,s,m); add(f"keep {m} int16 + zlib, {n}",z(np.frombuffer(C[:,i].T.copy().astype('<i2').tobytes(),"u1").reshape(-1,2).T.copy()),s,m)
print("\nD. break-even, int16, one channel (300 B full). model = (150-m)*m gains + 150 mean, float32, + m position bytes")
for m in (8,15,25,38):
    mod=4*((150-m)*m+150)+m; sv=300-2*m
    print(f"m={m}: model {mod} B; saves {sv} B/curve; break-even without calibration {mod/sv:.0f} curves; with calibration of 200/500/1000/5000 kept at full rate: "+"/".join(f"{nc+mod/sv:.0f}" for nc in (200,500,1000,5000))
      +" | 10,000-curve pass, cal 500: %.0f kB = %.1fx less than 3000 kB; cal 5000: %.1fx"%((500*300+9500*2*m+mod)/1e3,3e6/(500*300+9500*2*m+mod),3e6/(5000*300+5000*2*m+mod)))
pickle.dump((qrows,lrows,crow,lin),open("cost.pkl","wb"))
