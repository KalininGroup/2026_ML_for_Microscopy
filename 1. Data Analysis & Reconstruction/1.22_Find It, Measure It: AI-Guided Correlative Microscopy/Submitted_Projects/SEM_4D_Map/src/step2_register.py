import sys, json, numpy as np, tifffile, cv2
from scipy import ndimage as ndi
D=sys.argv[1].rstrip('/')+'/' if len(sys.argv)>1 else __import__('glob').glob('datasets/**/data/Brass/',recursive=True)[0]
PX=0.02787  # um per SEM pixel
r=lambda f: tifffile.imread(D+f).astype(np.float64)
q={k:r(f'SEM_BSD_AFM/bsd_{k}.tif') for k in ['NW','NE','SW','SE']}
bad=np.isnan(q['NW'])
for k in q: q[k]=np.where(bad,np.nanmedian(q[k]),q[k])
S=sum(q.values())
gx=((q['NE']+q['SE'])-(q['NW']+q['SW']))/S
gy=((q['NW']+q['NE'])-(q['SW']+q['SE']))/S
hp=lambda a,s1=2,s2=25: ndi.gaussian_filter(a,s1)-ndi.gaussian_filter(a,s2)   # band-pass: keep scratches/pits
GX,GY=hp(gx),hp(gy)
afm0=np.load(D+'SEM_BSD_AFM/afm_height_trace_processed_feature_aligned_to_sem.npy')
v0=np.isfinite(afm0)&~bad
af0=np.where(v0,afm0,0.0)
H,W=af0.shape

def warp(img,mask,th,sc,ty=0,tx=0):
    M=cv2.getRotationMatrix2D((W/2,H/2),th,sc); M[0,2]+=tx; M[1,2]+=ty
    a=cv2.warpAffine(img.astype(np.float32),M,(W,H),flags=cv2.INTER_LINEAR)
    m=cv2.warpAffine(mask.astype(np.uint8),M,(W,H),flags=cv2.INTER_NEAREST).astype(bool)
    return a.astype(np.float64),m

def slopes(h):
    hs=ndi.gaussian_filter(h,2)
    return np.gradient(hs,axis=1)/PX, np.gradient(hs,axis=0)/PX   # um/um

def fitR(dx,dy,m):
    m=ndi.binary_erosion(m,iterations=30)&~bad
    A=np.stack([GX[m],GY[m],np.ones(m.sum())],1)
    out=[];coef=[]
    for t in (hp(dx)[m],hp(dy)[m]):
        c,*_=np.linalg.lstsq(A,t,rcond=None); out.append(np.corrcoef(A@c,t)[0,1]); coef.append(c[:2])
    return float(np.mean(out)),np.array(coef),out

def best_shift(a,b,m,R=150):
    a=(a-a[m].mean())*m; b=(b-b[m].mean())*m
    c=np.fft.fftshift(np.real(np.fft.ifft2(np.fft.fft2(a)*np.conj(np.fft.fft2(b)))))
    cy,cx=H//2,W//2; w=c[cy-R:cy+R+1,cx-R:cx+R+1]
    iy,ix=np.unravel_index(np.argmax(w),w.shape); return iy-R,ix-R

gmag=np.hypot(GX,GY)
results=[]
for th in np.arange(-3,3.01,0.5):
    for sc in [0.97,0.98,0.99,1.0,1.01,1.02,1.03]:
        a,m=warp(af0,v0,th,sc)
        dx,dy=slopes(a); amag=np.hypot(hp(dx),hp(dy))
        me=ndi.binary_erosion(m,iterations=10)
        sy,sx=best_shift(gmag,amag,me)
        a2,m2=warp(af0,v0,th,sc,sy,sx)
        dx,dy=slopes(a2); R,coef,_=fitR(dx,dy,m2)
        results.append((R,th,sc,sy,sx))
results.sort(reverse=True)
R,th,sc,sy,sx=results[0]
# refine shift locally (+-3 px)
best=(R,sy,sx)
for dyy in range(-3,4):
    for dxx in range(-3,4):
        a2,m2=warp(af0,v0,th,sc,sy+dyy,sx+dxx); dx,dy=slopes(a2); Rr,_,_=fitR(dx,dy,m2)
        if Rr>best[0]: best=(Rr,sy+dyy,sx+dxx)
R,sy,sx=best
a2,m2=warp(af0,v0,th,sc,sy,sx); dx,dy=slopes(a2); R,coef,Rxy=fitR(dx,dy,m2)
R_prov,_,Rxy_prov=fitR(*slopes(af0),v0)
# detector calibration: [dx;dy] = C @ [GX;GY]  -> polar decomposition gives rotation + gains
C=coef; U,s_,Vt=np.linalg.svd(C); Rot=U@Vt; ang=np.degrees(np.arctan2(Rot[1,0],Rot[0,0]))
out=dict(rotation_deg=float(th),scale=float(sc),shift_px_yx=[int(sy),int(sx)],shift_um_yx=[round(sy*PX,3),round(sx*PX,3)],
         fitR_provided=[round(x,3) for x in Rxy_prov],fitR_corrected=[round(x,3) for x in Rxy],
         bsd_to_slope_matrix=np.round(C,4).tolist(),bsd_axis_rotation_deg=round(float(ang),1),bsd_gains=np.round(s_,4).tolist(),
         top5=[(round(float(a),3),float(b),float(c),int(d),int(e)) for a,b,c,d,e in results[:5]])
print(json.dumps(out,indent=1))
json.dump(out,open('registration_result.json','w'),indent=1)
np.save('afm_registered_on_sem.npy',np.where(m2,a2,np.nan))
