import numpy as np, tifffile, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
import sys
# usage: python brass_first_look.py <path to .../data/Brass/>
D=sys.argv[1].rstrip('/')+'/' if len(sys.argv)>1 else __import__('glob').glob('datasets/**/data/Brass/',recursive=True)[0]
r=lambda f: tifffile.imread(D+f).astype(np.float64)
se=r('SEM_BSD_AFM/sem_secondary_electron.tif')
q={k:r(f'SEM_BSD_AFM/bsd_{k}.tif') for k in ['NW','NE','SW','SE']}
bad=np.isnan(q['NW'])
for k in q: q[k]=np.where(bad,np.nanmedian(q[k]),q[k])
S=sum(q.values())
gx=((q['NE']+q['SE'])-(q['NW']+q['SW']))/S
gy=((q['NW']+q['NE'])-(q['SW']+q['SE']))/S
zn=np.load(D+'EDS/eds_Zn_map_on_sem_grid.npy'); cu=np.load(D+'EDS/eds_Cu_map_on_sem_grid.npy')
afm=np.load(D+'SEM_BSD_AFM/afm_height_trace_processed_feature_aligned_to_sem.npy')
valid=np.isfinite(afm)&~bad
af=np.where(valid,afm,np.nanmedian(afm))
sm=lambda a,s=3: ndi.gaussian_filter(a,s)
dax=ndi.sobel(sm(af),1); day=ndi.sobel(sm(af),0)
er=ndi.binary_erosion(valid,iterations=8)
def cc(a,b,m=er):
    a=a[m]; b=b[m]; return np.corrcoef(a,b)[0,1]
znr=zn/(zn+cu)
print('corr BSD sum vs Zn/(Zn+Cu) (full):', np.corrcoef(sm(S,5).ravel(), znr.ravel())[0,1])
print('corr SE vs BSD sum:', np.corrcoef(se.ravel(),S.ravel())[0,1])
for nm,g in [('gx',gx),('gy',gy)]:
    print(nm,'vs dAFM/dx',cc(sm(g),dax),' vs dAFM/dy',cc(sm(g),day))
# shift search: correlate BSD gx with AFM dx inside valid bbox
from numpy.fft import fft2, ifft2
def best_shift(a,b,m,R=60):
    a=(a-a[m].mean())*m; b=(b-b[m].mean())*m
    c=np.real(ifft2(fft2(a)*np.conj(fft2(b))))
    c=np.fft.fftshift(c); cy,cx=np.array(c.shape)//2
    w=c[cy-R:cy+R+1,cx-R:cx+R+1]; iy,ix=np.unravel_index(np.argmax(np.abs(w)),w.shape)
    return iy-R, ix-R, w[iy,ix]/np.sqrt((a**2).sum()*(b**2).sum())
print('shift (dy,dx) maximizing |corr| gx~dAFMdx:', best_shift(sm(gx),dax,er))
print('shift gy~dAFMdy:', best_shift(sm(gy),day,er))

import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
r_comp=np.corrcoef(sm(S,10).ravel(),znr.ravel())[0,1]
def fitR(s):
    rx=np.roll(dax,s,(0,1)); ry=np.roll(day,s,(0,1)); m=np.roll(er,s,(0,1))&er
    A=np.stack([sm(gx)[m],sm(gy)[m],np.ones(m.sum())],1)
    out=[]
    for t in (rx[m],ry[m]):
        c,*_=np.linalg.lstsq(A,t,rcond=None); out.append(np.corrcoef(A@c,t)[0,1])
    return out
R0=fitR((0,0)); R1=fitR((-25,78))
print('R before',R0,'after',R1,'comp',r_comp)
fig=plt.figure(figsize=(20,11))
gs=fig.add_gridspec(2,4,height_ratios=[1,0.9])
px=0.02787  # um per SEM pixel
def show(ax,im,t,cmap='gray'):
    lo,hi=np.nanpercentile(im,[1,99]); ax.imshow(im,cmap=cmap,vmin=lo,vmax=hi); ax.set_title(t,fontsize=22); ax.axis('off')
    ax.plot([60,60+5/px],[940,940],color='w' if cmap=='gray' else 'k',lw=6)
show(fig.add_subplot(gs[0,0]),se,'(a) SE')
show(fig.add_subplot(gs[0,1]),S,'(b) BSD sum')
show(fig.add_subplot(gs[0,2]),znr,'(c) EDS Zn/(Cu+Zn)','viridis')
show(fig.add_subplot(gs[0,3]),gx,'(d) BSD x-difference')
ax=fig.add_subplot(gs[1,0:2])
ax.bar([0,1],[abs(r_comp),0],color='0.4',width=0.5)
ax.set_xticks([0]); ax.set_xticklabels(['BSD sum vs EDS Zn'])
ax.set_xlim(-0.6,0.6); ax.set_ylim(0,1); ax.set_ylabel('|Pearson r|',fontsize=22)
ax.set_title('(e) Phase contrast: BSD vs EDS',fontsize=22)
ax.text(0,abs(r_comp)+0.03,f'{abs(r_comp):.2f}',ha='center',fontsize=22)
ax=fig.add_subplot(gs[1,2:4])
x=np.arange(2); w=0.35
b1=ax.bar(x-w/2,R0,w,color='0.6',label='Provided alignment')
b2=ax.bar(x+w/2,R1,w,color='tab:blue',label='Shift-corrected')
for b,v in zip(list(b1)+list(b2),R0+R1): ax.text(b.get_x()+b.get_width()/2,v+0.02,f'{v:.2f}',ha='center',fontsize=20)
ax.set_xticks(x); ax.set_xticklabels(['AFM slope x','AFM slope y']); ax.set_ylim(0,1.05)
ax.set_ylabel('Fit R (BSD diff. to AFM)',fontsize=22); ax.set_title('(f) BSD slope vs AFM slope',fontsize=22)
ax.legend(loc='upper left',fontsize=18,frameon=False)
plt.tight_layout(); plt.savefig('brass_first_look.png',dpi=110)
