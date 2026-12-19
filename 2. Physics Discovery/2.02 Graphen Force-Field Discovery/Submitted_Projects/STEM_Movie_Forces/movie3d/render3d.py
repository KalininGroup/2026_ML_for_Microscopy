"""3-D movie of the STEM series: left = HAADF frame, right = the same atoms lifted to 3-D (x, y measured, z from the model),
seen obliquely; bonds and atoms coloured by height, Si orange."""
import numpy as np, json, sys, os, subprocess
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.spatial import cKDTree
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
src=sys.argv[1]; tag=sys.argv[2] if len(sys.argv)>2 else 'MACE-MP-0'
D=json.load(open(src)); acc=D['acc']; FR=json.load(open('../lift/frames.json'))
E=np.load('../3DStack13-1-exp.npy')[...,0]; a_px=json.load(open('../scale.json'))['cc_px']
L=np.load('../coords_corrected.npy',allow_pickle=True)[()]; keys=sorted(L)
os.makedirs('frames',exist_ok=True)
TILT=np.radians(55); ZEXAG=3.0
cmap=plt.get_cmap('coolwarm'); norm=plt.Normalize(-1.0,1.0)
for n,fr in enumerate(FR):
    if fr['key'] not in D['frames']: continue
    r=D['frames'][fr['key']]; xy=np.array(fr['xy'])*acc; z=np.array(r['z']); si=np.array(r['si'],int)
    t=cKDTree(xy); pr=t.query_pairs(1.25*acc,output_type='ndarray')
    deg=np.bincount(pr.ravel(),minlength=len(xy)); good=deg>=2; good[si]=True          # hide scattered points inside holes / under contamination
    pr=pr[good[pr[:,0]]&good[pr[:,1]]]
    U=xy[:,1]; V=-xy[:,0]                      # image orientation: column to the right, row downward
    X=U; Y=V*np.cos(TILT)+z*ZEXAG*np.sin(TILT); depth=-V*np.sin(TILT)
    fig=plt.figure(figsize=(19,8.6),facecolor='black'); a0=fig.add_axes([0.01,0.06,0.36,0.82]); a1=fig.add_axes([0.38,0.06,0.61,0.82])
    a0.imshow(E[n],cmap='gray'); a0.set_xticks([]); a0.set_yticks([]); a0.set_xlabel('HAADF-STEM (input)',color='w')
    seg=np.stack([np.c_[X[pr[:,0]],Y[pr[:,0]]],np.c_[X[pr[:,1]],Y[pr[:,1]]]],1); zz=(z[pr[:,0]]+z[pr[:,1]])/2
    order=np.argsort(-((depth[pr[:,0]]+depth[pr[:,1]])/2))
    a1.add_collection(LineCollection(seg[order],colors=cmap(norm(zz[order])),linewidths=1.4,zorder=1))
    c=good.copy(); c[si]=False
    a1.scatter(X[c],Y[c],s=6,c=cmap(norm(z[c])),zorder=2)
    a1.scatter(X[si],Y[si],s=70,c='#ff7f0e',edgecolors='k',linewidths=0.8,zorder=3)
    a1.set_aspect('equal'); a1.set_xlim(X.min()-3,X.max()+3); a1.set_ylim(Y.min()-3,Y.max()+6); a1.axis('off')
    a1.set_title(f'Same atoms in 3-D: x, y measured, height from {tag} (×{ZEXAG:.0f})',fontsize=20,color='w')
    fig.text(0.5,0.955,f'Si-doped graphene under the 100 kV beam   frame {n+1} / 50   (t = {n*33.5/60:.1f} min)',ha='center',fontsize=22,color='w')
    fig.text(0.5,0.02,'colour = height (blue below, white flat, red above), orange = Si.  Heights are inferred, not measured; the long ripples partly come from noise in the measured positions.',ha='center',fontsize=14,color='0.75')
    fig.savefig(f'frames/f{n:03d}.png',dpi=100,facecolor='black'); plt.close()
subprocess.run('ffmpeg -y -loglevel error -framerate 3 -i frames/f%03d.png -vf "tpad=stop_mode=clone:stop_duration=2,scale=1900:-2,format=yuv420p" -c:v libx264 -preset veryfast -crf 20 -movflags +faststart g22_stem_3d.mp4',shell=True,check=True)
print('done')
