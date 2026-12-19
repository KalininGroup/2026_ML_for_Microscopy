"""Phase IX-F figures (LOCAL ONLY: contain test truth; never uploaded).
One figure per analysed sample, identical layout, units and colour rules:
  (1) observed STEM image  (2) forward sim of prediction  (3) forward sim of truth (organisers' simulator, image frame)
  (4) residual obs - sim(pred)  (5) residual obs - sim(truth)   [both sims shift+gain fitted to obs; z-score units, same limits]
  (6) XY top view  (7) XZ side view  (8) YZ side view  (9) 3D cell   [Angstrom, equal aspect; truth = filled, pred = open]
  (10) displacement map: arrows truth->pred in plane (x5 if max <0.2 A, else x1; stated in panel), colour = |dz| (A)
Registered samples: prediction placed in the truth frame through the frozen scorer's correspondence.
Unregistered: truth and prediction drawn in their own frames, prediction offset along +x (labelled).
Element colours: one fixed global palette (sorted by Z over all analysed samples)."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
A=Path('/Users/Xiaoyu/Documents/Codex/2026-12-15/new-chat-3/ML_Microscopy_Hackathon_3/Task_2.8/Phase_X_Final_Submission/_figsrc/../../Independent_Test_Evaluation/Post_Test_Failure_Analysis');LAB=Path('/Users/Xiaoyu/Documents/Codex/2026-12-15/new-chat-3/ML_Microscopy_Hackathon_3/Task_2.8/Phase_X_Final_Submission/_figsrc/val_work');FIG=Path('/Users/Xiaoyu/Documents/Codex/2026-12-15/new-chat-3/ML_Microscopy_Hackathon_3/Task_2.8/Phase_X_Final_Submission/_figsrc/../FINAL_SUBMISSION/03_RESULTS_AND_FIGURES/figures')
sys.path.insert(0,str(A/'src'))
from analyze import truth_z,pz,zs,C
from scipy.fft import fft2,ifft2
def fit_masked(ref,sim):
    """display only: z-score, FFT shift, gain; pixels wrapped around by the periodic roll are masked (NaN)"""
    A_=zs(ref);B=zs(sim);cc=ifft2(fft2(A_)*np.conj(fft2(B))).real;s=np.unravel_index(cc.argmax(),cc.shape)
    b=np.roll(B,s,axis=(0,1));g=(A_*b).sum()/max((b*b).sum(),1e-12);b=g*b;N=b.shape[0];m=np.zeros_like(b,bool)
    for ax,k in enumerate(s):
        k=int(k);sl=[slice(None)]*2;sl[ax]=slice(0,k) if k<=N//2 else slice(k-N,None);m[tuple(sl)]=True
    b[m]=np.nan;b[:8]=b[-8:]=np.nan;b[:,:8]=b[:,-8:]=np.nan;return b
def h24(i):return hashlib.sha256(i.encode()).hexdigest()[:24]
def palette(recs):
    els=sorted({e for r in recs for e in r['truth']['elements']+r['pick']['elements']},key=lambda e:C.Z[e])
    cm=list(plt.cm.tab20.colors)+list(plt.cm.tab20b.colors);return {e:cm[k%len(cm)] for k,e in enumerate(els)}
def cell2(ax,L2,off=(0,0),**kw):
    p=np.array([[0,0],L2[0],L2[0]+L2[1],L2[1],[0,0]])+off;ax.plot(p[:,0],p[:,1],**kw)
def rep(xy,z,el,L2,n=2):
    out=[];zz=[];ee=[]
    for i in range(n):
        for j in range(n):out.append(xy+i*L2[0]+j*L2[1]);zz.append(z);ee+=list(el)
    return np.vstack(out),np.concatenate(zz),ee
def draw(r,col):
    q=r['truth'];pc=r['pick'];d=r['diag'];T2=np.array(q['L_A'])[:2,:2];tz,_,_=truth_z(q);tz=tz-tz.mean()
    txy=np.array(q['frac'])[:,:2]@T2;tel=q['elements']
    Ls=np.array(pc['lattice'])[:2,:2];pzz,_,_=pz(pc);pxy=np.array(pc['frac'])[:,:2]@Ls;pel=pc['elements']
    reg=r['disp'] is not None
    if reg:
        D=r['disp'];ii=np.array(D['ii']);jj=np.array(D['jj']);R=np.array(D['r']);U=np.array(D['u'])
        axy=txy[ii]-R;az=tz[ii]-U;ael=[pel[k] for k in jj];off=np.zeros(2);PL=T2
    else:
        off=np.array([np.abs(T2[:,0]).sum()*2+3,0]);axy=pxy+off;az=pzz;ael=pel;PL=Ls
    f=plt.figure(figsize=(20,15));gs=f.add_gridspec(3,4)
    img=LAB/(h24(r['id'])+'_img.npz')
    title=f"Internal Validation case ({r['group'].replace('_',' ')}): {r.get('formula','')}  |  pick B3 rank {d['pick_B3_rank']}  |  class: {d['failure_class']} / {d['failure_subclass']}"
    if img.exists():
        z=np.load(img);obs=zs(z['obs']);fp=fit_masked(obs,z['simP']);ft=fit_masked(obs,z['simT'])
        lim=float(np.nanmax(np.abs(np.r_[(obs-fp).ravel(),(obs-ft).ravel()])))
        for k,(a,t,cmap,v) in enumerate([(obs,'(1) observed STEM','gray',None),(fp,'(2) forward sim: prediction','gray',None),
                                         (ft,'(3) forward sim: truth','gray',None),(obs-fp,'(4) residual obs - sim(pred)','RdBu_r',lim)]):
            ax=f.add_subplot(gs[0,k]);ax.imshow(a,cmap=cmap,vmin=-v if v else None,vmax=v);ax.set_title(t);ax.axis('off')
        ax=f.add_subplot(gs[1,0]);ax.imshow(obs-ft,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title('(5) residual obs - sim(truth)');ax.axis('off')
    else:
        ax=f.add_subplot(gs[0,:]);ax.text(.5,.5,'truth image frame unavailable (no candidate lattice registers to truth)',ha='center');ax.axis('off')
    # (6) XY
    ax=f.add_subplot(gs[1,1]);a,_,ea=rep(txy,tz,tel,T2);b,_,eb=rep(axy,az,ael,PL)
    ax.scatter(a[:,0],a[:,1],c=[col[e] for e in ea],s=90,edgecolors='k',linewidths=.4,zorder=2)
    ax.scatter(b[:,0],b[:,1],facecolors='none',edgecolors=[col[e] for e in eb],s=170,linewidths=1.8,zorder=3)
    cell2(ax,T2,color='k',lw=1);cell2(ax,PL,off if not reg else (0,0),color='r' if not reg else 'k',lw=1,ls='--')
    ax.set_aspect('equal');ax.set_xlabel('x (A)');ax.set_ylabel('y (A)');ax.set_title('(6) XY top view (2x2 cells)')
    for k,(i1,i2,lab) in enumerate([(0,'z','(7) XZ side view'),(1,'z','(8) YZ side view')]):
        ax=f.add_subplot(gs[1,2+k])
        ax.scatter(a[:,i1],np.tile(tz,4),c=[col[e] for e in ea],s=90,edgecolors='k',linewidths=.4)
        ax.scatter(b[:,i1],np.tile(az,4),facecolors='none',edgecolors=[col[e] for e in eb],s=170,linewidths=1.8)
        ax.set_aspect('equal');ax.set_xlabel(('x','y')[i1]+' (A)');ax.set_ylabel('z (A, centred)');ax.set_title(lab)
    ax=f.add_subplot(gs[2,0],projection='3d')
    ax.scatter(txy[:,0],txy[:,1],tz,c=[col[e] for e in tel],s=80,edgecolors='k',depthshade=False)
    ax.scatter(axy[:,0],axy[:,1],az,facecolors='none',edgecolors=[col[e] for e in ael],s=160,linewidths=1.8,depthshade=False)
    for L2,o_,cc in [(T2,np.zeros(2),'k'),(PL,off if not reg else np.zeros(2),'r' if not reg else 'k')]:
        p=np.array([[0,0],L2[0],L2[0]+L2[1],L2[1],[0,0]])+o_
        for zz in (tz.min()-1,tz.max()+1):ax.plot(p[:,0],p[:,1],zz,color=cc,lw=.8)
    ax.set_xlabel('x (A)');ax.set_ylabel('y (A)');ax.set_zlabel('z (A)');ax.set_title('(9) 3D cell');ax.set_box_aspect((np.ptp(np.r_[txy[:,0],axy[:,0]])+1,np.ptp(np.r_[txy[:,1],axy[:,1]])+1,np.ptp(np.r_[tz,az])+2))
    ax=f.add_subplot(gs[2,1])
    if reg:
        s=ax.scatter(txy[ii,0],txy[ii,1],c=np.abs(U),cmap='viridis',s=120,edgecolors='k',vmin=0);plt.colorbar(s,ax=ax,label='|dz| (A)')
        fac=5 if np.abs(R).max()<.2 else 1
        ax.quiver(txy[ii,0],txy[ii,1],-R[:,0]*fac,-R[:,1]*fac,angles='xy',scale_units='xy',scale=1,color='r',width=.006)
        cell2(ax,T2,color='k',lw=1);ax.set_aspect('equal');ax.set_title(f'(10) displacement truth->pred (xy x{fac}), colour |dz|')
        ax.set_xlabel('x (A)');ax.set_ylabel('y (A)')
    else:ax.text(.5,.5,'(10) no atom correspondence\n(unregistered)',ha='center',va='center');ax.axis('off')
    ax=f.add_subplot(gs[2,2:]);ax.axis('off')
    fmt=lambda v:'n/a' if v is None or (isinstance(v,float) and np.isnan(v)) else (f'{v:.3f}' if isinstance(v,float) else str(v))
    txt=[f"Cartesian RMSD {fmt(d['rms'])} A (xy {fmt(d['xy'])}, z {fmt(d['dz'])}); registered={d['registered']}",
         f"lattice err a {d['err_a']:.3f}  b {d['err_b']:.3f}  c {d['err_c']:.3f} A, gamma {d['err_gamma']:.2f} deg; area ratio {d['area_ratio']:.2f}",
         f"atoms pred/true {d['n_pred']}/{d['n_true']}; columns pred/true {d['n_columns_pred']}/{d['n_columns_true']}; SG pred/true {d['sg_pred']}/{d['sg_true']}",
         f"layers true {d['layer_seq_true']}\nlayers pred {d['layer_seq_pred']}",
         f"thickness pred/true {d['thickness_pred']:.2f}/{d['thickness_true']:.2f} A; vacuum pred/true {d['vacuum_pred']:.2f}/{d['vacuum_true']:.2f} A",
         f"obs NRMSE pred/truth {fmt(d.get('obs_nrmse_pred'))}/{fmt(d.get('obs_nrmse_truth'))}; sim-sim NRMSE {fmt(d.get('sim_nrmse'))}, SSIM {fmt(d.get('sim_ssim'))}",
         f"projection: {d.get('projection_identifiability','n/a')};  pick mechanisms: {d['pick_mechanisms'] or 'none'}",
         "filled = truth, open = prediction; dashed red cell = prediction (own frame, offset) when unregistered"]
    ax.text(0,1,'\n'.join(txt),va='top',family='monospace',fontsize=10)
    els=sorted(set(tel)|set(pel),key=lambda e:C.Z[e])
    ax.legend([Line2D([],[],marker='o',ls='',color=col[e],markeredgecolor='k',markersize=10) for e in els]+
              [Line2D([],[],marker='o',ls='',markerfacecolor='none',markeredgecolor='gray',markersize=12,markeredgewidth=2)],
              els+['prediction (open)'],loc='lower left',ncol=6,title='elements (fixed global palette)')
    f.suptitle(title,fontsize=13);f.tight_layout();f.savefig(FIG/f"Figure_13_{r['group']}.png",dpi=150);f.savefig(FIG/f"Figure_13_{r['group']}.pdf");plt.close(f)
def main():
    recs=[json.loads(p.read_text()) for p in sorted(LAB.glob('val_*.json'))];recs=[r for r in recs if r.get('status')=='ok']
    col=palette(recs);FIG.mkdir(exist_ok=True)
    for r in recs:draw(r,col)
    print(len(recs),'figures')
if __name__=='__main__':main()
