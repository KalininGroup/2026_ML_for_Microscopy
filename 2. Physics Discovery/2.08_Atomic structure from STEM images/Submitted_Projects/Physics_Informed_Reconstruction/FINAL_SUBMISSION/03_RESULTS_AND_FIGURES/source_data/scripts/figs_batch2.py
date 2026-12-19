"""Figures 1, 2, 3, 5, 6, 12 (Training / internal Validation data and the organisers' simulator only; no test truth)."""
import os
os.environ['OMP_NUM_THREADS']='1'
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
from style import *
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
T=ROOT.parents[2];RT=T/'Final_Competition_Frozen/runtime';H=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits'
sys.path[:0]=[str(RT/'00_baseline'),str(T/'Final_Competition_Frozen/deps')]
_o=os.getcwd();os.chdir(RT/'00_baseline')
from forward_model_jarvis import render_A
from source.jarvis_core import gaussian,lorentzian2
os.chdir(_o)
sys.path.insert(0,str(T/'Independent_Test_Evaluation/Post_Test_Failure_Analysis/src'))
import analyze as A
from PIL import Image
TR={};
for l in open(H/'structures/train.jsonl'):
    r=json.loads(l)['raw'];TR[r['sid']]=r
ZE={v:k for k,v in A.C.Z.items()}
EL_COL={'Mo':C['violet'],'S':C['yellow'],'Se':C['orange'],'Cu':C['red'],'Br':C['magenta'],'Ca':C['aqua'],'Ti':C['blue'],'N':C['green'],'F':C['aqua']}
def ecol(e):return EL_COL.get(e,NEUTRAL)
def cart(r):L=np.array(r['L_A']);f=np.array(r['frac']);return f@L,L
def topview(ax,r,n=3,s=60,label=True):
    X,L=cart(r);el=[ZE[z] for z in r['Z']]
    for i in range(n):
        for j in range(n):
            P=X[:,:2]+i*L[0,:2]+j*L[1,:2];order=np.argsort(X[:,2])
            ax.scatter(P[order,0],P[order,1],c=[ecol(el[k]) for k in order],s=s,edgecolors='white',linewidths=0.8,zorder=3)
    p=np.array([[0,0],L[0,:2],L[0,:2]+L[1,:2],L[1,:2],[0,0]]);ax.plot(p[:,0],p[:,1],color=TXT,lw=1)
    ax.set_aspect('equal');ax.set_xlabel('x (Å)');ax.set_ylabel('y (Å)');ax.grid(False)
def sideview(ax,r,axis=0,s=70):
    X,L=cart(r);el=[ZE[z] for z in r['Z']];z=X[:,2]-X[:,2].mean()
    for i in range(3):
        P=X[:,axis]+i*np.linalg.norm(L[axis,:2]);ax.scatter(P,z,c=[ecol(e) for e in el],s=s,edgecolors='white',linewidths=0.8,zorder=3)
    ax.set_aspect('equal');ax.set_xlabel(('x','y')[axis]+' (Å)');ax.set_ylabel('z (Å, centred)');ax.grid(False)
def legend(ax,els):
    from matplotlib.lines import Line2D
    ax.legend([Line2D([],[],marker='o',ls='',markerfacecolor=ecol(e),markeredgecolor='white',markersize=8) for e in els],els,loc='upper right',fontsize=8)
# ---------------- Figure 1: scientific problem ----------------
r=TR[0];im=np.asarray(Image.open(H/'images/0.png'),float)
f=plt.figure(figsize=(12,3.8));g=f.add_gridspec(1,4,width_ratios=[1,0.55,1,1])
a=f.add_subplot(g[0]);a.imshow(im,cmap='gray');a.axis('off');a.set_title('Input 1: simulated STEM image\n256 × 256 px (~0.05 Å/px), projection along [001]')
a=f.add_subplot(g[1]);a.axis('off')
a.text(0.5,0.62,'Input 2: question text',ha='center',fontsize=9,color=TXT2)
a.text(0.5,0.50,'"The chemical formula\nis MoSeS."',ha='center',va='top',fontsize=10)
a.annotate('',xy=(1.05,0.3),xytext=(0.1,0.3),xycoords='axes fraction',arrowprops=dict(arrowstyle='-|>',color=TXT,lw=1.5))
a.text(0.55,0.18,'inverse problem',ha='center',fontsize=9,color=TXT2)
a=f.add_subplot(g[2]);topview(a,r);a.set_title('Output: full periodic crystal (top view)');legend(a,['Mo','S','Se'])
a=f.add_subplot(g[3]);sideview(a,r);a.set_title('Output: out-of-plane structure (side view)')
L=np.array(r['L_A']);a.text(0.02,-0.42,f"a = b = {np.linalg.norm(L[0]):.2f} Å, c = {L[2,2]:.2f} Å, γ = 120°; Mo, S, Se fractional xyz\n"
       '(S and Se share one projected column: their heights are invisible in the image)',transform=a.transAxes,fontsize=8,color=TXT2,va='top')
f.tight_layout();save(f,'Figure_01_scientific_problem','Task 2.8 as an inverse problem. From one simulated STEM image and the reduced formula in the official question text, '
 'reconstruct the full periodic structure: lattice a, b, c and angles, species, atom count and fractional coordinates. Example: Training sample 0 (MoSSe, Janus 1H). '
 'S and Se lie in the same projected column, so their heights cannot be read from the image.',
 ['Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits/images/0.png and structures/train.jsonl (sid 0, Training split)'])
pd.DataFrame(dict(element=[ZE[z] for z in r['Z']],frac_x=np.array(r['frac'])[:,0],frac_y=np.array(r['frac'])[:,1],frac_z=np.array(r['frac'])[:,2])).to_csv(SRC/'Figure_01_training_sample0_structure.csv',index=False)
# ---------------- Figure 2: pipeline ----------------
f,a=plt.subplots(figsize=(15,3.6));a.axis('off');a.set_xlim(0,15);a.set_ylim(0,3.6)
steps=[('STEM image\n+ reduced formula','input','#ffffff'),('Lattice detection\n(FFT / real-space\nperiods, 14 plane groups)','B3','phys'),('Atomic-column\ndetection\n(sub-pixel peaks)','B3','phys'),
 ('Element assignment\n(ΣZ$^{p}$ column weights,\nformula counts)','B3','phys'),('Crystallographic\ncandidates\n(306 templates,\nWyckoff orbits)','B3','phys'),
 ('H3 out-of-plane\n(ExtraTrees: h, v, c)','H3','ml'),('55 physical\nfeatures + forward\nimage check','F55','phys'),('LightGBM 2209\nLambdaRank\non Top-10','LGBM','ml'),('Final structure\n(arg-max)','out','#ffffff')]
w=1.48;gap=0.17
for i,(t,k,c) in enumerate(steps):
    x=0.1+i*(w+gap);fc={'phys':'#e8f1fc','ml':'#fde7dc'}.get(c,c);ec={'phys':C['blue'],'ml':C['orange']}.get(c,TXT2)
    a.add_patch(FancyBboxPatch((x,1.0),w,1.7,boxstyle='round,pad=0.02,rounding_size=0.08',fc=fc,ec=ec,lw=1.2))
    a.text(x+w/2,1.85,t,ha='center',va='center',fontsize=7.2)
    if i<len(steps)-1:a.annotate('',xy=(x+w+gap-0.01,1.85),xytext=(x+w+0.01,1.85),arrowprops=dict(arrowstyle='-|>',color=TXT,lw=1))
a.text(0.1+1*(w+gap),0.62,'B3: physics-guided candidate generation (B3 score = R5 + 0.2·Δbond + 0.1·Δcoordination; Top-10 kept)',fontsize=8,color=C['blue'])
a.text(0.1+5*(w+gap),3.05,'learned components (orange)',fontsize=8,color=C['orange'])
a.text(0.1,0.25,'Final frozen model = B3 Top-10 → H3 heights → LightGBM 2209 pick. F2, ML2/ML400/ML800, GNN and Phase VIII variants were studied but are NOT part of it.',fontsize=8,color=TXT2)
save(f,'Figure_02_pipeline','The PhysSTEM-Recon pipeline as frozen for the competition. Blue: physics and crystallography (lattice periods, column detection, '
 'scattering-weight element assignment under the formula constraint, template/Wyckoff candidates, forward-image consistency features). Orange: learned components '
 '(H3 ExtraTrees for thickness h, vacuum v and c; the LightGBM 2209 LambdaRank picker over 55 features on the B3 Top-10).',
 ['Final_Competition_Frozen/inference/infer_2209.py','_facts/B3_H3_F2_facts.md','_facts/constraints_inventory.md'])
# ---------------- Figure 3: forward STEM physics ----------------
r=TR[0];X,L=cart(r);el=[ZE[z] for z in r['Z']]
img=render_A(dict(L=r['L_A'],Z=r['Z'],xyz=r['frac']))
f=plt.figure(figsize=(13,3.7));g=f.add_gridspec(1,4)
a=f.add_subplot(g[0]);sideview(a,r);a.set_title('(a) structure (side view)');legend(a,['Mo','S','Se'])
a=f.add_subplot(g[1]);cols=[('Mo',42**1.7),('S + Se\n(one column)',16**1.7+34**1.7)]
b=a.bar([c[0] for c in cols],[c[1] for c in cols],color=C['blue'],width=0.55)
for bb,(n,v) in zip(b,cols):a.annotate(f'{v:.0f}',(bb.get_x()+bb.get_width()/2,v),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8)
a.set_ylabel('column weight Σ Z$^{1.7}$ (arb.)');a.set_title('(b) projected column weights');a.set_ylim(0,700)
a=f.add_subplot(g[2]);x=np.linspace(0,2.0,400);k=(gaussian(x,0.5)+0.5*lorentzian2(x,0.5));k=k/k.max()
a.plot(x,gaussian(x,0.5)/1,color=C['blue'],lw=2,label='Gaussian, σ = 0.5 Å');a.plot(x,0.5*lorentzian2(x,0.5),color=C['orange'],lw=2,label='0.5 × Lorentzian, γ = 0.5 Å')
a.plot(x,k,color=TXT,lw=2,ls='--',label='probe kernel (normalised)');a.set_xlabel('radius r (Å)');a.set_ylabel('intensity (normalised)');a.legend(fontsize=7);a.set_title('(c) probe profile (cut at 4γ = 2 Å)')
a=f.add_subplot(g[3]);a.imshow(img,cmap='gray');a.axis('off');a.set_title('(d) simulated image (organisers\' STEMConv)')
f.tight_layout()
save(f,'Figure_03_forward_physics','Forward model as implemented in the organisers\' simulator (JARVIS STEMConv.simulate_surface, render_A defaults: p = 1.7, σ = 0.5 Å, '
 'γ = 0.5 Å, Lorentzian ratio 0.5, 0.05 Å/px). I(r) = Re IFFT[FFT(Σ_e Z_e^p D_e) · FFT(K)], with D_e the bilinear deposit of element e. Only x, y enter (∂I/∂z = 0). '
 'Because of duplicate-index assignment, same-element atoms in one column are counted once, whereas different elements add (verified: 3 stacked Mo give the same image as 1 Mo; '
 'Mo+S = Mo + S). The idealised additive column model ΣZ^p used in panel (b) is the physics approximation, not the exact simulator behaviour for same-element stacks. '
 'Our calibration on Training/Validation cells (p ≈ 1.7–1.8 nearly indistinguishable, 0.050 Å/px) is in forward_STEM_physics.md.',
 ['Final_Competition_Frozen/runtime/00_baseline/source/jarvis_core.py:195-312','forward_model_jarvis.py','_facts/forward_physics_and_inversion_facts.md','Training sample 0'])
pd.DataFrame(dict(r_A=x,gaussian=gaussian(x,0.5),lorentzian_x0p5=0.5*lorentzian2(x,0.5),kernel_norm=k)).to_csv(SRC/'Figure_03_probe_profile.csv',index=False)
# ---------------- Figure 12: projection non-uniqueness (controlled synthetic, Training structure) ----------------
r=TR[0];base=dict(L=r['L_A'],Z=r['Z'],xyz=r['frac'])
f0=np.array(r['frac']);thick=f0.copy();zc=f0[:,2].mean();thick[:,2]=zc+(f0[:,2]-zc)*1.40
swap=f0.copy();swap[0,2]=f0[0,2]+1.0/np.array(r['L_A'])[2,2]   # move Mo 1.0 A along z (off the mid-plane)
var=[('A: Training structure (MoSSe)',f0,r['Z']),('B: thickness ×1.40',thick,r['Z']),('C: Mo shifted +1.0 Å along z',swap,r['Z'])]
ims=[render_A(dict(L=r['L_A'],Z=z,xyz=fr.tolist())) for _,fr,z in var]
q=dict(frac=r['frac'],L_A=r['L_A'],Z=r['Z'],elements=[ZE[z] for z in r['Z']])
rm=[]
for _,fr,z in var:
    c=dict(lattice=r['L_A'],frac=fr.tolist(),elements=[ZE[v] for v in z]);rm.append(A.cart_label(c,q)['rms'])
f,ax=plt.subplots(2,3,figsize=(11,6.6))
for i,((t,fr,z),im_) in enumerate(zip(var,ims)):
    rr=dict(r,frac=fr.tolist(),Z=z);sideview(ax[0,i],rr);ax[0,i].set_title(t+f'\nCartesian RMSD to A = {rm[i]:.3f} Å')
    ax[1,i].imshow(im_[:128,:128],cmap='gray');ax[1,i].axis('off');ax[1,i].set_title(f'simulated image; max |I − I_A| = {np.abs(im_-ims[0]).max():.1e}')
legend(ax[0,0],['Mo','S','Se']);f.tight_layout()
save(f,'Figure_12_projection_nonuniqueness','Controlled synthetic test on a Training structure (sample 0, MoSSe). Three structures with different 3D geometry '
 '(B: material thickness scaled by 1.40; C: metal layer displaced 1.0 Å out of the mid-plane; Cartesian RMSD to A as shown) give pixel-identical images in the organisers\' simulator, because it uses only projected x, y (∂I/∂z = 0 exactly). '
 'This is a strict non-identifiability of the simulator, not a statement about real STEM (where probe channelling and depth of focus can carry z information).',
 ['Training sample 0 (structures/train.jsonl)','Final_Competition_Frozen/runtime/00_baseline/forward_model_jarvis.py render_A','cartesian.py score()'])
pd.DataFrame(dict(variant=[v[0] for v in var],cartesian_rmsd_to_A=rm,max_abs_image_diff=[float(np.abs(i-ims[0]).max()) for i in ims])).to_csv(SRC/'Figure_12_projection_nonuniqueness.csv',index=False)
# ---------------- Figure 5: constraints on a Training structure ----------------
r=TR[1];X,L=cart(r);el=[ZE[z] for z in r['Z']]
f,ax=plt.subplots(1,3,figsize=(13,4.2))
topview(ax[0],r,n=2,s=70);ax[0].set_title('(a) periodicity + lattice (2×2 cells)\na = b = 4.51 Å, γ = 90°');legend(ax[0],sorted(set(el),key=lambda e:A.C.Z[e]))
sg,roles=A.sym(A.tstruct(dict(L_A=r['L_A'],elements=el,frac=r['frac'])))
sideview(ax[1],r);z=X[:,2]-X[:,2].mean();h=np.ptp(z);c=L[2,2]
ax[1].set_title(f'(b) layer order + element roles\nspace group {sg}; Wyckoff roles {", ".join(e+":"+w for e,w in roles)}',fontsize=8.5)
ax[1].annotate('',xy=(14.6,z.max()),xytext=(14.6,z.min()),arrowprops=dict(arrowstyle='<->',color=TXT));ax[1].text(14.8,0,f'h = {h:.2f} Å',rotation=90,ha='left',va='center',fontsize=8);ax[1].set_xlim(-0.8,15.6)
ax[1].text(0.0,-0.40,f'c = {c:.2f} Å = h + vacuum v ({c-h:.2f} Å)',transform=ax[1].transAxes,fontsize=8,color=TXT2)
from itertools import product
d=[]
for i,j in [(i,j) for i in range(len(el)) for j in range(i+1,len(el))]:
    best=min(np.linalg.norm(X[j]-X[i]+u*L[0]+v*L[1]) for u,v in product([-1,0,1],repeat=2));pr=pd.read_csv(RT/'00_baseline/element_properties_complete.csv').set_index('element')
    d.append((f'{el[i]}–{el[j]}',best,pr.covalent_A[el[i]]+pr.covalent_A[el[j]]))
d=sorted({(a,round(b,3),round(cc,3)) for a,b,cc in d},key=lambda t:t[1])[:6];yy=np.arange(len(d))
ax[2].barh(yy,[t[1] for t in d],color=C['blue'],height=0.35,label='minimum-image distance');ax[2].barh(yy+0.38,[t[2] for t in d],color=C['orange'],height=0.35,label='sum of covalent radii')
ax[2].set_yticks(yy+0.19,[t[0] for t in d]);ax[2].invert_yaxis();ax[2].set_xlabel('distance (Å)');ax[2].legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=2);ax[2].set_title('(c) interatomic distances (periodic, minimum image)')
f.tight_layout()
save(f,'Figure_05_constraints','Physical and crystallographic constraints illustrated on Training sample 1 (Br2Ca2CuS2): (a) lattice periodicity and periodic boundary conditions; '
 '(b) out-of-plane layer order, element roles (spglib Wyckoff letters at symprec 0.1), material thickness h vs vacuum v vs cell length c; (c) minimum-image interatomic distances '
 'compared with sums of covalent radii. Which of these constraints enter the frozen model, and as hard or soft constraints, is listed in physical_constraints.csv.',
 ['Training sample 1 (structures/train.jsonl)','runtime/00_baseline/element_properties_complete.csv','_facts/physical_constraints.csv'])
pd.DataFrame(d,columns=['pair','min_image_distance_A','covalent_radius_sum_A']).to_csv(SRC/'Figure_05_distances.csv',index=False)
# ---------------- Figure 6: candidate generation and ranking (Validation case) ----------------
v=json.load(open(Path(__file__).parent/'val_work/val_110.json'));P=pd.DataFrame(v['pool']);t=P[P.in_top10==1].sort_values('B3_rank')
fi=pd.read_csv(ROOT.parents[1]/'_facts/feature_importance_2209_booster.csv').sort_values('gain_share',ascending=False).head(15)
f,ax=plt.subplots(1,3,figsize=(13,4))
pick=int(t.picker_score.idxmax());cl=[C['orange'] if i==pick else C['blue'] for i in t.index]
ax[0].bar(t.B3_rank.astype(int).astype(str),t.picker_score,color=cl,width=0.65);ax[0].axhline(0,color=TXT2,lw=0.8)
ax[0].set_xlabel('B3 physics rank (Top-10)');ax[0].set_ylabel('LightGBM 2209 score');ax[0].set_title(f'(a) ranking of {len(P)} candidates → Top-10 → pick')
rms=t.rms.fillna(0);xl=t.B3_rank.astype(int).astype(str);ax[1].bar(xl,rms,color=cl,width=0.65)
for xx,rv in zip(xl,t.rms):
    if not np.isfinite(rv):ax[1].text(xx,0.25,'not registered',ha='center',va='bottom',rotation=90,fontsize=7,color=TXT2);ax[1].axhline(0.1,color=TXT,ls='--',lw=1)
ax[1].set_xlabel('B3 physics rank (Top-10)');ax[1].set_ylabel('Cartesian RMSD to truth (Å)');ax[1].set_title('(b) true error of each candidate\n(Validation truth, diagnostic only; dashed = 0.1 Å)')
ax[2].barh(fi.feature,fi.gain_share,color=C['blue'],height=0.6);ax[2].invert_yaxis();ax[2].set_xlabel('share of total split gain');ax[2].set_title('(c) top 15 of 55 features (LightGBM 2209)')
ax[2].tick_params(axis='y',labelsize=7)
f.tight_layout()
save(f,'Figure_06_candidate_ranking',f'Candidate generation and learned ranking on internal Validation sample 110 ({v["formula"]}). B3 produced {len(P)} 3D candidates; the 10 best by the physics score '
 'are scored by LightGBM 2209 from 55 physical/crystallographic features. Here the picker overrides the B3 rank-1 candidate (0.234 Å) and selects B3 rank 2 (0.084 Å, strict hit). '
 'Orange = picked candidate. (c) Gain share of the 15 most important features in the frozen booster (four features are constant in the 2209 training data).',
 ['Phase_X_Final_Submission/_figsrc/val_work/val_110.json (frozen pipeline re-run, bit-identical to the frozen Validation set)','_facts/feature_importance_2209_booster.csv'])
t[['B3_rank','candidate_id','picker_score','rms','fwd_nrmse']].to_csv(SRC/'Figure_06_val110_top10.csv',index=False);fi.to_csv(SRC/'Figure_06_feature_importance_top15.csv',index=False)
print('ok')
