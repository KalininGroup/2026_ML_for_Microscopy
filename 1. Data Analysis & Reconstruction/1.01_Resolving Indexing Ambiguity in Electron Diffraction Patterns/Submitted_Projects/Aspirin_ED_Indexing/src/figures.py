"""Figures from results/ only (plus one frame and the peak finder for panel 1a)."""
import sys,os,json,pickle,numpy as np,tifffile; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import peaks,pipeline; from indexer import *
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+'/results'; FG=H+'/figures'; os.makedirs(FG,exist_ok=True)
BL,OR,AQ,GR,TX,T2='#257de0','#f47230','#00b894','#9a9a9a','#191919','#666666'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':T2,'axes.labelcolor':TX,'xtick.color':T2,'ytick.color':T2,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6})
S=json.load(open(R+'/real_summary.json'))
# ---------- Fig 1: ambiguity + calibration
F=pickle.load(open(R+'/index_true.pkl','rb')); FD=pickle.load(open(R+'/index_decoy.pkl','rb')); pipeline.load_cal(R+'/calibration.json'); I=pipeline.get()
best=max([f for f,d in zip(F,FD) if pipeline.usable(f,d)],key=lambda f:f['L'])
d=peaks.find(tifffile.imread(H+'/data/raw/'+best['file']))
fig,ax=plt.subplots(1,2,figsize=(11,5),gridspec_kw=dict(width_ratios=[1,1.15]))
a=ax[0]; a.imshow(np.arcsinh(d['res']/d['sd']),cmap='gray_r',vmin=-.5,vmax=4); a.grid(False); a.set_xticks([]); a.set_yticks([])
for Rm,col,mk,lab in ((best['R'],BL,'o','setting A  (h,k,l)'),(best['R1'],OR,'x','setting B  (l,-k,h)')):
    Hh,q,ex,g,_=I.predict(Rm,0.); p=uncorrect(q[:,:2]@I.lin(best['D']).T+best['cen'],best['c'],pipeline.CAL['P'])+best['c']; k=(p>0).all(1)&(p<511).all(1)
    a.scatter(p[k,0],p[k,1],s=70 if mk=='o' else 25,marker=mk,fc='none' if mk=='o' else col,ec=col if mk=='o' else None,lw=1.2,label=lab)
a.set_xlim(best['c'][0]-170,best['c'][0]+170); a.set_ylim(best['c'][1]+170,best['c'][1]-170)
a.legend(loc='lower left',fontsize=8,framealpha=.9); a.set_title(f"a  Both settings fit the same spots\n(frame {best['file'][:13]}, {best['nm']} matched peaks)",loc='left',fontsize=10)
B=np.load(R+'/distortion_before.npz'); c0,D0=B['c'],B['D']; cA=np.array([f['c'] for f,dd in zip(F,FD) if pipeline.usable(f,dd)]); DA=np.array([f['D'] for f,dd in zip(F,FD) if pipeline.usable(f,dd)])
a=ax[1]; r0=np.hypot(*(c0-256).T); rA=np.hypot(*(cA-256).T)
a.scatter(r0,100*D0[:,0],s=12,c=GR,label=f'nominal calibration (n={len(D0)})'); a.scatter(rA,100*DA[:,0],s=12,c=BL,label=f'after beam-position map (n={len(DA)})')
a.set_xlabel('direct-beam distance from detector centre (px)'); a.set_ylabel('per-frame scale correction (%)'); a.axhline(0,color=T2,lw=.8)
rs=lambda v:1.4826*np.median(np.abs(v-np.median(v)))*100; json.dump(dict(robust_sd_before=rs(D0[:,0]),robust_sd_after=rs(DA[:,0]),n_before=len(D0),n_after=len(DA)),open(R+'/distortion_spread.json','w'))
a.legend(fontsize=8,loc='upper left'); a.set_title(f'b  Frame scale follows beam position; a map narrows it\n(robust spread {rs(D0[:,0]):.2f}% -> {rs(DA[:,0]):.2f}%; a and c differ by 0.30%)',loc='left',fontsize=10)
plt.tight_layout(); plt.savefig(FG+'/fig1_ambiguity_calibration.png',dpi=200); plt.close()
# ---------- Fig 2: plant ladder
L=[json.loads(l) for l in open(R+'/plant_ladder.jsonl')]; lad=[r for r in L if r['tag'].startswith('d')]; x=[r['kw']['dyn'] for r in lad]
fig,ax=plt.subplots(1,2,figsize=(11,4.3),gridspec_kw=dict(width_ratios=[1.4,1]))
a=ax[0]; a.plot(x,[100*r['acc_intensity'] for r in lad],'-o',c=BL,lw=2,ms=8,label='intensity consistency (this work)'); a.plot(x,[100*r['acc_metric_only'] for r in lad],'-o',c=OR,lw=2,ms=8,label='cell metric only, per frame')
a.axhline(50,color=T2,lw=.8,ls='--'); a.text(2.0,51.5,'coin flip',ha='right',color=T2,fontsize=8)
for r in lad: a.annotate(f"n={r['n_right_lattice']}",(r['kw']['dyn'],100*r['acc_intensity']),textcoords='offset points',xytext=(0,8),ha='center',fontsize=7,color=T2)
a.set_ylim(40,102); a.set_xlabel('intensity error, log-normal sigma (dynamical + partiality)'); a.set_ylabel('frames in correct a/c setting (%)'); a.legend(fontsize=8,loc='center left')
a.set_title('a  Planted truth: random molecules, 300 frames, real backgrounds',loc='left',fontsize=10)
a=ax[1]; oth=[r for r in L if not r['tag'].startswith('d')]; nm=[r['tag'] for r in oth]; y=np.arange(len(oth))
a.barh(y,[100*r['acc_intensity'] for r in oth],color=[GR if r['tag']=='null' else BL for r in oth],height=.6)
a.set_yticks(y,[{'lowdose':'low dose','mol2':'molecule 2','mol3':'molecule 3','n60':'only 60 frames','null':'NULL: swap-symmetric'}.get(t,t) for t in nm]); a.axvline(50,color=T2,lw=.8,ls='--'); a.set_xlim(0,100); a.grid(axis='y')
for yy,r in zip(y,oth): a.text(100*r['acc_intensity']+1,yy,f"{100*r['acc_intensity']:.0f}%",va='center',fontsize=8,color=TX)
a.set_xlabel('frames in correct setting (%)'); a.set_title('b  Other plants and the null control',loc='left',fontsize=10)
plt.tight_layout(); plt.savefig(FG+'/fig2_planted_truth.png',dpi=200); plt.close()
# ---------- Fig 3: real data validation
fig,ax=plt.subplots(1,3,figsize=(13,4.2))
a=ax[0]; rs=S['cc_triclinic_random_signs']; v=[S['cc_triclinic_resolved']['twofold_b'][0],S['cc_triclinic_unresolved']['swap_ac'][0],np.mean(rs),S['cc_triclinic_resolved']['swap_ac'][0]]
lab=['true 2-fold b\n(reference)','a/c mates,\nno resolution','a/c mates,\nrandom settings','a/c mates,\nresolved']; a.bar(range(4),v,color=[GR,GR,GR,BL],width=.6)
for i,t in enumerate(v): a.text(i,t+.02,f'{t:.2f}',ha='center',fontsize=9)
a.set_xticks(range(4),lab,fontsize=8); a.set_ylim(0,1.05); a.set_ylabel('CC between merged intensities'); a.grid(axis='x'); a.set_title(f"a  Swap mates (hkl, lkh) decorrelate after resolution\n({S['usable_true']} frames, triclinic merge)",loc='left',fontsize=10)
a=ax[1]; ab,au=S['absence_check'],S['absence_check_unresolved']; k=['h0l_l_odd','h0l_h_odd']; w=.35
a.bar(np.arange(2)-w/2,[au[t]['meanN'] for t in k],w,color=GR,label='no resolution'); a.bar(np.arange(2)+w/2,[ab[t]['meanN'] for t in k],w,color=BL,label='resolved (setting A)')
a.set_xticks(range(2),[f"h0l, l odd\n(n={ab['h0l_l_odd']['n']})",f"h0l, h odd\n(n={ab['h0l_h_odd']['n']})"]); a.axhline(1,color=T2,lw=.8,ls='--'); a.set_ylabel('mean normalised intensity'); a.legend(fontsize=8); a.grid(axis='x')
a.set_title('b  A glide absence emerges (never used as input)',loc='left',fontsize=10)
P=np.load(R+'/ratio_profile.npz'); tot=P['P'].sum(0); tot=tot-tot.max(); a=ax[2]; a.plot(100*P['e'],tot,'-o',c=BL,ms=4,lw=2); a.axvline(30*.01*1,color=OR,ls='--',lw=1); a.axvline(-.3,color=OR,ls='--',lw=1)
a.text(.34,tot.min()*.92,'A matches\ngiven cell',color=OR,fontsize=8); a.text(-.34,tot.min()*.92,'B matches\ngiven cell',color=OR,fontsize=8,ha='right')
a.set_xlabel('(a - c)/mean in setting A (%)'); a.set_ylabel('summed log-likelihood (max = 0)'); a.set_title(f"c  The metric cannot fix the global label\n({P['P'].shape[0]} frames pooled)",loc='left',fontsize=10)
plt.tight_layout(); plt.savefig(FG+'/fig3_real_validation.png',dpi=200); plt.close(); print('ok')
