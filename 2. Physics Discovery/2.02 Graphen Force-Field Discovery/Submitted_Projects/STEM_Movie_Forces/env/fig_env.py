import json, numpy as np, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':19})
ENV=['lattice Si-C3','3-fold Si one row from a hole','Si pair (Si-Si bonded), 3-fold','hole edge, 2-fold']
LAB=['lattice Si–C₃','3-fold Si next to a hole','bonded Si pair','2-fold Si on a hole edge']
M=['MACE','CHGNet','xTB','EA','Tersoff']; NM={'MACE':'MACE-MP-0','CHGNet':'CHGNet','xTB':'GFN2-xTB','EA':'Erhart-Albe 2005','Tersoff':'Tersoff 1989'}
col={'MACE':'#1f77b4','CHGNet':'#ff7f0e','xTB':'#2ca02c','EA':'#b0b0b0','Tersoff':'#606060'}; mk={'MACE':'o','CHGNet':'s','xTB':'^','EA':'D','Tersoff':'v'}
D=json.load(open('env/data_env.json')); e8=json.load(open('edge/e8_dist_hole_MINC6.json'))['edge 0-2 bonds']
data={ENV[0]:(D['lattice Si-C3']['SiC_over_CC'],D['lattice Si-C3']['sem']),ENV[1]:(e8['SiC_ratio'],e8['sem']),
      ENV[2]:(D['Si pair (Si-Si bonded), 3-fold']['SiC_over_CC'],D['Si pair (Si-Si bonded), 3-fold']['sem']),ENV[3]:(D['hole edge, 2-fold']['SiC_over_CC'],D['hole edge, 2-fold']['sem'])}
R={m:json.load(open(f'env/env_{m}.json')) for m in M if os.path.exists(f'env/env_{m}.json')}
fig,ax=plt.subplots(1,3,figsize=(21,7.4),gridspec_kw=dict(width_ratios=[1.3,1,1]))
for y,e in enumerate(ENV):
    mu,se=data[e]; err=np.hypot(se,0.01*mu); ax[0].plot([mu-err,mu+err],[y,y],color='#d62728',lw=14,alpha=0.25,solid_capstyle='butt'); ax[0].plot(mu,y,'|',color='#d62728',ms=34,mew=4)
    for k,m in enumerate(R):
        r=R[m].get(e,{}); dy=(k-2)*0.12
        if 'SiC_over_CC' in r: ax[0].plot(r['SiC_over_CC'],y+dy,mk[m],ms=13,mfc=col[m],mec='k')
        L=r.get('law_SiC',{})
        if 'r0_A' in L: ax[1].plot(L['r0_A'],y+dy,mk[m],ms=13,mfc=col[m],mec='k'); ax[2].plot(L['k_eV_A2'],y+dy,mk[m],ms=13,mfc=col[m],mec='k')
RH={m:json.load(open(f'env/envH_{m}.json')) for m in M if os.path.exists(f'env/envH_{m}.json')}
for y,e in enumerate(ENV):
    for k,m in enumerate(R):
        r=RH.get(m,{}).get(e,{}); dy=(k-2)*0.12
        if 'SiC_over_CC' in r: ax[0].plot(r['SiC_over_CC'],y+dy,mk[m],ms=13,mfc='white',mec=col[m],mew=2.5)
        L=r.get('law_SiC',{})
        if 'r0_A' in L: ax[1].plot(L['r0_A'],y+dy,mk[m],ms=13,mfc='white',mec=col[m],mew=2.5); ax[2].plot(L['k_eV_A2'],y+dy,mk[m],ms=13,mfc='white',mec=col[m],mew=2.5)
for a in ax: a.set_ylim(len(ENV)-0.5,-0.5); a.set_yticks(range(len(ENV)))
ax[0].set_yticklabels(LAB); ax[1].set_yticklabels([]); ax[2].set_yticklabels([])
ax[0].set_xlabel('Si–C / C–C, seen from above'); ax[1].set_xlabel('Si–C law: r₀ (Å)'); ax[2].set_xlabel('Si–C law: stiffness k (eV/Å²)')
h=[Line2D([],[],marker=mk[m],ls='',ms=13,mfc=col[m],mec='k',label=NM[m]) for m in R]+[Line2D([],[],color='#d62728',lw=10,alpha=0.4,label='STEM data (±error)')]+([Line2D([],[],marker='o',ls='',ms=13,mfc='white',mec='k',mew=2.5,label='open: hole edges with H')] if RH else [])
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,fontsize=17,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.13,1,1)); fig.savefig('env/g22_env_law.png',dpi=150,bbox_inches='tight'); print('ok',list(R))
