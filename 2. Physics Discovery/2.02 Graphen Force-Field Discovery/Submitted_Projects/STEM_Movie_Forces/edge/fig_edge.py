import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':19})
M=['MACE','CHGNet','xTB','EA','Tersoff']; lab={'MACE':'MACE-MP-0','CHGNet':'CHGNet','xTB':'GFN2-xTB','EA':'Erhart-Albe 2005','Tersoff':'Tersoff 1989'}
col={'MACE':'#1f77b4','CHGNet':'#ff7f0e','xTB':'#2ca02c','EA':'#b0b0b0','Tersoff':'#606060'}
def ld(p):
    try: return json.load(open(p))
    except: return None
fig,ax=plt.subplots(1,2,figsize=(16,6.2))
# left: geometry
X=np.load('edge/edge_data.npy'); m=(X[:,1]<1.5)&(X[:,2]>1.5); b=X[m][:,:2].mean(1); mu=np.median(b); se=1.2533*b.std()/np.sqrt(len(b)); err=np.hypot(se,0.01*mu)
a=ax[0]; a.axvspan(mu-err,mu+err,color='#d62728',alpha=0.15,lw=0); a.axvline(mu,color='#d62728',lw=2.5)
for y,n in enumerate(M):
    for sfx,fill in [('',True),('_H',False)]:
        d=ld(f'edge/e5_{n}{sfx}.json')
        if not d: continue
        for kind,mk,dy in [('zigzag','o',0.12),('armchair','s',-0.12)]:
            if kind in d and 'mean_ratio' in d[kind]:
                v=d[kind]['mean_ratio']; a.plot(v,y+dy,mk,ms=13,mfc=col[n] if fill else 'white',mec=col[n],mew=2.5)
for y,n in enumerate(M):
    d=ld(f'edge/e9_{n}.json')
    if d and 'geometry' in d.get('edgeSi',{}): a.plot(d['edgeSi']['geometry']['ratio_inplane'],y,'^',ms=15,mfc=col[n],mec='k',mew=1.2)
a.set_yticks(range(len(M))); a.set_yticklabels([lab[n] for n in M]); a.invert_yaxis(); a.set_ylim(len(M)-0.4,-0.6)
a.set_xlabel('edge Si: Si-C / C-C, seen from above'); a.set_xlim(1.08,1.35)
a.text(mu+err+0.004,2.45,f'data {mu:.2f}',color='#d62728',fontsize=16,va='center')
# right: removal-energy gap
x7=json.load(open('edge/e7_xsec.json')); dT=x7['data_dTd_eV']; lo=x7['Td_if_fov_x2']['near_Si']-x7['Td_if_fov_x2']['far']; hi=x7['Td_if_fov_x0.5']['near_Si']-x7['Td_if_fov_x0.5']['far']
a=ax[1]; a.axvspan(lo,hi,color='#d62728',alpha=0.12,lw=0); a.axvline(dT,color='#d62728',lw=2.5); a.axvline(0,color='k',lw=1)
for y,n in enumerate(M):
    for sfx,fill in [('',True),('_H',False)]:
        d=ld(f'edge/e6_{n}{sfx}.json')
        if not d: continue
        for kind,mk,dy in [('zigzag','o',0.12),('armchair','s',-0.12)]:
            if kind in d and 'dE_unrelaxed' in d[kind]:
                a.plot(d[kind]['dE_unrelaxed'],y+dy,mk,ms=13,mfc=col[n] if fill else 'white',mec=col[n],mew=2.5)
for y,n in enumerate(M):
    d=ld(f'edge/e9_{n}.json')
    if not d: continue
    for cfg,mk in [('edgeSi','^'),('innerSi','D')]:
        if 'dE_unrelaxed' in d.get(cfg,{}): a.plot(d[cfg]['dE_unrelaxed'],y,mk,ms=14,mfc=col[n],mec='k',mew=1.2)
K=ld('edge/g22_hole_kicks.json')
if K:
    for c,dy in [('edgeSi',-0.3),('innerSi',0.3)]: a.plot(K[c]['gap_eV'],0+dy,'*',ms=26,mfc='#1f77b4',mec='k',mew=1.5,zorder=6)
a.set_yticks(range(len(M))); a.set_yticklabels([]); a.set_ylim(len(M)-0.4,-0.6)
a.set_xlabel('edge C next to Si vs far from Si:\nremoval energy or threshold difference (eV)'); a.set_xlim(-4.8,0.8)
a.text(dT-0.12,3.68,f'data −{abs(dT):.1f} eV\n(1.55× loss)',color='#d62728',fontsize=17,va='center',ha='right')
h=[Line2D([],[],marker='o',ls='',ms=12,mfc='k',mec='k',label='zigzag edge'),Line2D([],[],marker='s',ls='',ms=12,mfc='k',mec='k',label='armchair edge'),Line2D([],[],marker='^',ls='',ms=13,mfc='0.6',mec='k',label='0.9 nm hole, Si on edge'),Line2D([],[],marker='D',ls='',ms=11,mfc='0.6',mec='k',label='hole, Si one row in'),Line2D([],[],marker='*',ls='',ms=20,mfc='#1f77b4',mec='k',label='MACE beam-kick MD at the hole (threshold gap)'),
   Patch(facecolor='0.45',edgecolor='0.45',label='filled: bare edge'),Patch(facecolor='white',edgecolor='0.2',lw=2.5,label='open: H-terminated edge'),
   Line2D([],[],color='#d62728',lw=2.5,label='STEM data (band: error / field 4-16 nm)')]
fig.legend(handles=h,loc='lower center',ncol=4,frameon=False,fontsize=15,bbox_to_anchor=(0.5,-0.06),handletextpad=0.3,columnspacing=1.2)
fig.tight_layout(rect=(0,0.12,1,1)); fig.savefig('edge/g22_edge.png',dpi=200,bbox_inches='tight')
print(mu,err,dT,lo,hi)
