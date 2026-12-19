import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Sans','font.size':26,'axes.linewidth':1.5})
OR='#e8730c'; BL='#2f5fa8'; GR='#8a8f98'; GN='#1a7f5a'; O='/home/claude/g122fig/'
def save(n):
    plt.savefig(O+n,dpi=130,facecolor='white',bbox_inches='tight'); plt.close(); Image.open(O+n).convert('RGB').save(O+n)
# time per measurement
fig,a=plt.subplots(figsize=(10,4.6))
lab=['EDS map (brass)','FIRE stiffness map','AFM height map','SEM image']; v=[67.5,33,11.5,0]; err=[0,0,3.5,0]
y=np.arange(4)[::-1]; a.barh(y,v,color=[GR,GR,GR,BL],height=0.6)
for yi,vi,t in zip(y,v,['68 min','~33 min','8–15 min','minutes or less']): a.text(max(vi,0)+(5 if vi else 1.5),yi,t,va='center',fontsize=24,color=BL if not vi else 'k',fontweight='bold' if not vi else 'normal')
a.set_yticks(y); a.set_yticklabels(lab,fontsize=24); a.set_xlabel('Time for one map (min)'); a.set_xlim(0,85)
for k in ['right','top','left']: a.spines[k].set_visible(False)
a.tick_params(axis='y',length=0); save('t_time.png')
# polymer BSD with recommended patches
S=np.load('poly_maps.npz')['S']; pl=json.load(open('task3_plans.json'))['polymer']['plan']
fig,a=plt.subplots(figsize=(7,7)); a.imshow(S,cmap='gray',vmin=np.percentile(S,1),vmax=np.percentile(S,99)); a.axis('off')
for k,p in enumerate(pl[:5]):
    s=70; a.add_patch(plt.Rectangle((p['cx']-s/2,p['cy']-s/2),s,s,fill=False,ec=OR,lw=4)); a.text(p['cx']+s/2+8,p['cy'],str(k+1),color=OR,fontsize=30,fontweight='bold',va='center')
save('t_poly_plan.png')
# height physics vs ML
G=['Brass','Polymer,\nsame area','Polymer,\nnew area']; phys=[0.65,0.45,0.60]; ml=[0.61,0.58,0.505]; gate=[None,None,0.575]
fig,a=plt.subplots(figsize=(10.5,6.0)); x=np.arange(3); w=0.26
a.bar(x-w,phys,w*0.92,color=BL,label='Physics only (no training)'); a.bar(x,ml,w*0.92,color=GR,label='Physics + ML (U-Net)')
a.bar([2+w],[0.575],w*0.92,color=GN,label='ML + uncertainty gate')
for xi,vi in zip(x-w,phys): a.text(xi,vi+0.01,f'{vi:.2f}',ha='center',fontsize=22,color=BL,fontweight='bold')
for xi,vi in zip(x,ml): a.text(xi,vi+0.01,f'{vi:.2f}',ha='center',fontsize=22,color='#5b6068')
a.text(2+w,0.585,'0.58',ha='center',fontsize=22,color=GN,fontweight='bold')
a.set_xticks(x); a.set_xticklabels(G,fontsize=24); a.set_ylabel('Height vs AFM (r)'); a.set_ylim(0,1.12); a.set_yticks([0,0.2,0.4,0.6,0.8])
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=21,loc='upper right',ncol=1); save('t_height.png')
# loop
L=json.load(open('loop_results.json'))
fig,a=plt.subplots(figsize=(10.5,6.0)); n=np.arange(len(L['polymer']['active']))
a.plot(n,L['polymer']['active'],'o-',color=OR,lw=4,ms=9,label='Measure where the map is unsure')
a.plot(n,L['polymer']['random'],'s-',color=GR,lw=4,ms=8,label='Measure at random places')
a.axvline(10,color='0.6',ls='--',lw=2); a.text(10.4,0.865,'10 patches = 8% of the area',fontsize=21,color='0.4')
a.text(10,0.795,'0.76',fontsize=26,color=OR,fontweight='bold',ha='center'); a.text(10,0.61,'0.65',fontsize=26,color='#5b6068',fontweight='bold',ha='center')
a.set_xlabel('Small FIRE patches measured (2×2 µm)'); a.set_ylabel('Soft-domain map (F1)'); a.set_ylim(0.4,0.9); a.set_xlim(-0.5,30.5)
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=21,loc='lower right'); save('t_loop.png')
# BSE prediction
fig,a=plt.subplots(figsize=(10.5,6.0)); x=np.arange(3); w=0.36
pr=[0.26,7.1,28]; me=[0.05,3.9,np.nan]; nz=[0.86,1.2,np.nan]
a.bar(x-w/2,pr,w*0.92,color=BL,label='Predicted from composition'); a.bar(x+w/2,me,w*0.92,color=OR,label='Measured (BSD)')
for i in range(2): a.plot([i-0.45,i+0.45],[nz[i]]*2,'k--',lw=2.5)
a.plot([],[],'k--',lw=2.5,label='Noise per pixel')
for xi,vi in zip(x-w/2,pr): a.text(xi,vi*1.15,f'{vi:g}%',ha='center',fontsize=21,color=BL)
for xi,vi in zip(x+w/2,me):
    if vi==vi: a.text(xi,vi*1.15,f'{vi:g}%',ha='center',fontsize=21,color=OR)
a.text(2+w/2,0.1,'no BSD\ndata',ha='center',fontsize=19,color='0.45')
a.set_yscale('log'); a.set_ylim(0.03,200); a.set_xticks(x); a.set_xticklabels(['Brass\nCu vs Zn','Polymer\nLDPE vs PS','Wire\nNb₃Sn vs Cu'],fontsize=23); a.set_ylabel('BSE contrast (%)')
for k in ['right','top']: a.spines[k].set_visible(False)
a.legend(frameon=False,fontsize=20,loc='upper left'); save('t_bse.png')
