import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
Z=np.load('brass_maps.npz'); cls=Z['cls']; va=Z['va']; se=Z['se']
PX=0.02787
names=['Cu-rich phase (flat)','Zn-rich phase (flat)','Surface relief','Phase boundary (uncertain)','Mixed: relief + boundary','Inclusion']
cols=['#9ecae1','#fdd49e','#252525','#bdbdbd','#e7298a','#d62728']
cmap=ListedColormap(cols)
c_se=np.abs(ndi.gaussian_filter(se,1)-ndi.gaussian_filter(se,25)); c_se/=np.percentile(c_se,99)
unexpl=(c_se>0.5)&np.isin(cls,[0,1]); unexpl_d=ndi.binary_dilation(ndi.binary_opening(unexpl),iterations=4)
fig=plt.figure(figsize=(24,9.5))
gs=fig.add_gridspec(1,4,width_ratios=[1,1,1,0.72],wspace=0.08)
def sbar(ax,c='w'): ax.plot([50,50+5/PX],[950,950],color=c,lw=6); ax.text(50+2.5/PX,925,'5 µm',color=c,ha='center',fontsize=18)
ax=fig.add_subplot(gs[0]); ax.imshow(cls,cmap=cmap,vmin=-0.5,vmax=5.5,interpolation='nearest'); ax.set_title('(a) Contrast source map',fontsize=22); ax.axis('off'); sbar(ax,'k')
hb=np.where(va,Z['h_bsd_bp'],np.nan)*1000; ha=np.where(va,Z['h_afm_bp'],np.nan)*1000
lo,hi=np.nanpercentile(ha,[1,99])
ys,xs=np.where(va); sl=(slice(ys.min(),ys.max()),slice(xs.min(),xs.max()))
ax=fig.add_subplot(gs[1]); im=ax.imshow(ha[sl],cmap='viridis',vmin=lo,vmax=hi); ax.set_title('(b) AFM height (band-pass)',fontsize=22); ax.axis('off')
ax=fig.add_subplot(gs[2]); ax.imshow(hb[sl],cmap='viridis',vmin=lo,vmax=hi); ax.set_title('(c) Height from BSD only',fontsize=22); ax.axis('off')
cax=fig.add_axes([0.53,0.1,0.2,0.025]); cb=fig.colorbar(im,cax=cax,orientation='horizontal'); cb.set_label('Height (nm)',fontsize=20); cb.ax.tick_params(labelsize=18)
lax=fig.add_subplot(gs[3]); lax.axis('off')
lax.legend(handles=[Patch(color=c,label=n) for c,n in zip(cols,names)],loc='center left',fontsize=19,frameon=False,title='Map (a) classes',title_fontsize=20)
plt.savefig('brass_task1_task2.png',dpi=100,bbox_inches='tight')

# follow-up recommendation figure
fig,ax=plt.subplots(1,1,figsize=(11,10.5))
lo,hi=np.percentile(se,[1,99]); ax.imshow(se,cmap='gray',vmin=lo,vmax=hi)
ov=np.zeros(se.shape+(4,)); ov[unexpl_d]=[1,0.6,0,0.55]; ov[np.isin(cls,[3,4])]=[0.2,0.6,1,0.25]
ax.imshow(ov); ax.axis('off'); sbar(ax)
lab,n=ndi.label(unexpl_d); sz=ndi.sum(np.ones_like(lab),lab,range(1,n+1)); top=np.argsort(sz)[::-1][:5]
for i,t in enumerate(top):
    cy,cx=ndi.center_of_mass(lab==t+1); ax.text(cx,cy,str(i+1),color='yellow',fontsize=26,fontweight='bold',ha='center',va='center')
ax.set_title('Follow-up targets: SE contrast not explained\nby relief or EDS phase (orange); boundary band (blue)',fontsize=21)
plt.tight_layout(); plt.savefig('brass_followup.png',dpi=90)
print('unexplained regions:',n)

# 3D interactive
import plotly.graph_objects as go
afm=Z['afm']; zf=Z['zf']; d=4
A=afm[::d,::d]; Cc=cls[::d,::d].astype(float); Zn=zf[::d,::d]
m=np.isfinite(A); rows=np.where(m.any(1))[0]; colsr=np.where(m.any(0))[0]
A=A[rows.min():rows.max()+1,colsr.min():colsr.max()+1]; Cc=Cc[rows.min():rows.max()+1,colsr.min():colsr.max()+1]; Zn=Zn[rows.min():rows.max()+1,colsr.min():colsr.max()+1]
x=np.arange(A.shape[1])*d*PX; y=np.arange(A.shape[0])*d*PX
cs=[[i/5,c] for i,c in enumerate(cols)]
cs2=[]; 
for i,c in enumerate(cols): cs2+= [[i/6,c],[(i+1)/6,c]]
t1=go.Surface(z=A*1000,x=x,y=y,surfacecolor=Cc,cmin=-0.5,cmax=5.5,colorscale=cs2,name='Contrast source',
    colorbar=dict(title='Class',tickvals=list(range(6)),ticktext=names,len=0.8),
    hovertemplate='x %{x:.1f} µm<br>y %{y:.1f} µm<br>h %{z:.0f} nm<extra></extra>')
t2=go.Surface(z=A*1000,x=x,y=y,surfacecolor=Zn,colorscale='Viridis',visible=False,name='EDS Zn',colorbar=dict(title='Zn/(Cu+Zn)'))
f=go.Figure([t1,t2])
f.update_layout(title='Brass: AFM topography colored by contrast source (registered to SEM)',font=dict(family='Arial',size=16),
  scene=dict(xaxis_title='x (µm)',yaxis_title='y (µm)',zaxis_title='height (nm)',aspectmode='manual',aspectratio=dict(x=1,y=A.shape[0]/A.shape[1],z=0.35),
             yaxis=dict(autorange='reversed')),
  updatemenus=[dict(type='buttons',direction='right',x=0.02,y=1.08,buttons=[
    dict(label='Contrast source',method='update',args=[{'visible':[True,False]}]),
    dict(label='EDS Zn fraction',method='update',args=[{'visible':[False,True]}])])],
  margin=dict(l=0,r=0,t=60,b=0))
f.write_html('brass_3d_map.html',include_plotlyjs='cdn')
