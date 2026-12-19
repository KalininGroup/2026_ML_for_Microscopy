import json,numpy as np,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':['Arial','Liberation Sans'],'font.size':20})
import plotly.graph_objects as go
S={
 'Brass':dict(f='brass_maps.npz',px=0.02787,afm='afm',names=['Cu-rich phase','Zn-rich phase','Surface relief','Phase boundary (uncertain)','Mixed: relief + boundary','Inclusion'],
              cols=['#9ecae1','#fdd49e','#252525','#bdbdbd','#e7298a','#d62728'],img='se'),
 'Nb3Sn wire':dict(f='wire_maps.npz',px=0.06,afm='afm',names=['Cu matrix','Nb-rich filament','Surface relief','Phase boundary (uncertain)','Mixed: relief + boundary'],
              cols=['#fdae6b','#6baed6','#252525','#bdbdbd','#e7298a'],img='se'),
 'PS/LDPE polymer':dict(f='poly_maps.npz',px=0.04,afm='AFM',names=['Stiff matrix (PS-like)','Soft domain (LDPE-like)','Surface relief','Domain edge (uncertain)','Mixed: relief + edge','BSD-bright spot','Outside AFM/FIRE field'],
              cols=['#c7e9c0','#756bb1','#252525','#bdbdbd','#e7298a','#ffff33','#ffffff'],img='se7'),
}
fig,axs=plt.subplots(1,3,figsize=(27,10.5))
for ax,(k,d) in zip(axs,S.items()):
    Z=np.load(d['f']); cls=Z['cls']; va=Z['va']
    ys,xs=np.where(va); sl=(slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1))
    c=cls[sl]; n=len(d['names'])
    ax.imshow(c,cmap=ListedColormap(d['cols']),vmin=-0.5,vmax=n-0.5,interpolation='nearest'); ax.axis('off'); ax.set_title(f'{k}: contrast source (AFM field)',fontsize=22)
    L=2 if k!='Nb3Sn wire' else 5; npx=L/d['px']; ax.plot([20,20+npx],[c.shape[0]-25]*2,color='k',lw=7); ax.text(20+npx/2,c.shape[0]-45,f'{L} µm',ha='center',fontsize=19)
    used=[i for i in range(n) if (c==i).any()]
    ax.legend(handles=[Patch(color=d['cols'][i],label=d['names'][i]) for i in used],loc='upper center',bbox_to_anchor=(0.5,-0.02),ncol=2,fontsize=17,frameon=False)
plt.tight_layout(); plt.savefig('contrast_maps_3samples.png',dpi=85,bbox_inches='tight')
# combined 3D
traces=[];vis=[]
for k,d in S.items():
    Z=np.load(d['f']); cls=Z['cls'].astype(float); afm=Z[d['afm']]; va=np.isfinite(afm)
    ys,xs=np.where(va); A=afm[ys.min():ys.max()+1,xs.min():xs.max()+1]; C=cls[ys.min():ys.max()+1,xs.min():xs.max()+1]
    st=max(1,A.shape[0]//220); A=A[::st,::st]; C=C[::st,::st]; A=A-np.nanmin(A)
    x=np.arange(A.shape[1])*st*d['px']; y=np.arange(A.shape[0])*st*d['px']; n=len(d['names'])
    cs=[]; 
    for i,c in enumerate(d['cols']): cs+=[[i/n,c],[(i+1)/n,c]]
    traces.append(go.Surface(z=A*1000,x=x,y=y,surfacecolor=C,cmin=-0.5,cmax=n-0.5,colorscale=cs,visible=(k=='Brass'),name=k,
        colorbar=dict(title='Contrast source',tickvals=list(range(n)),ticktext=d['names'],len=0.85),
        hovertemplate='x %{x:.1f} µm<br>y %{y:.1f} µm<br>h %{z:.0f} nm<extra></extra>'))
    vis.append((k,A.shape))
f=go.Figure(traces)
btn=[]
for i,(k,shp) in enumerate(vis):
    v=[j==i for j in range(len(vis))]
    btn.append(dict(label=k,method='update',args=[{'visible':v},{'scene.aspectratio':dict(x=1,y=shp[0]/shp[1],z=0.35)}]))
f.update_layout(title='AFM topography colored by contrast source (registered to SEM/EDS)',font=dict(family='Arial',size=16),
  scene=dict(xaxis_title='x (µm)',yaxis_title='y (µm)',zaxis_title='height (nm)',aspectmode='manual',aspectratio=dict(x=1,y=vis[0][1][0]/vis[0][1][1],z=0.35),yaxis=dict(autorange='reversed')),
  updatemenus=[dict(type='buttons',direction='right',x=0.02,y=1.08,buttons=btn)],margin=dict(l=0,r=0,t=60,b=0))
f.write_html('3d_maps_3samples.html',include_plotlyjs='cdn')
h=open('3d_maps_3samples.html').read(); import re
h=re.sub(r'https://cdn\.plot\.ly/plotly-([\d.]+)\.min\.js',r'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@\1/plotly.min.js',h); open('3d_maps_3samples.html','w').write(h)
print(re.findall(r'src="(https://cdn[^"]+)"',h))
