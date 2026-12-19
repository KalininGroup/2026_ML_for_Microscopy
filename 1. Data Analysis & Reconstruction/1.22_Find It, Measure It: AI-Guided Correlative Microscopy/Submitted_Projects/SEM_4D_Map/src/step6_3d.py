"""Interactive 3D: height (AFM where measured, BSD estimate or flat elsewhere) coloured by contrast source,
faded where confidence is low, with Task 3 recommendation pins (hover for the reason)."""
import json, re, numpy as np, plotly.graph_objects as go
from scipy import ndimage as ndi
import task3
N=170
def hex2rgb(h): h=h.lstrip('#'); return np.array([int(h[i:i+2],16) for i in (0,2,4)],float)
def mesh(Zh,C,conf,cols,PX,name,visible):
    lo,hi=np.nanpercentile(Zh,[0.5,99.5]); Zh=np.clip(Zh,lo,hi)-lo
    H,W=Zh.shape; st=max(1,int(np.ceil(max(H,W)/N)))
    Zs=Zh[::st,::st]; Cs=C[::st,::st]; Fs=conf[::st,::st]; h,w=Zs.shape
    yy,xx=np.mgrid[:h,:w]; x=(xx*st*PX).ravel(); y=(yy*st*PX).ravel(); z=(Zs*1000).ravel()
    rgb=np.stack([hex2rgb(cols[int(c)]) for c in Cs.ravel()]); f=np.clip(Fs.ravel(),0.15,1)[:,None]
    rgb=f*rgb+(1-f)*255.0
    vc=[f'rgb({int(r)},{int(g)},{int(b)})' for r,g,b in rgb]
    i=(yy[:-1,:-1]*w+xx[:-1,:-1]).ravel()
    I=np.r_[i,i+1]; J=np.r_[i+1,i+w+1]; K=np.r_[i+w,i+w]
    return go.Mesh3d(x=x,y=y,z=z,i=I,j=J,k=K,vertexcolor=vc,flatshading=False,lighting=dict(ambient=0.75,diffuse=0.5,specular=0.05),
                     hoverinfo='skip',name=name,visible=visible,showscale=False), (st,Zs,h,w)
def pins(P,Zh,PX,visible,name):
    lo,hi=np.nanpercentile(Zh,[0.5,99.5]); Zh=np.clip(Zh,lo,hi)-lo
    xs=[];ys=[];zs=[];tx=[];lab=[]
    zmax=np.nanmax(Zh)*1000
    for k,(py,px_,txt) in enumerate(P):
        xs+=[px_*PX,px_*PX,None]; ys+=[py*PX,py*PX,None]; z0=Zh[int(min(py,Zh.shape[0]-1)),int(min(px_,Zh.shape[1]-1))]*1000
        zs+=[z0,zmax+0.25*(zmax-np.nanmin(Zh)*1000),None]; tx+=['','<br>'.join(re.findall('.{1,60}(?:\\s|$)',f'#{k+1}: {txt}')),'']
        lab+=['',str(k+1),'']
    line=go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='black',width=5),hoverinfo='skip',visible=visible,showlegend=False)
    pts=go.Scatter3d(x=xs[1::3],y=ys[1::3],z=zs[1::3],mode='markers+text',text=lab[1::3],textposition='top center',textfont=dict(size=18,color='black'),
                     marker=dict(size=9,color='#ffd700',line=dict(color='black',width=2)),hovertext=tx[1::3],hoverinfo='text',name=name+' plan',visible=visible,showlegend=False)
    return [line,pts]
traces=[];groups=[];aspects=[]
# ---- brass
B=np.load('brass_maps.npz'); PX=0.02787
afm=B['afm']; va=np.isfinite(afm); base=np.nanmedian(afm)
Zh=np.where(va,afm,base+B['h_bsd_bp']); Zh=Zh-np.nanmin(Zh)
cls=B['cls']; conf=B['p_conf'].copy(); conf[np.isin(cls,[3,4])]*=0.4; conf[~va]*=0.6
cols=['#9ecae1','#fdd49e','#252525','#bdbdbd','#e7298a','#d62728']
t,_=mesh(Zh,cls,conf,cols,PX,'Brass',True); q,C,*_=task3.brass('Find Cu-rich regions with notable surface relief and recommend where to measure roughness')
P=[(c['y']+c['size']/2,c['x']+c['size']/2,c['action']) for c in C]
traces+=[t]+pins(P,Zh,PX,True,'Brass'); groups.append(('Brass',3)); aspects.append(Zh.shape)
# ---- wire
W=np.load('wire_maps.npz'); PX=0.06
afm=W['afm']; va=W['va']; Zh=np.where(va,afm,np.nanmedian(afm)); Zh=Zh-np.nanmin(Zh)
cls=W['cls']; conf=np.ones(cls.shape); conf[np.isin(cls,[3,4])]=0.4; conf[~va]*=0.6
cols=['#fdae6b','#6baed6','#252525','#bdbdbd','#e7298a']
t,_=mesh(Zh,cls,conf,cols,PX,'Nb3Sn wire',False); q,C,*_=task3.wire('Find Cu matrix next to Nb-rich filaments and recommend where to measure step height')
P=[(c['y']+c['size']/2,c['x']+c['size']/2,c['action']) for c in C]
traces+=[t]+pins(P,Zh,PX,False,'Wire'); groups.append(('Nb3Sn wire',3)); aspects.append(Zh.shape)
# ---- polymer
Pz=np.load('poly_maps.npz'); PX=0.04
afm=Pz['AFM']; va=Pz['va']; Zh=np.where(va,afm,np.nanmedian(afm)); Zh=Zh-np.nanmin(Zh)
cls=Pz['cls'].copy(); Ps=np.load('poly_bsd_soft_prob.npy')
out=~va; cls[out]=np.where(np.nan_to_num(Ps[out])>=0.35,1,0)
conf=np.ones(cls.shape); conf[np.isin(cls,[3,4])]=0.4; conf[out]=0.45
cols=['#c7e9c0','#756bb1','#252525','#bdbdbd','#e7298a','#ffff33','#ffffff']
t,_=mesh(Zh,cls,conf,cols,PX,'PS/LDPE polymer',False); q,C,*_=task3.polymer('Find soft domains larger than 1 um and recommend where to measure adhesion')
P=[(c['cy'],c['cx'],c['action']) for c in C]
traces+=[t]+pins(P,Zh,PX,False,'Polymer'); groups.append(('PS/LDPE polymer',3)); aspects.append(Zh.shape)
f=go.Figure(traces); btn=[]; n0=0
for (name,n),shp in zip(groups,aspects):
    v=[False]*len(traces); v[n0:n0+n]=[True]*n; n0+=n
    btn.append(dict(label=name,method='update',args=[{'visible':v},{'scene.aspectratio':dict(x=1,y=shp[0]/shp[1],z=0.3)}]))
f.update_layout(title=dict(text='Contrast source on 3D height  |  faded = low confidence (phase boundary or no AFM/FIRE)  |  gold pins = recommended measurements (hover for reason)',font=dict(size=14),y=0.98),
  font=dict(family='Arial',size=15),scene=dict(xaxis_title='x (µm)',yaxis_title='y (µm)',zaxis_title='height (nm)',aspectmode='manual',
  aspectratio=dict(x=1,y=aspects[0][0]/aspects[0][1],z=0.3),yaxis=dict(autorange='reversed')),
  updatemenus=[dict(type='buttons',direction='right',x=0.01,xanchor='left',y=0.93,yanchor='top',buttons=btn)],margin=dict(l=0,r=0,t=40,b=0))
f.write_html('3d_maps_v2.html',include_plotlyjs='cdn')
h=open('3d_maps_v2.html').read(); h=re.sub(r'https://cdn\.plot\.ly/plotly-([\d.]+)\.min\.js',r'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@\1/plotly.min.js',h); open('3d_maps_v2.html','w').write(h)
print('ok', len(h)//1024,'KB')
