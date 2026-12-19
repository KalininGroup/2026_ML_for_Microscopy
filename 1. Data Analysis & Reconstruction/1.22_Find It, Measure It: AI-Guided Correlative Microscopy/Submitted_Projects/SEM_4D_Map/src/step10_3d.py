"""3D map v3: AFM height where measured, vendor BSD shape-from-shading (fitted to AFM on the overlap) elsewhere;
no clipping of real polymer features; legends; extra view coloured by height source."""
import re, numpy as np, tifffile, plotly.graph_objects as go
from scipy import ndimage as ndi
import task3
N=180
def hex2rgb(h): h=h.lstrip('#'); return np.array([int(h[i:i+2],16) for i in (0,2,4)],float)
def plane_fit_merge(afm, sfs, px):
    """AFM where valid; elsewhere a*sfs + plane fitted on overlap; feathered seam (1 um)."""
    va=np.isfinite(afm); H,W=afm.shape; yy,xx=np.mgrid[:H,:W]/max(H,W)
    A=np.c_[sfs[va],np.ones(va.sum()),xx[va],yy[va]]; c=np.linalg.lstsq(A,afm[va],rcond=None)[0]
    est=c[0]*sfs+c[1]+c[2]*xx+c[3]*yy
    d=ndi.distance_transform_edt(va)*px; w=np.clip(d/1.0,0,1)
    Z=np.where(va,w*afm+(1-w)*est,est); return Z, c[0], va, est
def mesh(Zh,colorfun,PX,name,visible,clip):
    lo,hi=np.nanpercentile(Zh,clip); Zh=np.clip(Zh,lo,hi)-lo
    H,W=Zh.shape; st=max(1,int(np.ceil(max(H,W)/N)))
    Zs=Zh[::st,::st]; h,w=Zs.shape; yy,xx=np.mgrid[:h,:w]
    x=(xx*st*PX).ravel(); y=(yy*st*PX).ravel(); z=(Zs*1000).ravel()
    rgb=colorfun(st).reshape(-1,3); vc=[f'rgb({int(r)},{int(g)},{int(b)})' for r,g,b in rgb]
    i=(yy[:-1,:-1]*w+xx[:-1,:-1]).ravel()
    return go.Mesh3d(x=x,y=y,z=z,i=np.r_[i,i+1],j=np.r_[i+1,i+w+1],k=np.r_[i+w,i+w],vertexcolor=vc,
        lighting=dict(ambient=0.75,diffuse=0.5,specular=0.05),hoverinfo='skip',name=name,visible=visible,showlegend=False), Zh
def class_colors(cls,conf,cols):
    def f(st):
        C=cls[::st,::st]; F=np.clip(conf[::st,::st],0.15,1)[...,None]
        rgb=np.stack([hex2rgb(cols[int(c)]) for c in C.ravel()]).reshape(C.shape+(3,)); return F*rgb+(1-F)*255
    return f
def source_colors(va,blend):
    def f(st):
        V=va[::st,::st]
        meas=hex2rgb('#2171b5'); est=hex2rgb('#fd8d3c')
        rgb=np.where(V[...,None],meas,est)*1.0; return rgb
    return f
def pins(P,Zh,PX,visible):
    xs=[];ys=[];zs=[];tx=[];lab=[]; zmax=np.nanmax(Zh)*1000; zr=zmax-np.nanmin(Zh)*1000
    for k,(py,px_,txt) in enumerate(P):
        z0=Zh[int(min(py,Zh.shape[0]-1)),int(min(px_,Zh.shape[1]-1))]*1000
        xs+=[px_*PX,px_*PX,None]; ys+=[py*PX,py*PX,None]; zs+=[z0,zmax+0.25*zr,None]
        tx+=['','<br>'.join(re.findall('.{1,60}(?:\\s|$)',f'#{k+1}: {txt}')),'']; lab+=['',str(k+1),'']
    return [go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='black',width=5),hoverinfo='skip',visible=visible,showlegend=False),
            go.Scatter3d(x=xs[1::3],y=ys[1::3],z=zs[1::3],mode='markers+text',text=lab[1::3],textposition='top center',textfont=dict(size=18,color='black'),
              marker=dict(size=9,color='#ffd700',line=dict(color='black',width=2)),hovertext=tx[1::3],hoverinfo='text',visible=visible,showlegend=False)]
def legend(items,visible):
    return [go.Scatter3d(x=[None],y=[None],z=[None],mode='markers',marker=dict(size=10,color=c,symbol='square'),name=n,visible=visible,showlegend=True) for n,c in items]
views=[]   # (label, traces, aspect, note)
compare=[]
import glob; DB=glob.glob('datasets/**/data/Brass/SEM_BSD_AFM/',recursive=True)[0]
DP=glob.glob('datasets/**/data/Polymer/fine_area/SEM_BSD_AFM/',recursive=True)[0]
# ---- brass
B=np.load('brass_maps.npz'); PX=0.02787
sfs=tifffile.imread(DB+'height_shape_from_shading_processed.tif').astype(float)
Z,ga,va,est=plane_fit_merge(B['afm'],sfs,PX); compare.append(('Brass',B['afm'],est,va,PX)); Z-=np.nanmin(Z)
cls=B['cls']; cols=['#9ecae1','#fdd49e','#252525','#bdbdbd','#e7298a','#d62728']
names=['Cu-rich phase','Zn-rich phase','Surface relief','Phase boundary (uncertain)','Relief + boundary','Inclusion']
conf=B['p_conf'].copy(); conf[np.isin(cls,[3,4])]*=0.4; conf[~va]*=0.7
q,C,*_=task3.brass('Find Cu-rich regions with notable surface relief and recommend where to measure roughness')
P=[(c['y']+c['size']/2,c['x']+c['size']/2,c['action']) for c in C]
for lab,cf,leg in [('Brass',class_colors(cls,conf,cols),list(zip(names,cols))),('Brass: height source',source_colors(va,None),[('AFM measured','#2171b5'),('SEM-only estimate (vendor SfS, r 0.65 vs AFM)','#fd8d3c')])]:
    m,Zc=mesh(Z,cf,PX,lab,False,[0.5,99.5]); views.append((lab,[m]+pins(P,Zc,PX,False)+legend(leg,False),Z.shape))
# ---- polymer
Pz=np.load('poly_maps.npz'); PX=0.04
afm=np.load('poly_afm_clean_on_bsd.npy').astype(float)
sfs=tifffile.imread(DP+'bsd_height_shape_from_shading.tif').astype(float)
Z,gp,va,est=plane_fit_merge(afm,sfs,PX); compare.append(('Polymer',afm,est,va,PX)); Z-=np.nanmin(Z)
cls=Pz['cls'].copy(); Ps=np.load('poly_bsd_soft_prob.npy'); out=~va; cls[out]=np.where(np.nan_to_num(Ps[out])>=0.35,1,0)
cols=['#c7e9c0','#756bb1','#252525','#bdbdbd','#e7298a','#ffff33','#ffffff']
names=['PS-like matrix (stiff)','Soft domain (LDPE-like)','Surface relief','Domain edge (uncertain)','Relief + edge','BSD-bright spot']
conf=np.ones(cls.shape); conf[np.isin(cls,[3,4])]=0.4; conf[out]=0.45
q,C,*_=task3.polymer('Find soft domains larger than 1 um and recommend where to measure adhesion')
P=[(c['cy'],c['cx'],c['action']) for c in C]
for lab,cf,leg in [('Polymer',class_colors(cls,conf,cols),list(zip(names,cols[:6]))),('Polymer: height source',source_colors(va,None),[('AFM measured (cleaned)','#2171b5'),('SEM-only estimate (vendor SfS, r 0.45; ML 0.58)','#fd8d3c')])]:
    m,Zc=mesh(Z,cf,PX,lab,False,[0.02,99.98]); views.append((lab,[m]+pins(P,Zc,PX,False)+legend(leg,False),Z.shape))
# ---- wire (no BSD: AFM only, flat elsewhere)
W=np.load('wire_maps.npz'); PX=0.06
afm=W['afm']; va=W['va']; Z=np.where(va,afm,np.nanmedian(afm)); Z=Z-np.nanmin(Z)
cls=W['cls']; conf=np.ones(cls.shape); conf[np.isin(cls,[3,4])]=0.4; conf[~va]*=0.6
cols=['#fdae6b','#6baed6','#252525','#bdbdbd','#e7298a']; names=['Cu matrix','Nb-rich filament','Surface relief','Phase boundary (uncertain)','Relief + boundary']
q,C,*_=task3.wire('Find Cu matrix next to Nb-rich filaments and recommend where to measure step height')
P=[(c['y']+c['size']/2,c['x']+c['size']/2,c['action']) for c in C]
m,Zc=mesh(Z,class_colors(cls,conf,cols),PX,'Wire',False,[0.5,99.5])
views.append(('Nb3Sn wire',[m]+pins(P,Zc,PX,False)+legend(list(zip(names,cols))+[('No AFM, no BSD: drawn flat','#f0f0f0')],False),Z.shape))

# ---- comparison views inside the AFM field: side by side, and difference
def surf(Z,PX,x0,intensity,cs,cmin,cmax,showscale,cbtitle,name):
    H,W=Z.shape; st=max(1,int(np.ceil(max(H,W)/150))); Zs=Z[::st,::st]; I=intensity[::st,::st]; h,w=Zs.shape; yy,xx=np.mgrid[:h,:w]
    i=(yy[:-1,:-1]*w+xx[:-1,:-1]).ravel()
    return go.Mesh3d(x=(xx*st*PX).ravel()+x0,y=(yy*st*PX).ravel(),z=(Zs*1000).ravel(),i=np.r_[i,i+1],j=np.r_[i+1,i+w+1],k=np.r_[i+w,i+w],
        intensity=(I*1000).ravel(),colorscale=cs,cmin=cmin,cmax=cmax,showscale=showscale,colorbar=dict(title=cbtitle,len=0.6,x=0.95),
        lighting=dict(ambient=0.8,diffuse=0.4,specular=0.02),hoverinfo='skip',name=name,visible=False,showlegend=False)
def label(x,y,z,t): return go.Scatter3d(x=[x],y=[y],z=[z],mode='text',text=[t],textfont=dict(size=18,color='black'),hoverinfo='skip',visible=False,showlegend=False)
fair={'Brass':'held-out r 0.65','Polymer':'held-out r 0.45, ML 0.58'}
for name,afm,est,va,PX in compare:
    ve=ndi.binary_erosion(va,iterations=5); rr=ve.sum(1); cc=ve.sum(0); rows=np.where(rr>0.6*rr.max())[0]; cols_=np.where(cc>0.6*cc.max())[0]
    sl=(slice(rows[0],rows[-1]+1),slice(cols_[0],cols_[-1]+1)); A=afm[sl].copy(); E=est[sl].copy(); m=va[sl]&np.isfinite(A); A[~m]=E[~m]
    lev=np.nanmin(A); A-=lev; E-=lev; lo,hi=np.percentile(A,[0.02,99.98]); A=np.clip(A,lo,hi); E=np.clip(E,lo,hi)
    r=np.corrcoef(A[m],E[m])[0,1]; rms=np.std((E-A)[m])*1000; rmsA=np.std(A[m])*1000
    Wd=A.shape[1]*PX; gap=0.08*Wd; zt=hi*1000*1.15
    tr=[surf(A,PX,0,A,'Viridis',lo*1000,hi*1000,True,'height (nm)','AFM'),surf(E,PX,Wd+gap,E,'Viridis',lo*1000,hi*1000,False,'','SEM'),
        label(Wd/2,0,zt,'AFM (measured)'),label(Wd*1.5+gap,0,zt,'SEM-only estimate')]
    views.append((f'{name}: SEM vs AFM',tr,(A.shape[0],2*A.shape[1]+gap/PX)))
    D=E-A; v=np.percentile(np.abs(D[m]),98)*1000
    tr=[surf(A,PX,0,D,'RdBu_r',-v,v,True,'SEM − AFM (nm)','diff'),label(Wd/2,0,zt,f'{name}: r = {r:.2f} with scale fitted here ({fair[name]}); rms error {rms:.0f} nm of {rmsA:.0f} nm')]
    views.append((f'{name}: error map',tr,A.shape))
    print(name,'compare r',round(r,3),'rms',round(rms,1),'of',round(rmsA,1))

traces=[t for v in views for t in v[1]]; btn=[]; n0=0
for lab,tr,shp in views:
    vis=[False]*len(traces); vis[n0:n0+len(tr)]=[True]*len(tr); n0+=len(tr)
    btn.append(dict(label=lab,method='update',args=[{'visible':vis},{'scene.aspectratio':dict(x=1,y=shp[0]/shp[1],z=0.3)}]))
for t in views[0][1]: t.visible=True
f=go.Figure(traces)
f.update_layout(title=dict(text='Height: AFM where measured, SEM-only estimate elsewhere  |  faded = low confidence  |  gold pins = recommended measurements (hover)',font=dict(size=14),y=0.98),
  font=dict(family='Arial',size=15),legend=dict(x=0.01,y=0.85,bgcolor='rgba(255,255,255,0.85)',font=dict(size=14)),
  scene=dict(xaxis_title='x (µm)',yaxis_title='y (µm)',zaxis_title='height (nm)',aspectmode='manual',aspectratio=dict(x=1,y=views[0][2][0]/views[0][2][1],z=0.3),yaxis=dict(autorange='reversed')),
  updatemenus=[dict(type='buttons',direction='right',x=0.01,xanchor='left',y=0.93,yanchor='top',buttons=btn)],margin=dict(l=0,r=0,t=40,b=0))
f.write_html('3d_maps_v3.html',include_plotlyjs='cdn')
h=open('3d_maps_v3.html').read(); h=re.sub(r'https://cdn\.plot\.ly/plotly-([\d.]+)\.min\.js',r'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@\1/plotly.min.js',h); open('3d_maps_v3.html','w').write(h)
print('ok',len(h)//1024,'KB','gains',round(ga,3),round(gp,3))
