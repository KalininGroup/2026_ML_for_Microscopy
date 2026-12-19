"""Interactive SEM-only 4D map: height and material predicted from one SEM scan; grey = unsure; numbers = check against EDS/FIRE/AFM."""
import json,re,numpy as np,plotly.graph_objects as go
from scipy import ndimage as ndi
N=180
src=open('step10_3d.py').read(); exec(src[src.index('def hex2rgb'):src.index('def class_colors')])   # hex2rgb, plane_fit_merge, mesh
M=json.load(open('fourd_metrics.json'))
def cf(P,conf,c1,c0):
    def f(st):
        p=P[::st,::st]; c=conf[::st,::st]; rgb=np.where((p>0.5)[...,None],hex2rgb(c1),hex2rgb(c0)); a=np.where(c,1.0,0.3)[...,None]
        return a*rgb+(1-a)*hex2rgb('#e6e6e6')
    return f
def legend(items): return [go.Scatter3d(x=[None],y=[None],z=[None],mode='markers',marker=dict(size=10,color=c,symbol='square'),name=n,visible=False,showlegend=True) for n,c in items]
V=[]
w=np.load('fourd_wire.npz'); H=ndi.gaussian_filter(w['H'],2)/1000.0
m,_=mesh(H,cf(w['P'],w['conf'],'#3f7fcc','#f29a4a'),0.06,'wire',False,[0,100]); mw=M['wire']
V.append(('Wire (input: one SE image)',[m]+legend([('Nb filament (predicted)','#3f7fcc'),('Cu matrix (predicted)','#f29a4a'),('unsure (grey)','#cccccc')]),H.shape,
  f"Wire: material from SE only, F1 {mw['material_F1']:.2f} vs EDS; height = material × {np.mean(mw['step_nm']):.0f} nm step, r {mw['height_r_vs_AFM']:.2f} vs AFM; confident pixels {mw['confidence']['accuracy_confident']*100:.0f}% right, unsure {mw['confidence']['accuracy_flagged']*100:.0f}%"))
p=np.load('fourd_polymer.npz'); H=np.nan_to_num(p['H'],nan=float(np.nanmedian(p['H'])))/1000.0
m,_=mesh(ndi.gaussian_filter(H,1),cf(p['P'],p['conf'],'#756bb1','#a1d99b'),0.04,'polymer',False,[0.5,99.5]); mp=M['polymer']
V.append(('Polymer (input: one BSD scan)',[m]+legend([('soft domain (predicted)','#756bb1'),('stiff matrix (predicted)','#a1d99b'),('unsure (grey)','#cccccc')]),H.shape,
  f"Polymer: no training at all. Material F1 {mp['material_F1']:.2f} vs FIRE, height r {mp['height_r_vs_AFM']:.2f} vs AFM; confident {mp['confidence']['accuracy_confident']*100:.0f}% right, unsure {mp['confidence']['accuracy_flagged']*100:.0f}%. New area: F1 0.53, r 0.69"))
b=np.load('fourd_brass.npz'); H=np.nan_to_num(b['H'],nan=float(np.nanmedian(b['H'])))/1000.0
m,_=mesh(H,lambda st: np.ones(H[::st,::st].shape+(3,))*hex2rgb('#b8b8c8'),0.02787,'brass',False,[0.5,99.5])
V.append(('Brass (input: one BSD scan)',[m]+legend([('material: EDS needed (BSE contrast 0.26% < noise 0.86%)','#b8b8c8')]),H.shape,
  f"Brass: height only, r {M['brass']['height_r_vs_AFM']:.2f} vs AFM. Cu/Zn phases are invisible to BSE (physics predicted before measuring) → the map says 'EDS needed'"))
traces=[t for v in V for t in v[1]]; btn=[]; n0=0
for lab,tr,shp,note in V:
    vis=[False]*len(traces); vis[n0:n0+len(tr)]=[True]*len(tr); n0+=len(tr)
    btn.append(dict(label=lab,method='update',args=[{'visible':vis},{'scene.aspectratio':dict(x=1,y=shp[0]/shp[1],z=0.25),'annotations[0].text':note}]))
for t in V[0][1]: t.visible=True
f=go.Figure(traces)
f.update_layout(title=dict(text='SEM-only 4D map: x, y, height and material from one SEM scan  |  grey = unsure  |  EDS/FIRE/AFM used only to check',font=dict(size=15),y=0.98),
  font=dict(family='Arial',size=15),legend=dict(x=0.01,y=0.85,bgcolor='rgba(255,255,255,0.85)',font=dict(size=14)),
  annotations=[dict(text=V[0][3],x=0.5,y=0.02,xref='paper',yref='paper',showarrow=False,font=dict(size=15),bgcolor='rgba(255,255,255,0.9)')],
  scene=dict(xaxis_title='x (µm)',yaxis_title='y (µm)',zaxis_title='height (nm)',aspectmode='manual',aspectratio=dict(x=1,y=1,z=0.25),yaxis=dict(autorange='reversed')),
  updatemenus=[dict(type='buttons',direction='right',x=0.01,xanchor='left',y=0.93,yanchor='top',buttons=btn)],margin=dict(l=0,r=0,t=40,b=0))
f.write_html('sem_only_4d.html',include_plotlyjs='cdn')
h=open('sem_only_4d.html').read(); h=re.sub(r'https://cdn\.plot\.ly/plotly-([\d.]+)\.min\.js',r'https://cdn.jsdelivr.net/npm/plotly.js-dist-min@\1/plotly.min.js',h); open('sem_only_4d.html','w').write(h)
print('ok',len(h)//1024,'KB')
