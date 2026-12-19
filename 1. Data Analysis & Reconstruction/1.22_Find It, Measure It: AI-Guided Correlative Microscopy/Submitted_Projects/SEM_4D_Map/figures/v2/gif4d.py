import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Sans','font.size':22})
p=np.load('fourd_polymer.npz'); px=float(p['px'])
H=np.nan_to_num(p['H'],nan=float(np.nanmedian(p['H']))); H=ndi.gaussian_filter(H,3)[20:-20,20:-20]; lo,hi=np.percentile(H,[0.5,99.5]); H=np.clip(H,lo,hi)-lo
P=p['P'][20:-20,20:-20]; C=p['conf'][20:-20,20:-20]
n=4; Hs=H[::n,::n]; Ps=ndi.zoom(P,1/n,order=1)[:Hs.shape[0],:Hs.shape[1]]; Cs=C[::n,::n]
soft=np.array([0.46,0.42,0.69]); stiff=np.array([0.55,0.78,0.55]); grey=np.array([0.75,0.75,0.75])
col=np.where((Ps>0.5)[...,None],soft,stiff); col=np.where(Cs[...,None],col,grey)
ny,nx=Hs.shape; X,Y=np.meshgrid(np.arange(nx)*px*n,np.arange(ny)*px*n)
fr=[]
for k,az in enumerate(np.linspace(-60,300,36,endpoint=False)):
    fig=plt.figure(figsize=(7,5.2)); ax=fig.add_subplot(111,projection='3d')
    ax.plot_surface(X,Y,Hs,facecolors=col,rstride=1,cstride=1,linewidth=0,antialiased=False,shade=True)
    ax.set_box_aspect((1,1,0.13)); ax.view_init(elev=35,azim=az); ax.set_axis_off()
    fig.subplots_adjust(0,0,1,1); fig.canvas.draw(); im=Image.frombuffer('RGBA',fig.canvas.get_width_height(),fig.canvas.buffer_rgba()).convert('RGB'); plt.close()
    w,h=im.size; im=im.crop((int(w*0.08),int(h*0.12),int(w*0.92),int(h*0.9)))
    fr.append(im)
fr[0].save('/home/claude/g122fig/t_4d_still.png')
q=[f.quantize(colors=96,method=Image.Quantize.MEDIANCUT) for f in fr]
q[0].save('/home/claude/g122fig/t_4d_polymer.gif',save_all=True,append_images=q[1:],duration=110,loop=0); print(fr[0].size, px)
