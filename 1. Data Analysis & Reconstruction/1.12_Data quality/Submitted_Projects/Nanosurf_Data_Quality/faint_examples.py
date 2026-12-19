import numpy as np, afmq, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=np.load("data/silicon.npz"); i=30; f=d["topo_for"][i].astype(float); b=d["topo_bac"][i].astype(float); r=np.random.default_rng(1)
y,x=np.mgrid[:500,:500]*2.0; st=.03*np.sqrt(2)*np.sin(2*np.pi*(x*np.cos(.3)+y*np.sin(.3))/30)
C=[("Untouched",f,b),("+0.03 nm noise",f+r.normal(0,.03,f.shape),b+r.normal(0,.03,f.shape)),("+0.03 nm stripes",f+st,b+st),("+0.06 nm stripes",f+2*st,b+2*st)]
fig,ax=plt.subplots(1,4,figsize=(12,3.4))
for a,(t,F,B) in zip(ax,C):
    z=afmq.flatten(F)[:140,:140]; lo,hi=np.percentile(afmq.flatten(f)[:140,:140],[1,99]); a.imshow(z,cmap="gray",vmin=lo,vmax=hi); a.axis("off"); a.set_title(f"{t}\nQ {afmq.score(F,B,1000)['Q']:.2f}",fontsize=11)
fig.savefig("figures/18_faint_examples.png",dpi=150,bbox_inches="tight")
