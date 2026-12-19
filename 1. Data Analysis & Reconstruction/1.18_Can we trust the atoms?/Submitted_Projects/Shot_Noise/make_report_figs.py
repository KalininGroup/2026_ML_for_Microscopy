"""Report figures drawn at print size (6.5 in wide), so 10-11 pt text stays 10-11 pt on the page."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Circle
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT))
import make_hero as H
from atoms_challenge.metrics import match_coordinates
B,O,A,G="#1f6fd0","#e4601c","#008f72","#555555"
plt.rcParams.update({"font.family":"Arial","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
image,truth=H.load(); raw,z,keep,xy,r95,conf=H.trust(image)
p,_=match_coordinates(raw["xy"],truth); tp=np.zeros(len(raw["xy"]),bool); tp[p[:,0]]=True
q,_=match_coordinates(xy,truth); inside=sum(np.hypot(*(xy[i]-truth[j]))<=r95[i] for i,j in q)
print(len(tp),(~tp).sum(),len(xy),len(xy)-len(q),inside,len(q))
fig,ax=plt.subplots(1,3,figsize=(6.5,2.62)); fig.subplots_adjust(0.003,0.005,0.997,0.835,wspace=0.035)
n=image.shape[0]; cx,cy,h=np.median(xy[:,0]),np.median(xy[:,1]),13
for a in ax:
    a.imshow(image,cmap="gray",vmin=np.percentile(image,1),vmax=np.percentile(image,99.5)); a.set_xticks([]); a.set_yticks([]); a.set_xlim(-.5,n-.5); a.set_ylim(n-.5,-.5)
    for s in a.spines.values(): s.set_visible(False)
ax[0].scatter(*raw["xy"][~tp].T,s=20,marker="x",c="#ff7a33",lw=1.5)
for (x,y),r in zip(xy,r95): ax[1].add_patch(Circle((x,y),3*r,fill=False,ec="#5aa6f5",lw=1.1)); ax[2].add_patch(Circle((x,y),r,fill=False,ec="#5aa6f5",lw=2))
ax[2].scatter(*truth.T,s=70,marker="+",c="#1fd1aa",lw=1.8); ax[2].set_xlim(cx-h,cx+h); ax[2].set_ylim(cy+h,cy-h)
for a,t,c,s in zip(ax,("(a) Starter: 99 atoms","(b) This work: 53 atoms","(c) Zoom of (b)"),(O,B,A),("46 are false (×)","2 are false","true positions (+)")):
    a.text(0,1.105,t,transform=a.transAxes,fontsize=11,fontweight="bold",va="bottom"); a.text(0,1.015,s,transform=a.transAxes,fontsize=10,color=c,va="bottom")
fig.savefig(ROOT/"figures"/"report_fig1.png",dpi=300)

g=pd.read_csv(ROOT/"out/twin/certification.csv").groupby("correlated")[["cover_naive","cover_repeat"]].mean()*100
t=pd.read_csv(ROOT/"out/twin/trajectory.csv"); print(g.round(1)); print(t.round(3))
fig,(a,b)=plt.subplots(1,2,figsize=(6.9,2.3),gridspec_kw={"width_ratios":[1,1.25]}); fig.subplots_adjust(0.08,0.205,0.99,0.89,wspace=0.3)
for j,(c,k) in enumerate((("cover_naive",O),("cover_repeat",B))):
    v=g[c].reindex([False,True]).values; bb=a.bar(np.arange(2)+(j-.5)*.4,v,.38,color=k)
    for r_,w in zip(bb,v): a.text(r_.get_x()+.19,w+(2 if w<50 else 4),f"{w:.0f}%",ha="center",fontsize=10)
a.axhline(95,color=G,ls="--",lw=1); a.set_xticks([0,1],["White noise","Scan noise"]); a.set_ylim(0,142); a.set_yticks([0,25,50,75,100]); a.set_ylabel("Truth inside (%)",fontsize=10.5)
a.text(-.42,130,"Single image",color=O,fontsize=10.5,fontweight="bold"); a.text(-.42,117,"Repeated frames",color=B,fontsize=10.5,fontweight="bold")
a.set_title("(a) Do 95% error bars hold 95%?",loc="left",fontsize=10.5,fontweight="bold",x=-.2)
for c,k in (("claim_trust",B),("actual",A),("claim_naive",O)): b.plot(t.frames,t[c]*100,color=k,marker="o",ms=4,lw=2)
b.axhline(4,color=G,ls="--",lw=1); b.set_xscale("log",base=2); b.set_xticks([4,8,16,32,64],["4","8","16","32","64"]); b.minorticks_off(); b.set_ylim(0,14); b.set_xlim(2.7,70)
b.set_xlabel("Frames collected",fontsize=10.5); b.set_ylabel("Error (pm)",fontsize=10.5); b.set_title("(b) When to stop imaging",loc="left",fontsize=10.5,fontweight="bold",x=-.12)
b.text(5.6,10.4,"Repeated frames claim",color=B,fontsize=10); b.text(2.85,6.0,"True\nerror",color=A,fontsize=10,va="center"); b.text(2.85,.45,"Single image claims",color=O,fontsize=10); b.text(4.1,4.2,"target 4 pm",color=G,fontsize=10)
b.plot([3],[t.claim_naive[t.frames==3].iloc[0]*100],"o",ms=11,mfc="none",mec=O,mew=2); b.plot([32],[t.claim_trust[t.frames==32].iloc[0]*100],"o",ms=11,mfc="none",mec=B,mew=2)
b.annotate("stops at 32",(32,4.2),(27,7.2),color=B,fontsize=10,arrowprops=dict(arrowstyle="-",color=B)); 
fig.savefig(ROOT/"figures"/"report_fig2.png",dpi=300)
