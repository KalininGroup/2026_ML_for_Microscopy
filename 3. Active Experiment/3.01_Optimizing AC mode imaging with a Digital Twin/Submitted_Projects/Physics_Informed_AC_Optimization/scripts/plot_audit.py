"""Generate the comparison figure after running audit_saved.py."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

out = Path(__file__).resolve().parents[1]/"audit"
with (out/"benchmark.csv").open() as f:
    rows = list(csv.DictReader(f))
def series(method,key):
    return np.array([float(r[key]) for r in rows if r["method"]==method])
def delta(m):
    return series(m,"feedback_err_nm_reduction_pct")

ink,green,red,blue,light = "#162f45","#007b70","#ba402d","#3563a2","#dbe4ea"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                     "xtick.color":ink,"ytick.color":ink,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.spines.left":False,"axes.edgecolor":light})
fig, ax=plt.subplots(3,2,figsize=(13,11))
fig.subplots_adjust(top=.865,bottom=.10,left=.08,right=.97,hspace=.66,wspace=.22)
fig.text(.06,.95,"What changes when the scoring rule changes?",weight="bold",fontsize=21)
fig.text(.06,.914,"Eight saved AC240 conditions   /   128 points × 32 lines for imaging   /   Trace and retrace included",fontsize=12)
x=np.arange(8)
for a in ax.flat:
    a.set_xticks(x,[f"{i:02}" for i in x])
    a.grid(axis="y",color=light,linewidth=.7)
    a.set_axisbelow(True)
def title(a,t,s):
    a.set_title(t,loc="left",weight="bold",fontsize=13,pad=23)
    a.text(0,1.04,s,transform=a.transAxes,fontsize=9.5)
a=ax[0,0]
title(a,"C1   Peak force relative to the cap","Green shows final images. Orange shows tuning. Above 1 exceeds the cap.")
for k,c,off in [("fmax_nN",green,-.12),("tuning_peak_nN",red,.12)]:
    a.scatter(x+off,series("c1",k)/series("c1","limit_nN"),color=c,s=50,zorder=3)
a.set_yscale("log")
a.set_yticks([.1,1,10,50],["0.1×","1×","10×","50×"])
a.axhline(1,color=ink,lw=1)
a=ax[0,1]
title(a,"C2   Readings outside repulsion","Count per 8,192 readings. The three single misses start a forward pass.")
v=series("c2","nonrep")
a.bar(x,v,color=blue)
for i,y in enumerate(v): a.text(i,y+1,str(int(y)),ha="center")
a.set_ylim(0,60)
a=ax[1,0]
title(a,"C3   Speed relative to defaults","Green shows simulated frame speed. Orange includes all elapsed time.")
a.bar(x-.18,series("c3","rate_effective"),.36,color=green)
a.bar(x+.18,series("default","total_s")/series("c3","total_s"),.36,color=red)
a.axhline(1,color=ink,lw=1)
a.set_ylabel("Speed ratio")
a=ax[1,1]
title(a,"C4   Gain at the start and end","Blue shows starting gain. Green shows the last applied gain.")
for i,(b,e) in enumerate(zip(series("c4","gain"),series("c4","gain_end"))):
    a.plot([i,i],[b,e],color=ink,lw=1)
    a.scatter([i,i],[b,e],color=[blue,green],s=42,zorder=3)
a.set_ylim(0,48)
a=ax[2,0]
title(a,"C5   Radius estimate error","Both large underestimates involve small tips on rough lamellar surfaces.")
v=series("c5","error_pct")
a.bar(x,v,color=[red if abs(y)>1 else green for y in v])
a.set_ylim(-36,4)
a.set_ylabel("Signed error (%)")
for i,y in enumerate(v):
    if abs(y)>1: a.text(i,y-3.4,f"{y:.1f}%",ha="center")
a=ax[2,1]
title(a,"Feedback error reduction by method","Positive values mean better tracking than the paired default.")
for j,(m,c) in enumerate(zip(["c1","c2","c3","c4"],[green,blue,"#cf7521","#705998"])):
    a.bar(x+(j-1.5)*.2,delta(m),.18,color=c,label=m.upper())
a.set_ylim(0,77)
a.set_ylabel("Reduction (%)")
a.legend(loc="upper left",ncol=4,frameon=False,fontsize=9)
fig.text(.06,.045,"00, 06   Stiff/soft       01, 05, 07   Lamellar       02   Sinusoidal       03   Blazed       04   Flat",fontsize=11,weight="bold")
fig.text(.06,.02,"One run per condition and method. The strict phase criteria and time comparisons are diagnostics, not an official scoring formula.",fontsize=9)
fig.savefig(out/"scorecard.png",dpi=165)
