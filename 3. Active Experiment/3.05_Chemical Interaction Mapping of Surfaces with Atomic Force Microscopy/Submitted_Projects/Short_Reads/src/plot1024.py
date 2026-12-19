"""Render matched dynamic results from the tracked CSV without running TipVoxel."""
from pathlib import Path
import csv
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm

folder = Path(__file__).resolve().parents[1]/"reports"/"classic1024"
with (folder/"rmse.csv").open() as f:
    values = {(int(r["xy"]),int(r["power"]),r["method"]):r
              for r in csv.DictReader(f) if r["mode"]=="dynamic"}

fig = Figure(figsize=(11,5.2))
fig.subplots_adjust(left=.155,right=.98,top=.70,bottom=.24,wspace=.15)
fig.text(.045,.90,"CoPc   /   1,024 measurements, 51.2 s",fontsize=19,weight="bold")
fig.text(.045,.815,"Dynamic scan    •    Full-volume RMSE    •    Linear XY interpolation    •    Lower is better",color="#405464")
for j,(ax,field,title) in enumerate(zip(fig.subplots(1,3),
    ("df_Hz","force_pN","energy_meV"),("Frequency shift (Hz)","Force (pN)","Energy (meV)"))):
    a = np.array([[float(values[n,p,m][field]) for n in (4,8,16)]
                  for p in (1,2) for m in ("linear","pchip")])
    norm = LogNorm(a.min(),a.max())
    ax.imshow(a,aspect="auto",cmap="Blues",norm=norm)
    ax.set_xticks(range(3),["4×4×64","8×8×16","16×16×4"])
    ax.set_yticks(range(4),["Uniform / linear","Uniform / PCHIP","Quadratic / linear","Quadratic / PCHIP"] if not j else [])
    ax.tick_params(length=0,pad=7)
    ax.set_title(title,pad=10,fontsize=12,weight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    for (i,k),val in np.ndenumerate(a):
        ax.text(k,i,f"{val:.3f}",va="center",ha="center",color="white" if norm(val)>.58 else "#093049",
                weight="bold" if val==a.min() else "normal",fontsize=11)
fig.text(.045,.115,"Rows: Z spacing / interpolation.   Columns: Y × X × Z grid.   Bold: lowest error in each panel.",fontsize=10)
fig.text(.045,.055,"Each panel uses its own log color scale. Force and energy are compared with dense inversions.",fontsize=10)
fig.savefig(folder/"comparison.png",dpi=135)
