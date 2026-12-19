"""Plot held-out metrics and export the online action trace."""
import csv
import numpy as np
from matplotlib.figure import Figure
from active_xy import folder, logpath, build, JOBS
from active_eval import OUT


def main():
    with (OUT/"paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig = Figure(figsize=(10,4),layout="constrained")
    left,right = fig.subplots(1,2)
    for ax,key,label in [(left,"energy_meV","Potential RMSE (meV)"),
                         (right,"near_Hz","Near-surface frequency RMSE (Hz)")]:
        for policy,name,color in [
                ("grid","Grid","#253751"),("variance","Variance","#ac98be"),
                ("signal","Frequency only","#c57323"),("fusion","Frequency + current","#1476b0"),
                ("transfer","Fusion + previous layer","#008568")]:
            group = [r for r in rows if r["policy"]==policy and r["method"]=="iso"]
            x = [float(r["budget_s"]) for r in group]
            ax.plot(x,[float(r[key]) for r in group],"o-" if policy!="grid" else "s--",
                    color=color,label=name,lw=2)
        ax.set(title=label,xticks=x,xlabel="Simulated dwell budget (s)")
        ax.grid(alpha=.2)
    left.legend(frameon=False,fontsize=8)
    fig.savefig(OUT/"comparison.png",dpi=160)
    c,n,_ = build()
    root = folder(c)
    with (OUT/"actions.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("budget_s policy seed y_A x_A z_A df_Hz current_nA time_s batch score gradient residual current_edge sd distance_pitch".split())
        for job in JOBS:
            with np.load(logpath(root,job)) as data:
                for row in data["rows"]:
                    w.writerow([*job,*("%.10g"%v for v in row)])
    fig = Figure(figsize=(10,3.5),layout="constrained")
    for ax,p in zip(fig.subplots(1,3),("signal","fusion","transfer")):
        with np.load(logpath(root,(51.2,p,0))) as data:
            a = data["rows"][-64:]
        ax.scatter(a[:16,1],a[:16,0],marker="s",s=22,c="#24354b")
        ax.scatter(a[16:,1],a[16:,0],c=a[16:,6],cmap="viridis",s=24)
        ax.set(aspect="equal",title=p,xlabel="X (?)",ylabel="Y (?)")
    fig.savefig(OUT/"surface.png",dpi=150)


if __name__=="__main__":
    main()
