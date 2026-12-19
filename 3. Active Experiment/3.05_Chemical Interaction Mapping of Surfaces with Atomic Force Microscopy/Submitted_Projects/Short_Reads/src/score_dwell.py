"""Compute native-grid error curves at equal total simulated dwell times."""
import csv

import numpy as np
from matplotlib.figure import Figure
from scipy.sparse import kron

from dwell_sweep import BUDGETS, HEIGHTS, OUT, get_rows
from full_reference import build
from run_experiment import MEV
from score1024 import profiles, basis, score


def evaluate():
    cache,native,params = build()
    truth = [np.load(cache/(k+".npy"),mmap_mode="r").reshape(-1,len(native[2]))
             for k in ("FrequencyShift","force_N","energy_J")]
    keep = np.ones(truth[0].shape[0],bool)
    results = []
    for budget,nz,axes,dwell,rows in get_rows(cache,native):
        xy = kron(basis(axes[0],native[0]),basis(axes[1],native[1]),format="csr")
        pred = profiles(rows,axes,native,"pchip",params)
        df,_,near = score(truth[0],xy,pred[0],keep,int((native[2]<=5).sum()))
        force = score(truth[1],xy,pred[1],keep)[0]*1e12
        energy = score(truth[2],xy,pred[2],keep)[0]/MEV
        results.append(dict(budget_s=budget,nz=nz,samples=len(rows),dwell_ms=dwell*1000,
                            df_Hz=df,near_df_Hz=near,force_pN=force,energy_meV=energy))
    return results


def publish(rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"rmse.csv").open("w",newline="") as file:
        w=csv.DictWriter(file,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    fig=Figure(figsize=(10,4.6))
    fig.subplots_adjust(left=.085,right=.975,top=.70,bottom=.20,wspace=.23)
    fig.text(.055,.89,"CoPc   /   Dynamic scan at fixed time budgets",fontsize=17,weight="bold")
    fig.text(.055,.80,"8 × 8 lateral grid   •   Quadratic Z spacing   •   PCHIP   •   Full-volume RMSE",color="#405464")
    for ax,field,title in zip(fig.subplots(1,2),("near_df_Hz","energy_meV"),
                               ("Frequency shift at Z ≤ 5 Å (Hz)","Potential energy (meV)")):
        for n,color,marker in zip(HEIGHTS,("#be5228","#126980","#6952ad"),("o","s","^")):
            series = [r[field] for r in rows if r["nz"]==n]
            ax.plot(BUDGETS,series,marker=marker,color=color,label=f"{n} heights",lw=2)
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Total dwell time (s)")
        ax.set_title(title,loc="left",weight="bold",fontsize=11)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.25)
    fig.axes[0].legend(frameon=False,fontsize=9)
    fig.text(.055,.035,"One deterministic scan per marker.  Energy reference from dense inversion.  Lower is better.",fontsize=9)
    fig.savefig(OUT/"comparison.png",dpi=140)


if __name__=="__main__":
    publish(evaluate())
