"""Matched dynamic Z experiment and a separate measured approach trace."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import kron
from joint_scan import build, collect, design, ROOT
from joint_validation import split, curves, basis, rms, invert, MEV

OUT = ROOT/"reports"/"current_z"


def plot():
    trace = np.loadtxt(ROOT/"CoPc_scan_20261215_140327_131807.csv", delimiter=",", skiprows=1)
    z, current, df = trace[:,5:8].T
    fig, axes = plt.subplots(2,2,figsize=(10,5.5),sharex="col",layout="constrained")
    for col, start in enumerate([30,5]):
        axes[0,col].set_title(["Full approach","Last 5 Å"][col])
        for row, (values,color,label) in enumerate([(df,"#14647c","Frequency shift (Hz)"),
                                                    (1000*current,"#b55024","Current (pA)")]):
            ax = axes[row,col]
            ax.plot(z,values,"o-",ms=4,color=color)
            ax.set_xlim(start,-.1)
            ax.grid(alpha=.2)
            if not col:
                ax.set_ylabel(label)
            if row:
                ax.set_xlabel("Command Z (Å)   →   closer")
    axes[0,1].annotate("−5.98 Hz",(z[-2],df[-2]),xytext=(-65,10),textcoords="offset points")
    fig.suptitle("CoPc   /   X = Y = 9.95 Å   /   33 measured points")
    fig.savefig(OUT/"approach.png",dpi=150)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    plot()
    cache,native,params = build()
    idx = np.arange(2,200,5)
    y,x = (idx[i] for i in np.nonzero(split(idx)[2]))
    z = native[2]
    sample,_ = design(51.2,16,native)
    xy = kron(*(basis(a,t[idx]) for a,t in zip(sample[:2],native[:2])),format="csr")[split(idx)[2].ravel()]
    def ref(name):
        return np.load(cache/(name+".npy"),mmap_mode="r")[y,x].astype(float)
    truth = ref("FrequencyShift"),ref("force_N")*1e12,ref("energy_J")/MEV
    with (OUT/"metrics.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy","df_Hz","near_df_Hz","force_pN","energy_meV"])
        for policy in ("quadratic","current"):
            rows = collect(cache,native,51.2,16,policy)
            planes = rows.reshape(16,64,6)
            log = np.column_stack((planes[:,0,2],1000*abs(planes[:,:,4]).max(axis=1)))
            np.savetxt(OUT/(policy+".csv"),log,delimiter=",",header="z_A,peak_abs_pA",comments="")
            print(log[-6:])
            df = curves(rows,z,"pchip")
            force,u = invert(z*1e-10,df,*params)
            errors = [xy@v-t for v,t in zip((df,force*1e12,u/MEV),truth)]
            result = [policy,rms(errors[0]),rms(errors[0][:,z<=5]),*map(rms,errors[1:])]
            writer.writerow(result)
            print(result)


if __name__ == "__main__":
    main()

