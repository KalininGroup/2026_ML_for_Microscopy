"""Reproduce the Step 30–31 pilot comparison with expert review labels.

Usage:
  python analyze_contact_pilot.py contact_training_dataset.npz contact_annotations_reviewed.csv
Requires numpy, pandas, scipy and matplotlib. All positions in nm are nominal
free-wave approach coordinates, not actual indentation or tip/sample separation.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, iirnotch, filtfilt, find_peaks
import matplotlib.pyplot as plt

LABELS = ["Earliest contact index", "Most likely contact index", "Latest contact index"]
METHODS = ["Attractive minimum", "Maximum curvature", "Maximum slope", "Zero crossing",
           "Displacement gradient"]

def analyze(npz_path, csv_path, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    p = np.load(npz_path, allow_pickle=False)
    required = {"Curve ID", "X pixel", "Y pixel", "Pixel index", "Annotation status", *LABELS}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")
    if df["Curve ID"].duplicated().any():
        raise ValueError("Duplicate curve IDs in review CSV.")
    identity = pd.DataFrame({"Curve ID": p["curve_ids"], "X pixel": p["x_pixels"],
                             "Y pixel": p["y_pixels"], "array_row": np.arange(len(p["curve_ids"]))})
    joined = df.merge(identity, on=["Curve ID", "X pixel", "Y pixel"], how="inner", validate="one_to_one")
    if len(joined) != len(df) or len(joined) != len(identity):
        raise ValueError("CSV and NPZ identities or record counts do not match.")
    z = p["approach_coordinate_nm"]
    T = int(p["turning_point"])
    fs = float(p["sampling_frequency"])
    # Fixed exploratory settings inherited from Steps 23, 24, 26 and 27.
    start = 170
    b, a = iirnotch(77777, Q=5, fs=fs)
    dz = np.gradient(z[:T+1])
    valid_velocity = np.abs(dz) > 0.1 * np.max(np.abs(dz))
    records, details = [], []
    reviewed = joined[joined["Annotation status"].isin(["confident", "ambiguous"])]
    if reviewed.empty:
        raise ValueError("No identifiable annotated contact intervals in the CSV.")
    for _, row in reviewed.iterrows():
        vals = row[LABELS].to_numpy(dtype=float)
        if not (np.isfinite(vals).all() and (vals == vals.astype(int)).all()
                and 0 <= vals[0] <= vals[1] <= vals[2] <= T):
            raise ValueError(f"Invalid contact interval for Curve ID {row['Curve ID']}")
        lo, mid, hi = vals.astype(int)
        raw = p["interaction_waveforms"][int(row.array_row)]
        filtered = filtfilt(b, a, raw)
        smooth = savgol_filter(filtered, 21, 3)
        d1 = savgol_filter(filtered, 21, 3, deriv=1)
        d2 = savgol_filter(filtered, 21, 3, deriv=2)
        mn = int(start + np.argmin(smooth[start:T+1]))
        slope = int(mn + np.argmax(d1[mn:T+1]))
        curv = int(mn + np.argmax(d2[mn:slope+1]))
        zero = next((j+1 for j in range(mn,T) if smooth[j]<0 and smooth[j+1]>=0),None)
        cand = np.arange(mn,T+1)
        cand = cand[valid_velocity[cand]]
        grad = int(cand[np.argmax(d1[cand]/dz[cand])]) if len(cand) else None
        predictions = dict(zip(METHODS, [mn,curv,slope,zero,grad]))
        # Step 24: use the same finite-difference derivative across filters.
        signals = [raw, filtered] + [savgol_filter(raw,w,3) for w in (21,41,61)]
        positions = []
        filter_predictions = {}
        for filter_name, f in zip(["Original", "Notch", "SG 21", "SG 41", "SG 61"],signals):
            j = start + np.argmin(f[start:T+1])
            idx = int(j+np.argmax(np.gradient(f)[j:T+1]))
            positions.append(z[idx])
            filter_predictions[filter_name] = idx
        peaks, props = find_peaks(d1[mn:T+1], prominence=.01)
        prom = np.sort(props["prominences"])[::-1]
        ratio = prom[1]/prom[0] if len(prom)>=2 else 0.0 if len(prom)==1 else np.nan
        baseline = smooth[20:150]
        noise = 1.4826 * np.median(np.abs(baseline-np.median(baseline)))
        snr = (np.max(smooth[mn:T+1])-smooth[mn])/max(noise,1e-9)
        r = {"Curve ID": int(row["Curve ID"]), "Category": row["Category"],
             "X pixel": int(row["X pixel"]), "Y pixel": int(row["Y pixel"]),
             "Annotation status": row["Annotation status"],
             **dict(zip(LABELS, [lo, mid, hi])),
             "Earliest contact (nm)": z[lo], "Most likely contact (nm)": z[mid],
             "Latest contact (nm)": z[hi], "Interval width (samples)": hi-lo,
             "Interval width (nm)": z[hi]-z[lo],
             "Practical preprocessing sensitivity (nm)": np.ptp(positions[:4]),
             "Stress-test preprocessing sensitivity (nm)": np.ptp(positions),
             "Competing peak ratio": ratio, "Transition SNR": snr,
             "Landmark spread (nm)": np.ptp([z[i] for i in (mn,curv,slope,zero) if i is not None])}
        for name, i in predictions.items():
            r[f"{name} index"] = i
            r[f"{name} (nm)"] = z[i] if i is not None else np.nan
            r[f"{name} signed error (nm)"] = z[i]-z[mid] if i is not None else np.nan
            r[f"{name} signed error (samples)"] = i-mid if i is not None else np.nan
            r[f"{name} within interval"] = (lo <= i <= hi) if i is not None else False
        for name, i in filter_predictions.items():
            r[f"Step 24 {name} index"] = i
            r[f"Step 24 {name} (nm)"] = z[i]
            r[f"Step 24 {name} signed error (nm)"] = z[i]-z[mid]
            r[f"Step 24 {name} signed error (samples)"] = i-mid
            r[f"Step 24 {name} within interval"] = lo <= i <= hi
        records.append(r)
        details.append((r,raw,filtered))
    table = pd.DataFrame(records).sort_values("Curve ID")
    table.to_csv(out/"Hans_pilot_comparison.csv",index=False,float_format="%.6f")
    summaries = []
    for name in METHODS:
        err = table[f"{name} signed error (nm)"].dropna()
        idx_err = table[f"{name} signed error (samples)"].dropna()
        summaries.append({"Method":name, "Predictions":len(err),
                          "Within expert interval":int(table[f"{name} within interval"].sum()),
                          "MAE (nm)":err.abs().mean(), "Mean signed error (nm)":err.mean(),
                          "MAE (samples)":idx_err.abs().mean(),
                          "Max absolute error (nm)":err.abs().max()})
    summary = pd.DataFrame(summaries)
    print("Annotation status counts (all CSV records):")
    print(df["Annotation status"].fillna("unreviewed").value_counts().to_string())
    print("\nContact interval summary:")
    print(table[["Interval width (samples)","Interval width (nm)"]].describe().to_string())
    print("\nComparison against expert-selected contact:")
    print(summary.round(3).to_string(index=False))
    print("\nStep 24: finite-difference maximum slope under alternative preprocessing:")
    for name in ["Original", "Notch", "SG 21", "SG 41", "SG 61"]:
        error = table[f"Step 24 {name} signed error (nm)"]
        hits = table[f"Step 24 {name} within interval"].sum()
        print(f"{name:10s}: MAE {error.abs().mean():.3f} nm, {hits}/{len(table)} within interval")
    # Plot all 20 expert intervals in time order; no per-curve fitting.
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig, (ax, ax2) = plt.subplots(1,2,figsize=(12,7.2),gridspec_kw={"width_ratios":[1.55,1]})
    y = np.arange(len(table)); mid = table["Most likely contact (nm)"].to_numpy()
    e = np.stack([mid-table["Earliest contact (nm)"].to_numpy(),
                  table["Latest contact (nm)"].to_numpy()-mid])
    ax.errorbar(mid,y,xerr=e,fmt="o",markersize=4,label="Expert estimate and plausible interval",
                color="#16776c",elinewidth=2.4,capsize=3,zorder=4)
    colors={"Attractive minimum":"#b48b4f","Maximum curvature":"#9a72a3","Maximum slope":"#175f86",
            "Zero crossing":"#d26646","Displacement gradient":"#888888"}
    markers={"Attractive minimum":"v","Maximum curvature":"^","Maximum slope":"x",
             "Zero crossing":"s","Displacement gradient":"+"}
    for name in METHODS:
        ax.scatter(table[f"{name} (nm)"],y,s=26,color=colors[name],marker=markers[name],label=name,
                   zorder=5 if name=="Maximum slope" else 3)
    ax.set_yticks(y,table["Curve ID"]);ax.invert_yaxis();ax.set_ylabel("Curve ID")
    ax.set_xlabel("Nominal free-wave approach displacement (nm)")
    ax.set_title("A. Expert intervals and algorithm predictions",loc="left",fontweight="bold")
    ax.grid(axis="x",alpha=.20)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.095),ncol=2,fontsize=8,frameon=False)
    # Mean absolute error using exact same set; show interval counts directly on bars.
    order=summary.sort_values("MAE (nm)",ascending=True)
    yy=np.arange(len(order))
    ax2.barh(yy,order["MAE (nm)"],color=[colors[n] for n in order.Method],height=.62)
    ax2.set_yticks(yy,order.Method);ax2.invert_yaxis()
    for yv,(_,r) in zip(yy,order.iterrows()):
        ax2.text(r["MAE (nm)"]+.25,yv,f'{r["MAE (nm)"]:.2f} nm\n{r["Within expert interval"]}/{len(table)} in interval',va="center",fontsize=8)
    ax2.set_xlim(0,max(order["MAE (nm)"])*1.46)
    ax2.set_xlabel("Mean absolute deviation from expert estimate (nm)")
    ax2.set_title("B. Agreement with expert estimates",loc="left",fontweight="bold")
    ax2.grid(axis="x",alpha=.20);ax2.set_axisbelow(True)
    fig.suptitle(f"WaveMode contact-point pilot · {len(table)} expert-identifiable curves",fontsize=16,fontweight="bold",x=.055,ha="left")
    fig.text(.055,.025,"Exploratory, single-scan comparison. Expert intervals are judgments, not independently measured true contact positions.\nDisplacement is the nominal free-wave coordinate, not indentation depth.",fontsize=8,color="#495b63")
    fig.subplots_adjust(left=.085,right=.98,top=.88,bottom=.22,wspace=.48)
    fig.savefig(out/"Hans_pilot_contact_review.png",dpi=180,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return table, summary

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz")
    parser.add_argument("csv")
    parser.add_argument("--output-dir",default=".")
    args=parser.parse_args()
    analyze(args.npz,args.csv,args.output_dir)
