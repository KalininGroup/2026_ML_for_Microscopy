"""gap0 for every QMC set and for the real maps, at three smoothing widths. Output: results/qmc_gap.csv"""
import csv, numpy as np
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.io import data_dir, load_theory
from task3 import real
Q = data_dir()/"theory/qmc"
def tri(f, off, delim=None):
    a = np.loadtxt(f, delimiter=delim, skiprows=1 if delim else 0); n = np.unique(np.round(a[:, 0], 4)); w = np.unique(a[:, 1]); assert len(a) == len(n)*len(w), (f, a.shape, len(n), len(w))
    a = a[np.lexsort((a[:, 1], np.round(a[:, 0], 4)))]; return a[:, 2].reshape(len(n), len(w)), n-off, w
def sets():
    w = np.loadtxt(Q/"cascade_plot_1/w.dat"); n = np.loadtxt(Q/"cascade_plot_1/nu.dat"); d = np.loadtxt(Q/"cascade_plot_1/cascades_full.dat")
    yield "QMC 8-band 5.8K", d.T, n, w
    for k, f, lab in ((2, "aw_tot.dat", "QMC THF 11.6K"), (3, "aw_tot.dat", "QMC THF 11.6K strain 0.15%"), (6, "Aw_tot.dat", "QMC THF 46.4K")):
        a, n, w = tri(Q/f"cascade_plot_{k}"/f, 12.); yield lab, a.T, n, w
    a, n, w = tri(Q/"cascade_plot_5/A_tot.csv", 0., ",")
    yield "QMC THF 5.8K ordered (K-IVC)", a.T, n, w
    for nm in ("th1.04_xi10_eps6", "th1.06_xi10_eps6"):
        t = load_theory(nm); yield "IPT f "+nm, t.Af.T, t.nu, t.w; yield "IPT f+c "+nm, (t.Af+t.Ac).T, t.nu, t.w
    for lab, x in (("Wong 2020", real("wong2020", "fig1c_low_res")), ("Wong 2020 high-res", real("wong2020", "fig1c_high_res", nu=(-3.9, .2))), ("Oh 2021", real("oh2021", "fig1c"))): yield lab, *x
if __name__ == "__main__":
    rows = []
    for lab, d, n, w in sets():
        r = dict(set=lab)
        for s in (1.5, 2.5, 4.0):
            j = np.abs(n) <= .15; j = j if j.any() else np.abs(n) == np.abs(n).min(); c = gaussian_filter1d(d[:, j].mean(1), s/(w[1]-w[0])); k = np.abs(w) <= 39.5
            W, c = w[k], c[k]; p, m = W[W > 3][c[W > 3].argmax()], W[W < -3][c[W < -3].argmax()]; r[f"gap0_s{s}"] = round(float(p-m), 1)
        r["n_columns"] = int(j.sum()); rows.append(r); print(r)
    with open("results/qmc_gap.csv", "w") as f: x = csv.DictWriter(f, rows[0].keys()); x.writeheader(); x.writerows(rows)
