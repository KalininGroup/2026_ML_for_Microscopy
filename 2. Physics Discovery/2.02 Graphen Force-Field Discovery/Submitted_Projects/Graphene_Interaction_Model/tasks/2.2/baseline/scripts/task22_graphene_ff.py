"""Task 2.2 baseline: Radial distribution function g(r) & Boltzmann-inverted Morse pair potential
for C-C and Si-C bonds from 50-frame HAADF-STEM atomic coordinates (3DStack13-1-coord.npy).
Train split: frames 0..39; validation split: frames 40..49.
"""
import sys
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import curve_fit


def compute_gr(coords_dict, frame_ids, pair_type, r_edges, px_to_A):
    """Compute unnormalized pair histogram and area-normalized g(r) for C-C or Si-C."""
    hist = np.zeros(len(r_edges) - 1, dtype=np.float64)
    norm_factor = 0.0
    r_max = r_edges[-1]
    for fid in frame_ids:
        arr = coords_dict[fid]
        xy = arr[:, :2] * px_to_A
        sp = arr[:, 2]
        c_xy = xy[sp == 0]
        si_xy = xy[sp == 1]
        # Effective bounding area of detected atoms in this frame
        area = (xy[:, 0].max() - xy[:, 0].min()) * (xy[:, 1].max() - xy[:, 1].min())
        if pair_type == "C-C":
            tree = cKDTree(c_xy)
            dists = tree.sparse_distance_matrix(tree, max_distance=r_max, output_type="coo_matrix").data
            dists = dists[dists > 1e-6]
            h, _ = np.histogram(dists, bins=r_edges)
            hist += h
            norm_factor += len(c_xy) * (len(c_xy) / area)
        elif pair_type == "Si-C":
            if len(si_xy) == 0 or len(c_xy) == 0:
                continue
            t_si = cKDTree(si_xy)
            t_c = cKDTree(c_xy)
            dists = t_si.sparse_distance_matrix(t_c, max_distance=r_max, output_type="coo_matrix").data
            dists = dists[dists > 1e-6]
            h, _ = np.histogram(dists, bins=r_edges)
            hist += h
            norm_factor += len(si_xy) * (len(c_xy) / area)
    shell_areas = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    gr = hist / (norm_factor * shell_areas + 1e-12)
    return gr, hist


def morse(r, De, a, re, u0):
    return De * (1.0 - np.exp(-a * (r - re))) ** 2 + u0


def main():
    t0 = time.time()
    coord_path = sys.argv[1]
    d = np.load(coord_path, allow_pickle=True).item()
    n_frames = len(d)
    # Dataset metadata: 16 nm FOV on 512x512 px -> 160 A / 512 px = 0.3125 A/px
    # Note: let's also check raw pixel NN peak and calibrate if needed, reporting both.
    px_to_A_nominal = 160.0 / 512.0

    # Quick check of C-C first peak in pixels
    nn_px = []
    for fid in range(40):
        arr = d[fid]
        c_xy = arr[arr[:, 2] == 0, :2]
        dists, _ = cKDTree(c_xy).query(c_xy, k=2)
        nn_px.append(dists[:, 1])
    nn_px = np.concatenate(nn_px)
    med_nn_px = float(np.median(nn_px))
    # Nominal scale vs graphene C-C = 1.42 A calibration
    px_to_A_cal = 1.42 / med_nn_px
    print(f"Loaded {n_frames} frames; train median C-C NN = {med_nn_px:.3f} px "
          f"(nominal 0.3125 A/px -> {med_nn_px * px_to_A_nominal:.3f} A; "
          f"graphene-calibrated scale = {px_to_A_cal:.4f} A/px)")

    px_to_A = px_to_A_cal
    train_ids = list(range(0, 40))
    val_ids = list(range(40, 50))
    r_edges = np.linspace(0.5, 4.5, 161)  # 0.025 A bins
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])

    for pair, fit_lo, fit_hi, p0 in [
        ("C-C", 1.10, 1.85, [3.0, 2.5, 1.42, -3.0]),
        ("Si-C", 1.25, 2.15, [2.0, 2.0, 1.70, -2.0]),
    ]:
        gr_tr, h_tr = compute_gr(d, train_ids, pair, r_edges, px_to_A)
        gr_va, h_va = compute_gr(d, val_ids, pair, r_edges, px_to_A)

        # Potential of mean force U_PMF(r) / kT = -ln(g(r))
        valid_tr = (r_mid >= fit_lo) & (r_mid <= fit_hi) & (h_tr >= 15) & (gr_tr > 0)
        valid_va = (r_mid >= fit_lo) & (r_mid <= fit_hi) & (h_va >= 5) & (gr_va > 0)

        u_tr = -np.log(gr_tr[valid_tr])
        r_tr = r_mid[valid_tr]
        popt, pcov = curve_fit(morse, r_tr, u_tr, p0=p0, maxfev=10000)
        De, a, re, u0 = popt
        re_se = float(np.sqrt(np.diag(pcov))[2])

        # Evaluate fit on train and held-out validation PMF
        u_tr_pred = morse(r_tr, *popt)
        r2_tr = 1.0 - np.sum((u_tr - u_tr_pred) ** 2) / np.sum((u_tr - u_tr.mean()) ** 2)
        rmse_tr = float(np.sqrt(np.mean((u_tr - u_tr_pred) ** 2)))

        u_va = -np.log(gr_va[valid_va])
        r_va = r_mid[valid_va]
        u_va_pred = morse(r_va, *popt)
        r2_va = 1.0 - np.sum((u_va - u_va_pred) ** 2) / np.sum((u_va - u_va.mean()) ** 2)
        rmse_va = float(np.sqrt(np.mean((u_va - u_va_pred) ** 2)))

        # Effective spring constant k_eff = 2 * De * a^2 (in kT / A^2)
        k_eff = 2.0 * De * a * a
        print(f"\n=== {pair} pair potential (Boltzmann inversion + Morse fit, [{fit_lo:.2f}, {fit_hi:.2f}] A)")
        print(f"train pairs in window: {int(h_tr[valid_tr].sum())}, val pairs in window: {int(h_va[valid_va].sum())}")
        print(f"Morse params: r_e = {re:.4f} +/- {re_se:.4f} A, D_e = {De:.3f} kT, a = {a:.3f} A^-1, k_eff = {k_eff:.2f} kT/A^2")
        print(f"train PMF: R^2 = {r2_tr:.4f}, RMSE = {rmse_tr:.4f} kT")
        print(f"val   PMF: R^2 = {r2_va:.4f}, RMSE = {rmse_va:.4f} kT (frames 40-49)")

    print(f"\nwall time {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
