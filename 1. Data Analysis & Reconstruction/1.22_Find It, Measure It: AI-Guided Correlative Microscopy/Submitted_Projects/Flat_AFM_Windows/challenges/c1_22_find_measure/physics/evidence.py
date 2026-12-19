"""Composition or relief? Which channel supports which conclusion, on the three samples.

A. places the EDS map of the brass and asks what the large dark "inclusion" is;
B. fixes the lateral scale of the wire AFM;
C. tests, on held-out halves, how well the fast images (SE, BSD) predict the slow material map (EDS, or FIRE stiffness).
Output: evidence.json, maps.npz
"""
import json
import os
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from skimage.feature import match_template
from skimage.filters import threshold_otsu
from skimage.transform import resize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from fsdata import BR, FIELDS, OUT, PO, ROOT, WI, band, level, load, ncc, read, warp
from geometry import differences

LINES = {"Cu L (0.93 keV)": 930, "Cu K (8.04 keV)": 8040, "Zn L (1.01 keV)": 1012, "Zn K (8.63 keV)": 8630, "O K": 525, "Si K": 1740, "Al K": 1487,
         "P K": 2013, "Pb M or S K": 2320, "Fe K": 6400, "Sn L": 3444}


def eds_brass(res):
    cube = np.load(os.path.join(ROOT, BR, "EDS/eds_spectral_cube_counts.npy"), mmap_mode="r")
    e = np.load(os.path.join(ROOT, BR, "EDS/eds_spectral_energy_eV.npy"))
    win = {k: np.asarray(cube[:, :, np.abs(e - v) < (60 if v < 3000 else 90)].sum(2)) for k, v in LINES.items()}
    tot = np.asarray(cube.sum(2))
    # --- shift of the EDS field against the SEM field: the dark hole in the total counts against the dark hole in the BSD sum
    d = load("brass"); s = d["q"].sum(0)
    f = FIELDS["brass"]; eds_px = 40 / 90
    low = gaussian_filter(s, 0.4 * eds_px / d["px"])
    n = int(f["sem"][2] / eds_px)                                   # SEM field in EDS pixels
    small = resize(low, (n, n), anti_aliasing=True)
    c = match_template(gaussian_filter(tot, 0.6), small)
    i, j = np.unravel_index(c.argmax(), c.shape)
    best = c.max(); c2 = c.copy(); c2[max(0, i - 4):i + 5, max(0, j - 4):j + 5] = -1
    nom = ((f["sem"][0] - f["eds"][0]) / eds_px, (f["sem"][1] - f["eds"][1]) / eds_px)
    off = ((j - nom[0]) * eds_px, (i - nom[1]) * eds_px)
    res["brass_eds_shift"] = dict(correlation=float(best), second_place=float(c2.max()), correlation_at_stage_position=float(c[int(round(nom[1])), int(round(nom[0]))]),
                                  shift_um=off, step_um=eds_px)
    put = lambda a: a[i:i + n, j:j + n]
    # --- the hole: how much of each line is missing (soft X-rays are stopped by the walls, hard ones escape)
    hole = small < np.percentile(small, 1.0)
    from scipy.ndimage import binary_dilation
    ring = binary_dilation(hole, iterations=9) & ~binary_dilation(hole, iterations=5)
    phase = gaussian_filter(win["Cu K (8.04 keV)"], 1) / gaussian_filter(win["Zn K (8.63 keV)"], 1)
    # background under the hard lines, from empty windows beside them
    bg = np.asarray(cube[:, :, np.abs(e - 7200) < 90].sum(2))
    res["brass_hole"] = {}
    for k, v in win.items():
        a, b = put(v)[hole], put(v)[ring]
        if "K (8" in k:
            a, b = a - put(bg)[hole], b - put(bg)[ring]
        r = a.mean() / b.mean()
        res["brass_hole"][k] = dict(inside_over_around=float(r), error=float(r * np.hypot(1 / np.sqrt(put(v)[hole].sum()), 1 / np.sqrt(put(v)[ring].sum()))))
    # --- the two phases
    t = threshold_otsu(phase); cu_rich = phase > t
    res["phases"] = dict(cu_rich_fraction=float(cu_rich.mean()), cu_over_zn_counts=[float(phase[cu_rich].mean()), float(phase[~cu_rich].mean())],
                         scatter=[float(phase[cu_rich].std()), float(phase[~cu_rich].std())])
    up = lambda a: map_coordinates(a, np.meshgrid(i + np.arange(1000) * n / 1000, j + np.arange(1000) * n / 1000, indexing="ij"), order=1, mode="nearest")
    ph = up(phase)
    flat = np.abs(band(s, 2, 12)) < np.percentile(np.abs(band(s, 2, 12)), 80)   # scratches and hole left out
    A, B = s[(ph > t) & flat], s[(ph <= t) & flat]
    res["phases"]["bsd_brightness_cu_rich_over_zn_rich"] = float(np.median(A) / np.median(B))
    res["phases"]["pixel_scatter_of_bsd"] = float(np.std(s[flat]) / s.mean())
    # independent check of the shift: with the hole and scratches masked, does the faint BSD brightness follow the phase map best there?
    g = gaussian_filter(np.where(flat, s, np.median(s[flat])), 12); g = g - gaussian_filter(g, 250)
    q = []
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            a, b = i + dy, j + dx
            if a >= 0 and b >= 0 and a + n <= 90 and b + n <= 90:
                m = map_coordinates(phase, np.meshgrid(a + np.arange(0, 1000, 8) * n / 1000, b + np.arange(0, 1000, 8) * n / 1000, indexing="ij"), order=1, mode="nearest")
                q.append((-ncc(g[::8, ::8], m), dx * eds_px, dy * eds_px))
    q.sort(reverse=True)
    res["brass_eds_shift"]["phase_check"] = dict(best=q[0], at_hole_position=[x for x in q if x[1] == 0 and x[2] == 0][0][0],
                                                 at_stage_position=min(q, key=lambda x: np.hypot(x[1] + off[0], x[2] + off[1])))
    return d, ph, t, phase


def wire(res):
    a, b = read(WI + "afm_topography_retrace_60um_500px.tif"), read(WI + "afm_topography_retrace_20um_500px.tif")
    nb, cu, se = read(WI + "eds_Nb_60um_1000px.tif"), read(WI + "eds_Cu_60um_1000px.tif"), read(WI + "se_60um_4000px.tif")
    res["wire_two_afm_images"] = {f"size ratio {z}": float(match_template(band(a, 2, 15), zoom(band(b, 2, 15)[100:400, 100:400], z), pad_input=True).max()) for z in (1 / 3, 0.9, 1.0, 1.1)}
    tgt = gaussian_filter(nb, 4); best = []
    for w in (60, 40, 30, 22, 21, 20.5, 20, 19.5, 19, 18):
        sc = w / 500 / 0.06
        t = zoom(gaussian_filter(a, 1.5), sc, order=1)
        if t.shape[0] > 980:
            t = t[60:-60, 60:-60]
        m = match_template(tgt, t); k = np.unravel_index(m.argmax(), m.shape)
        best.append((float(m.max()), w, int(k[1]), int(k[0])))
    res["wire_afm_width_um"] = [dict(width=w, corr=c) for c, w, _, _ in best]
    c, w, x0, y0 = max(best)
    T = [[w / 500 / 0.06, 0, x0], [0, w / 500 / 0.06, y0]]
    res["wire_afm_on_eds"] = dict(corr=c, width_um=w, x_um=x0 * 0.06, y_um=y0 * 0.06, T=T)
    # SE against EDS on the same scan: shift of the filament pattern
    tx = gaussian_filter(np.abs(band(resize(se, (2000, 2000), anti_aliasing=True), 0.7, 3)), 5)[::2, ::2]
    m = match_template(-tgt[40:-40, 40:-40] * 1.0, -(-tx[100:-100, 100:-100])); k = np.unravel_index(m.argmax(), m.shape)
    res["wire_se_vs_eds_shift_um"] = [(k[1] - 60) * 0.06, (k[0] - 60) * 0.06, float(m.max())]
    nb, cu = (np.roll(x, (60 - k[0], 60 - k[1]), (0, 1)) for x in (nb, cu))      # EDS moved onto the SE image
    T[0][2] += 60 - int(k[1]); T[1][2] += 60 - int(k[0])
    return a, nb, cu, se, T


def features(images, scales):
    """For every pixel: mean, local texture and difference to the surroundings, at a few scales (in pixels)."""
    out = {}
    for name, a in images.items():
        a = (a - a.mean()) / a.std()
        f = []
        for s in scales:
            m = gaussian_filter(a, s)
            f += [m, np.sqrt(np.maximum(gaussian_filter(a * a, s) - m * m, 0)), m - gaussian_filter(a, 4 * s)]
        out[name] = np.stack(f, -1)
    return out


def predict_material(images, label, scales, step, groups):
    """Balanced accuracy and AUC on the half of the field not used for training (left/right and top/bottom)."""
    F = features(images, scales); h, w = label.shape; g = 4 * max(scales)
    yy, xx = np.mgrid[g // 2:h:step, g // 2:w:step]; yy, xx = yy.ravel(), xx.ravel()
    ok = label[yy, xx] >= 0; yy, xx = yy[ok], xx[ok]
    y = label[yy, xx]
    out = {}
    for nm, keys in groups.items():
        X = np.concatenate([F[k][yy, xx] for k in keys], 1); r = []
        for c, n in ((xx, w), (yy, h)):
            for tr, te in ((c < n / 2 - g, c > n / 2 + g), (c > n / 2 + g, c < n / 2 - g)):
                m = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=8, learning_rate=0.1, l2_regularization=1.0, class_weight="balanced", random_state=0).fit(X[tr], y[tr])
                p = m.predict_proba(X[te])[:, 1]; r.append((roc_auc_score(y[te], p), balanced_accuracy_score(y[te], p > 0.5)))
        r = np.array(r)
        out[nm] = dict(auc=r[:, 0].round(3).tolist(), balanced_accuracy=r[:, 1].round(3).tolist(), mean_auc=float(r[:, 0].mean()), mean_bacc=float(r[:, 1].mean()))
    return out


def main():
    res = {}
    reg = json.load(open(f"{OUT}/registration.json"))
    d, ph, t, phase = eds_brass(res)
    u, v, _ = differences(d["q"])
    lab = (ph > t).astype(int)
    G = {"SE image": ["se"], "BSD brightness": ["sum"], "BSD slopes": ["u", "v"], "all fast images": ["se", "sum", "u", "v"]}
    M = {"brass: Cu-rich or Zn-rich phase (EDS)": predict_material(dict(se=d["se"], sum=d["q"].sum(0), u=u, v=v), lab, (4, 12), 8, G)}
    keep = dict(brass_phase=ph, brass_t=t)
    for k in ("polymer_fine", "polymer_broad"):
        d = load(k); T = reg[k]["T"]; u, v, _ = differences(d["q"])
        base = PO + ("fine_area" if "fine" in k else "broad_area") + "/SEM_BSD_AFM/"
        st = gaussian_filter(0.5 * (read(base + "fire_stiffness_trace.tif") + read(base + "fire_stiffness_retrace.tif")), 1.5)
        st = st / gaussian_filter(st, 60) if "fine" in k else st
        soft = (st < threshold_otsu(np.clip(st, *np.percentile(st, [1, 99])))).astype(int)
        _, inside = warp(d["se"], T); soft[~inside] = -1
        put = lambda a: warp(gaussian_filter(a, 1), T)[0]
        M[f"{k}: soft or stiff (AFM FIRE)"] = predict_material(dict(se=put(d["se"]), sum=put(d["q"].sum(0)), u=put(u), v=put(v)), soft, (2, 5), 4, G)
        res[k + "_soft_fraction"] = float((soft == 1).sum() / (soft >= 0).sum())
        keep[k + "_soft"] = soft
    a, nb, cu, se, T = wire(res)
    s1 = resize(se, (1000, 1000), anti_aliasing=True); tex = np.sqrt(resize(band(se, 1, 4) ** 2, (1000, 1000), anti_aliasing=True))
    lab = (gaussian_filter(nb, 2) > threshold_otsu(gaussian_filter(nb, 2))).astype(int)
    M["wire: filament (Nb) or matrix (Cu) (EDS)"] = predict_material(dict(se=s1, tex=tex), lab, (3, 8), 6, {"SE image": ["se", "tex"]})
    res["material_from_fast_images"] = M
    # relief between the two materials of the wire, on the AFM grid
    L = map_coordinates(lab.astype(float), [T[1][1] * np.mgrid[:500, :500][0] + T[1][2], T[0][0] * np.mgrid[:500, :500][1] + T[0][2]], order=0)
    h = level(a, lines=False)
    res["wire_height_nb_minus_cu_nm"] = float(1e3 * (np.median(h[L > .5]) - np.median(h[L < .5])))
    keep.update(wire_label=lab, wire_afm=a, wire_T=T, wire_se=s1, wire_tex=tex)
    json.dump(res, open(f"{OUT}/evidence.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/maps.npz", **{k: np.asarray(v, "f4") for k, v in keep.items()})
    for k, v in res.items():
        print(k, json.dumps(v)[:1500])


if __name__ == "__main__":
    main()
