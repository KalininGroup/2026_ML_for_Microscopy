"""Segment Nanosurf WaveMode NMA scans into materials and lamellae, with a confidence map.

Command line:  python segment_wavemode.py output_folder scan1.nhf [scan2.nhf ...]
In a notebook: from segment_wavemode import segment, figure
               r = segment("scan.nhf"); figure(r)

Needs nhf_to_images.py and calibration.json beside this file, and the packages in requirements.txt.

Step 1  MATERIALS   k-means (k = 2) on the unloading slope: stiff domains vs matrix
Step 2  RESPONSE    inside the matrix, an oriented FFT band-pass and a Sato ridge filter look for thin bright lines
Step 3  CONFIDENCE  both responses -> probability that a pixel is lamella, calibrated on hand-labelled patches
Step 4  CHECK       the same steps on the backward pass; a real feature is in the same place in both
"""
import csv
import json
import re
import sys
import warnings
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from scipy.ndimage import binary_dilation, gaussian_filter
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.filters import sato
from skimage.measure import label, regionprops
from sklearn.cluster import KMeans
from sklearn.metrics import cohen_kappa_score, silhouette_score

from nhf_to_images import M, N, calibrate, channel, features, force, image, level, load_free_wave

# ---- Settings you may want to change -------------------------------------------------------------
LIKELY = 0.4               # confidence above which a pixel is mapped as lamella (best match to the hand labels)
POSSIBLE = 0.2             # confidence above which it is shown as "possible lamella"
BAND_NM = (30, 120)        # wavelength range of the lamella hump in the FFT spectrum
RIM_UM = 0.07              # ring around stiff domains left unclassified
MAX_PIXEL_NM = 60          # coarser scans than this: lamella search skipped
N_ANGLES = 16              # directions of the FFT filters over 180 degrees
PAD = 48                   # mirrored border, because an FFT treats opposite edges as joined
COL = {"matrix": "#f2a65a", "possible": "#cf93b8", "lamella": "#7a1f5c", "stiff": "#1f5fa8", "edge": "#d9d9d9"}
PHASES = ["matrix", "possible", "lamella", "stiff", "edge"]        # codes 0-4 in the saved phase map
CALIBRATION = Path(__file__).with_name("calibration.json")


# ---- Maps from the raw waveforms -----------------------------------------------------------------
def load_maps(path, direction="Forward", cache=None):
    """Topography and four numbers per pixel from its force curve. Cached, because this is the slow part."""
    npz = Path(cache) / f"{Path(path).stem}_{direction.lower()}.npz" if cache else None
    if npz and npz.exists():
        return dict(np.load(npz))
    with h5py.File(path, "r") as h:
        g = h["group_0000"]
        a = g.attrs
        seg = next(s for s in g.values() if isinstance(s, h5py.Group) and s.attrs.get("segment_name") == direction)
        waves = channel(seg, "Fast In Deflection (16bit)")
        if waves.size != N * N * M:
            raise ValueError(f"{Path(path).name}: expected {N}x{N} pixels with {M} samples each. For other sizes use on_the_fly_analysis.")
        sens, k = a["spm_probe_calibration_deflection_sensitivity"], a["spm_probe_calibration_spring_constant"]
        window = np.r_[int(a["wavemode_baseline_window_begin"] * M) + 1:M, 0:int(a["wavemode_baseline_window_end"] * M)]
        z_free = load_free_wave(g, window)
        dz = np.roll(z_free, -1) - z_free
        us = 1e6 / (a["wavemode_frequency"] * M)                                   # microseconds per sample
        out = {m: np.empty(N * N) for m in ("adhesion", "slope", "energy_loss", "release_time")}
        for row in range(0, N, 32):
            p = slice(row * N, (row + 32) * N)
            f = force(calibrate(waves, waves[p.start * M:p.stop * M]).reshape(-1, M), z_free, window, sens, k)
            out["adhesion"][p], out["slope"][p], _ = features(f, z_free, k)
            out["energy_loss"][p] = -(f * dz).sum(1)                               # loop area of force against free-wave position
            low = f[:, 340:600].argmin(1) + 340
            let_go = (np.arange(M) > low[:, None]) & (f > f[np.arange(len(f)), low][:, None] / 2)
            out["release_time"][p] = np.where(let_go.any(1), let_go.argmax(1), low) * us
        x = image(seg, "Position X")
        R = {m: v.reshape(N, N) for m, v in out.items()}
        R.update(adhesion=R["adhesion"] * 1e9, energy_loss=R["energy_loss"] * 1e18,        # nN, aJ
                 topo=level(image(seg, "Topography")) * 1e9, zin=image(seg, "Z-Controller In") * 1e3,
                 width=abs(x[:, -1].mean() - x[:, 0].mean()) * 1e6 * N / (N - 1),           # measured by the position sensor
                 height=float(a["rect_axis_range"][1]) * 1e6)
    if npz:
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, **R)
    return R


def fill(m):
    return np.where(np.isfinite(m), m, np.nanmedian(m))


def row_drift(m, matrix):
    """Offset of each scan line, measured on matrix pixels only so big domains do not bias it."""
    row = np.nanmedian(np.where(matrix, m, np.nan), axis=1)
    ok = (matrix.sum(1) > 60) & np.isfinite(row)
    return np.interp(np.arange(len(m)), np.flatnonzero(ok), row[ok])[:, None]


# ---- Step 1: materials ---------------------------------------------------------------------------
def cluster(m, k=2):
    """k-means on one map; labels ordered from lowest to highest value. Also returns how well the groups separate."""
    x = gaussian_filter(fill(m), 1).ravel()
    x = ((x - x.mean()) / x.std())[:, None]
    s = np.random.default_rng(0).choice(x.size, 40000, replace=False)
    model = KMeans(k, n_init=4, random_state=0).fit(x[s])
    lab = np.argsort(np.argsort(model.cluster_centers_[:, 0]))[model.predict(x)]
    return lab.reshape(m.shape), silhouette_score(x[s[:6000]], lab[s[:6000]])


def segment_materials(R):
    """Stiff domains, and the slope map with scan-line drift removed."""
    stiff = cluster(R["slope"])[0] == 1
    u = gaussian_filter(fill(R["slope"]), 0.7)
    return stiff, u - row_drift(u, ~stiff) + np.median(u[~stiff])


def small_particles(u, local, pixel_um):
    """Round stiff particles. Not counted as a material, but kept out of the lamella search."""
    big, tiny = np.zeros(u.shape, bool), np.zeros(u.shape, bool)
    smallest = 12
    if pixel_um > 0.02:
        # At 20 µm a particle is only 2-4 pixels wide. It curves down in every direction; a lamella only across its width.
        smallest = 5
        along, across = hessian_matrix_eigvals(hessian_matrix(u, sigma=1.2, order="rc", use_gaussian_derivatives=False))
        tiny = binary_dilation((along < -0.006) & (along < 0.5 * across), iterations=2)
    for t in (0.08, 0.14, 0.22):
        for p in regionprops(label(local > t)):
            if smallest < p.area < 900 and p.solidity > 0.88 and p.eccentricity < 0.85:
                big[tuple(p.coords.T)] = True
    return big, tiny


def excluded(stiff, u, pixel_um):
    """Pixels left out of the lamella search: stiff domains and particles, plus a thin ring around them."""
    local = gaussian_filter(u, 1) - gaussian_filter(u, 10)
    big, tiny = small_particles(u, local, pixel_um)
    return binary_dilation(stiff | big, iterations=max(3, round(RIM_UM / pixel_um))) | tiny


# ---- Step 2: FFT and ridge responses -------------------------------------------------------------
def inpaint(m, mask):
    """Replace masked domains by their surroundings, so their edges do not ring in the FFT."""
    w = (~mask).astype(float)
    near = gaussian_filter(m * w, 6) / np.maximum(gaussian_filter(w, 6), 1e-9)
    far = gaussian_filter(m * w, 60) / np.maximum(gaussian_filter(w, 60), 1e-9)
    return np.where(mask, np.where(gaussian_filter(w, 6) > 1e-3, near, far), m)


def oriented_fft(m, dx, dy, wavelength_um):
    """Band-pass in wavelength AND direction, then keep the strongest direction at each pixel."""
    m = np.pad(m, PAD, mode="reflect")
    fx, fy = np.meshgrid(np.fft.fftfreq(m.shape[1], dx), np.fft.fftfreq(m.shape[0], dy))      # cycles per µm
    fr, angle = np.hypot(fx, fy), np.arctan2(fy, fx)
    fr[0, 0] = 1e-9
    F = np.fft.fft2(m - m.mean()) * np.exp(-np.log(fr * wavelength_um) ** 2 / (2 * 0.55 ** 2))
    F[0, 0] = 0
    best = np.full(m.shape, -np.inf)
    for t in np.arange(N_ANGLES) * np.pi / N_ANGLES:
        d = np.angle(np.exp(2j * (angle - t))) / 2
        best = np.maximum(best, np.fft.ifft2(F * np.exp(-d ** 2 / (2 * np.deg2rad(12) ** 2))).real)
    return best[PAD:-PAD, PAD:-PAD]


def responses(clean, dx, dy, setting):
    """Both line detectors on a slope map whose domains have been inpainted. Units: slope / k."""
    return (oriented_fft(clean, dx, dy, setting["fft_wavelength_um"]),
            sato(clean, sigmas=[setting["sato_sigma_um"] / np.sqrt(dx * dy)], black_ridges=False))


# ---- Step 3: confidence --------------------------------------------------------------------------
def to_features(fft, ridge):
    return np.log(np.maximum(np.stack([fft, ridge], -1), 5e-4))


def confidence_from(fft, ridge, setting):
    """Share of hand-labelled pixels with this response that were lamella (logistic calibration)."""
    return 1 / (1 + np.exp(-(to_features(fft, ridge) @ np.array(setting["weights"]) + setting["offset"])))


def pick_calibration(pixel_um, path=CALIBRATION):
    """Calibration made at the pixel size closest to this scan's."""
    return min(json.loads(Path(path).read_text(encoding="utf-8"))["settings"], key=lambda s: abs(np.log(s["pixel_um"] / pixel_um)))


def clean_map(confidence, level_, mask, pixel_um):
    """Threshold, then drop specks and flat streaks that follow single scan lines."""
    found = (confidence >= level_) & ~mask
    for p in regionprops(label(found, connectivity=2)):
        r0, c0, r1, c1 = p.bbox
        if p.area < (20 if pixel_um < 0.02 else 4) or (r1 - r0 <= 3 and c1 - c0 >= 15):
            found[tuple(p.coords.T)] = False
    return found


def segment_maps(R):
    """Steps 1 to 3 on one set of maps."""
    w, h = float(R["width"]), float(R["height"])
    dx, dy = w / N, h / N
    pixel = np.sqrt(dx * dy)
    stiff, u = segment_materials(R)
    r = dict(R, stiff=stiff, slope_clean=u, mask=excluded(stiff, u, pixel), width=w, height=h, pixel_nm=1000 * pixel)
    r["lamella"] = r["possible"] = r["confidence"] = r["fft"] = r["sato"] = None
    if 1000 * pixel <= MAX_PIXEL_NM:
        s = pick_calibration(pixel)
        r["calibrated_at_nm"] = 1000 * s["pixel_um"]
        r["fft"], r["sato"] = responses(inpaint(u, r["mask"]), dx, dy, s)
        r["confidence"] = np.where(r["mask"], 0, confidence_from(r["fft"], r["sato"], s))
        r["lamella"] = clean_map(r["confidence"], LIKELY, r["mask"], pixel)
        r["possible"] = clean_map(r["confidence"], POSSIBLE, r["mask"], pixel) & ~r["lamella"]
    return r


def spectrum(m, mask, width, height):
    """FFT power of the matrix texture against wavelength (nm), ignoring the axes where scan stripes live."""
    m = inpaint(m, mask)
    m = (m - gaussian_filter(m, 12)) * np.outer(np.hanning(N), np.hanning(N))
    fx, fy = np.meshgrid(np.fft.fftfreq(N, width / N), np.fft.fftfreq(N, height / N))
    fr, P = np.hypot(fx, fy), np.abs(np.fft.fft2(m)) ** 2 / N ** 2
    ok = (np.abs(fx) > 3 / width) & (np.abs(fy) > 3 / height)
    edges = np.geomspace(7.5 / width, N / width / 2, 28)
    power = np.array([P[(fr >= lo) & (fr < hi) & ok].mean() for lo, hi in zip(edges[:-1], edges[1:])])
    f = np.sqrt(edges[1:] * edges[:-1])
    return 1000 / f, power * f ** 2


# ---- Step 4: agreement between scan directions ---------------------------------------------------
def agreement(a, b, shifts=range(-4, 5)):
    """Cohen's kappa between two maps: 1 = identical, 0 = no better than chance. Allows a small sideways offset."""
    if not a.any() or not b.any():
        return np.nan
    return max(cohen_kappa_score(a[:, 4:-4].ravel(), np.roll(b, s, 1)[:, 4:-4].ravel()) for s in shifts)


# ---- Everything for one file ---------------------------------------------------------------------
def segment(path, cache=None, backward=True):
    """Returns the forward-scan maps and masks, plus r["summary"] with the numbers for the table."""
    r = segment_maps(load_maps(path, "Forward", cache))
    m = re.search(r"_([\d.]+)deg_(\d{4}-\d\d-\d\d_\d\d-\d\d)", str(path))
    r["name"] = f"{float(m[1]):.1f}deg_{m[2]}" if m else Path(path).stem
    stiff, mask = r["stiff"], r["mask"]
    matrix = ~mask
    sil = {k: cluster(r["slope_clean"], k)[1] for k in (2, 3, 4)}                 # do 2, 3 or 4 stiffness groups separate best?
    materials = max(sil, key=sil.get) if stiff.mean() > 0.002 else 1
    s = dict(scan=r["name"], size_um=f"{r['width']:.1f}x{r['height']:g}", pixel_nm=r["pixel_nm"], materials=materials,
             stiff_area_pct=100 * stiff.mean(), **{f"silhouette_k{k}": v for k, v in sil.items()})
    groups = {"stiff": stiff, "matrix": matrix}
    if r["lamella"] is None:
        s["mechanical_phases"] = "pixels too coarse"
    else:
        lam = r["lamella"]
        s.update(mechanical_phases=materials + int(lam.sum() > 0.1 * matrix.sum()),
                 lamella_pct_of_matrix=100 * lam.sum() / matrix.sum(),
                 possible_pct_of_matrix=100 * r["possible"].sum() / matrix.sum())
        if lam.sum() > 200:
            groups = {"stiff": stiff, "lamella": lam, "matrix": matrix & ~lam & ~r["possible"]}
    if backward:
        b = segment_maps(load_maps(path, "Backward", cache))
        s["repeat_materials"] = agreement(stiff, b["stiff"])
        if r["lamella"] is not None:
            s["repeat_lamella"] = agreement(r["lamella"], b["lamella"])
    for q in ("slope", "adhesion", "energy_loss", "release_time"):
        flat = r["slope_clean"] if q == "slope" else fill(r[q]) - row_drift(fill(r[q]), matrix) + np.median(fill(r[q])[matrix])
        s.update({f"{q}_{g}": np.median(flat[v]) for g, v in groups.items()})
    r["summary"] = s
    return r


def phase_map(r):
    p = np.zeros(r["stiff"].shape, np.uint8)
    if r["lamella"] is not None:
        p[r["possible"]], p[r["lamella"]] = 1, 2
        p[r["mask"]] = 4
    p[r["stiff"]] = 3
    return p


def figure(r):
    """Eight panels: inputs on top, how the lamellae were found below."""
    w, h, s = r["width"], r["height"], r["summary"]
    fig, ax = plt.subplots(2, 4, figsize=(24, 11.5), layout="constrained")

    def show(a, d, title, cmap, lim, bar=None):
        im = a.imshow(d, origin="lower", extent=[0, w, 0, h], cmap=cmap, vmin=lim[0], vmax=lim[1], interpolation="nearest")
        a.set_title(title, fontsize=14)
        a.set(xlabel="x (µm)", ylabel="y (µm)")
        if bar is not None:
            fig.colorbar(im, ax=a, shrink=.85, label=bar)
        return im
    u, free = r["slope_clean"], ~r["mask"]
    lo, hi = np.percentile(u[free], [1, 99])
    show(ax[0, 0], r["topo"], "Topography", "afmhot", np.percentile(r["topo"], [1, 99]), "nm")
    show(ax[0, 1], u, "Slope / k, drift removed", "gray", (lo, max(hi, lo + .08)), "slope / k (uncalibrated)")
    show(ax[0, 2], r["stiff"], f"1. Materials: {s['stiff_area_pct']:.1f}% stiff domains", ListedColormap([COL["matrix"], COL["stiff"]]), (0, 1))
    if r["lamella"] is None:
        for a in (ax[0, 3], *ax[1, :3]):
            a.axis("off")
        ax[0, 3].text(.5, .5, f"{r['pixel_nm']:.0f} nm pixels are too coarse\nto look for lamellae", ha="center", va="center", fontsize=15, transform=ax[0, 3].transAxes)
    else:
        show(ax[0, 3], phase_map(r), f"4. Phases: lamellae {s['lamella_pct_of_matrix']:.1f}% of matrix", ListedColormap([COL[p] for p in PHASES]), (0, 4))
        names = {"stiff": "stiff domain", "lamella": f"lamella (confidence ≥ {100 * LIKELY:.0f}%)", "possible": f"possible lamella ({100 * POSSIBLE:.0f}–{100 * LIKELY:.0f}%)", "matrix": "matrix", "edge": "edge or particle, not classified"}
        ax[0, 3].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COL[c], label=t) for c, t in names.items()], loc="upper center", bbox_to_anchor=(.5, -.09), ncol=2, frameon=False, fontsize=11)
        top = 0.03 if r["pixel_nm"] < 20 else 0.02
        show(ax[1, 0], np.where(free, r["fft"], 0), "2a. Oriented FFT response", "magma", (0, top), "slope / k")
        show(ax[1, 1], np.where(free, r["sato"], 0), "2b. Sato ridge response", "magma", (0, top * .7), "slope / k")
        show(ax[1, 2], r["confidence"], "3. Confidence that a pixel is lamella" + (f"\n(white line: {100 * LIKELY:.0f}%)" if r["pixel_nm"] < 20 else ""), "magma", (0, 1), "probability")
        if r["lamella"].any() and r["pixel_nm"] < 20:                              # at 20 µm the outlines would hide the map
            ax[1, 2].contour((np.arange(N) + .5) / N * w, (np.arange(N) + .5) / N * h, r["lamella"], [.5], colors="w", linewidths=.35)
    wave, power = spectrum(r["zin"], r["mask"], w, h)
    ax[1, 3].axvspan(*BAND_NM, color="#888780", alpha=.15, lw=0)
    ax[1, 3].loglog(wave, power, lw=2.5, color=COL["stiff"])
    ax[1, 3].set(xlabel="wavelength (nm)", ylabel="FFT power × f² (arb.)")
    note = f"pixels resolve only above {2 * r['pixel_nm']:.0f} nm" if 2 * r["pixel_nm"] > BAND_NM[0] else "where lamellae appear"
    ax[1, 3].set_title(f"FFT of the matrix texture (Z-controller)\ngrey: {BAND_NM[0]}–{BAND_NM[1]} nm, {note}", fontsize=14)
    ax[1, 3].grid(alpha=.25, which="both")
    rep = "" if np.isnan(s.get("repeat_lamella", np.nan)) else f"   |   lamella agreement with backward pass: {s['repeat_lamella']:.2f}"
    fig.suptitle(f"{r['name']}   |   materials: {s['materials']}   |   mechanical phases: {s['mechanical_phases']}{rep}", fontsize=17)
    return fig


def overview(results):
    """All phase maps side by side, and the FFT spectra of the scans that resolve lamellae."""
    cols = 4
    rows = int(np.ceil((len(results) + 1) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(6.2 * cols, 6.3 * rows), layout="constrained", squeeze=False)
    for a, (i, r) in zip(ax.ravel(), enumerate(results, 1)):
        s = r["summary"]
        a.imshow(r["phases"], origin="lower", extent=[0, r["width"], 0, r["height"]], cmap=ListedColormap([COL[p] for p in PHASES]), vmin=0, vmax=4, interpolation="nearest")
        a.set_title(f"{i}.  {r['name'].replace('_', ', ')}\nstiff {s['stiff_area_pct']:.0f}%, lamellae {s.get('lamella_pct_of_matrix', np.nan):.1f}% of matrix", fontsize=14)
        a.set(xlabel="x (µm)", ylabel="y (µm)")
    for a in ax.ravel()[len(results):]:
        a.axis("off")
    a = ax.ravel()[-1]
    a.axis("on")
    a.axvspan(*BAND_NM, color="#888780", alpha=.15, lw=0)
    lines = [r for r in results if 2 * r["pixel_nm"] < BAND_NM[0]] or results
    for r, colour, dash in zip(lines, ["#7a1f5c", "#1f5fa8", "#d0569a", "#6fa8dc", "#444441", "#b5560f"], ["-", "-", "--", "--", ":", ":"]):
        a.loglog(*r["spectrum"], lw=2.2, color=colour, ls=dash, label=r["name"].split("_")[0] + ", " + r["name"][-16:-6] + " " + r["name"][-5:])
    a.set(xlabel="wavelength (nm)", ylabel="FFT power × f² (arb.)")
    a.set_title(f"FFT of the matrix texture\ngrey: {BAND_NM[0]}–{BAND_NM[1]} nm, where lamellae appear", fontsize=14)
    a.grid(alpha=.25, which="both")
    a.legend(frameon=False, fontsize=11)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=COL[c], label=t) for c, t in (("stiff", "stiff domain"), ("lamella", f"lamella (confidence ≥ {100 * LIKELY:.0f}%)"), ("possible", f"possible lamella ({100 * POSSIBLE:.0f}–{100 * LIKELY:.0f}%)"), ("matrix", "matrix"), ("edge", "edge or particle, not classified"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=14)
    return fig


def write_table(rows, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows({k: f"{v:.4g}" if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows)


def main(out, paths):
    plt.switch_backend("Agg")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, small = [], []
    for p in sorted(paths, key=lambda p: re.sub(r".*deg_", "", str(p))):             # by date and time
        r = segment(p, cache=out / "cache")
        rows.append(r["summary"])
        fig = figure(r)
        fig.savefig(out / f"segmentation_{r['name']}.png", dpi=80)
        plt.close(fig)
        keep = dict(phases=phase_map(r), slope_clean=r["slope_clean"].astype(np.float32), width_um=r["width"], height_um=r["height"], phase_names=PHASES)
        if r["confidence"] is not None:
            keep["lamella_confidence"] = r["confidence"].astype(np.float32)
        np.savez_compressed(out / f"labels_{r['name']}.npz", **keep)
        small.append(dict(name=r["name"], summary=r["summary"], phases=phase_map(r), width=r["width"], height=r["height"], pixel_nm=r["pixel_nm"],
                          spectrum=spectrum(r["zin"], r["mask"], r["width"], r["height"])))
        lam = rows[-1].get("lamella_pct_of_matrix")
        print(f"{r['name']}: {rows[-1]['materials']} materials, {rows[-1]['stiff_area_pct']:.1f}% stiff" + (f", lamellae {lam:.1f}% of matrix" if lam is not None else ""), flush=True)
    write_table(rows, out / "segmentation_summary.csv")
    overview(small).savefig(out / "overview_all_scans.png", dpi=75)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2:])
