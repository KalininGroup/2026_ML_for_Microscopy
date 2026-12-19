"""
movie_regions.py -- pick and annotate one region per movie at 9.2 mW (zero-based frame 78, pulse 78
of the 76-80 block, from data/movie-frame-pulse-map.csv).

Needs the two published movies (nn1c00571_si_002.mp4 = S1 graphene, nn1c00571_si_003.mp4 = S2 MoSe2)
in ./movies/ or a folder given with --movies, plus ffmpeg on PATH.

Region choice is automatic, so it is not hand-picked:
  S1 (graphene): the 128 px tile whose FFT has the most *directional* power in the 0.55-0.85 nm band
                 (coherent layer fringes; the amorphous film gives an isotropic ring at the same spacing).
                 A line profile across the fringes gives the spacing, like the worked example.
  S2 (MoSe2):    the 128 px tile with the most power in the 0.22-0.32 nm band (in-plane lattice fringes).
Scale is read from each frame's scale bar (5 nm in S1, 10 nm in S2).
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
MOVIES = {"S1": ("nn1c00571_si_002.mp4", "graphene", 5.0), "S2": ("nn1c00571_si_003.mp4", "MoSe2", 10.0)}
TILE = 128


def frame_for_power(movie_id, power_mW=9.2, which="middle"):
    with open(os.path.join(HERE, "data", "movie-frame-pulse-map.csv")) as fh:
        rows = [r for r in csv.DictReader(fh)
                if r["movie_id"] == movie_id and r["power_label_mW"] and abs(float(r["power_label_mW"]) - power_mW) < 1e-6]
    idx = sorted(int(r["frame_index_0_based"]) for r in rows)
    return idx[len(idx) // 2] if which == "middle" else idx[0], idx


def grab(movie_path, n):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", movie_path, "-vf", f"select=eq(n\\,{n})",
                          "-vsync", "0", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         check=True, capture_output=True).stdout
    from io import BytesIO
    return np.array(Image.open(BytesIO(out)).convert("RGB"))


def scale_nm_per_px(rgb, bar_nm):
    best = 0
    for y in range(rgb.shape[0] - 40, rgb.shape[0]):
        row = rgb[y].min(1) > 230
        x = int(np.argmax(row[:60]))
        if not row[x]:
            continue
        n = 0
        while x + n < row.size and row[x + n]:
            n += 1
        best = max(best, n)
    return bar_nm / best, best


def tile_spectrum(tile, px):
    win = np.outer(np.hanning(tile.shape[0]), np.hanning(tile.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2((tile - tile.mean()) * win))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(tile.shape[0], px))
    fy, fx = np.meshgrid(f, f, indexing="ij")
    return F, np.hypot(fx, fy), np.arctan2(fy, fx)


def score_tiles(gray, px, band, directional):
    H, W = gray.shape
    best = None
    for y in range(90, H - TILE - 70, 16):   # skip the power label and scale bar
        for x in range(20, W - TILE - 20, 16):
            F, k, ang = tile_spectrum(gray[y:y + TILE, x:x + TILE], px)
            m = (k > 1 / band[1]) & (k < 1 / band[0])
            if directional:
                bins = np.linspace(-np.pi, np.pi, 37)
                h = np.array([F[m & (ang >= bins[i]) & (ang < bins[i + 1])].sum() for i in range(36)])
                h = h[:18] + h[18:]                       # Friedel symmetry
                s = h.max() / h.mean()
            else:
                s = F[m].sum() / F[(k > 0.5) & (k < 1 / band[1])].sum()
            if best is None or s > best[0]:
                best = (s, x, y)
    return best


def dominant_spacing(tile, px, band):
    F, k, ang = tile_spectrum(tile, px)
    m = (k > 1 / band[1]) & (k < 1 / band[0])
    i = np.argmax(np.where(m, F, 0))
    return 1 / k.flat[i], ang.flat[i]


def line_profile(gray, x0, y0, angle, length_px, px, width=9):
    """Profile through tile centre along the fringe normal (angle of the FFT peak)."""
    t = np.arange(-length_px / 2, length_px / 2)
    ux, uy = np.cos(angle), np.sin(angle)
    vx, vy = -uy, ux
    vals = []
    for s in t:
        acc = []
        for o in np.arange(-(width // 2), width // 2 + 1):
            xx, yy = x0 + s * ux + o * vx, y0 + s * uy + o * vy
            acc.append(gray[int(round(yy)), int(round(xx))])
        vals.append(np.mean(acc))
    return t * px, np.array(vals), (x0 - t[0] * -ux, y0 - t[0] * -uy, ux, uy)


def peaks_1d(y, min_sep):
    from scipy.signal import find_peaks
    idx, _ = find_peaks(y, distance=min_sep)
    return idx


def annotate(movie_dir, outdir):
    os.makedirs(outdir, exist_ok=True)
    results = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), gridspec_kw={"height_ratios": [3, 1.3]})
    for col, (mid, (fname, sub, bar_nm)) in enumerate(MOVIES.items()):
        n, block = frame_for_power(mid)
        rgb = grab(os.path.join(movie_dir, fname), n)
        px, bar_px = scale_nm_per_px(rgb, bar_nm)
        gray = rgb.astype(float).mean(2)
        if mid == "S1":
            band, directional = (0.55, 0.85), True
        else:
            band, directional = (0.22, 0.32), False
        s, x, y = score_tiles(gray, px, band, directional)
        tile = gray[y:y + TILE, x:x + TILE]
        d_fft, ang = dominant_spacing(tile, px, band)
        ax = axes[0, col]
        ax.imshow(rgb)
        ax.add_patch(Rectangle((x, y), TILE, TILE, fill=False, ec="#ffcc00", lw=2.5))
        ax.set_title(f"Movie {mid} (WSe$_2$ on {sub}), frame {n} (pulse {n}), 9.2 mW, 10 ms\n"
                     f"scale {px:.4f} nm/px from {bar_nm:g} nm bar ({bar_px} px)", fontsize=10)
        ax.axis("off")
        res = dict(frame=n, block_frames=block, nm_per_px=px, tile_xy=(x, y), tile_px=TILE,
                   score=float(s), fft_spacing_nm=float(d_fft))
        ax2 = axes[1, col]
        if mid == "S1":
            L = TILE * 0.9
            dist, prof, _ = line_profile(gray, x + TILE / 2, y + TILE / 2, ang, L, px)
            sm = np.convolve(prof, np.ones(3) / 3, mode="same")
            # fringes are dark in this contrast: use minima
            pk = peaks_1d(-sm, min_sep=max(3, int(0.5 / px)))
            pos = dist[pk]
            sp = np.diff(pos)
            res.update(profile_peak_positions_nm=pos.round(2).tolist(), spacings_nm=sp.round(2).tolist(),
                       mean_spacing_nm=float(sp.mean()) if sp.size else None)
            ax2.plot(dist - dist[0], sm, color="#333")
            for p in pk:
                ax2.axvline(dist[p] - dist[0], color="#cc8800", lw=0.8)
            ax2.set_title(f"Line profile across fringes: spacings {', '.join(f'{v:.2f}' for v in sp)} nm "
                          f"(mean {sp.mean():.2f} nm)", fontsize=9)
            ax2.set_xlabel("position along line (nm)"); ax2.set_ylabel("intensity")
            ux, uy = np.cos(ang), np.sin(ang)
            ax.plot([x + TILE / 2 - ux * L / 2, x + TILE / 2 + ux * L / 2],
                    [y + TILE / 2 - uy * L / 2, y + TILE / 2 + uy * L / 2], color="#00e0ff", lw=1.5)
        else:
            g0 = grab(os.path.join(movie_dir, fname), 0).astype(float).mean(2)     # pre-pulse control, same tile
            kb = np.linspace(1.5, 6.0, 120); kc = 0.5 * (kb[1:] + kb[:-1])
            for img, lab, c in ((g0, "frame 0 (0 mW, pre-pulse control)", "#999"), (gray, f"frame {n} (9.2 mW)", "#333")):
                F, k, _ = tile_spectrum(img[y:y + TILE, x:x + TILE], px)
                rad = np.array([F[(k >= kb[i]) & (k < kb[i + 1])].mean() for i in range(kb.size - 1)])
                ax2.semilogy(1 / kc, rad * kc ** 2, color=c, label=lab)
            ax2.axvline(0.285, color="#3366cc", ls="--", lw=1, label="MoSe$_2$/WSe$_2$ {100} 0.285 nm")
            ax2.legend(fontsize=7)
            ax2.set_title(f"Boxed tile FFT: peak {d_fft:.3f} nm on the bar scale. The same lattice is present pre-pulse\n"
                          f"(MoSe$_2$ substrate) -> bar scale reads ~11 % small; not evidence of new WSe$_2$ by itself",
                          fontsize=8.5)
            ax2.set_xlabel("spacing (nm)"); ax2.set_ylabel("power × k²")
        if mid == "S1":
            label = f"(002)-type layer fringes\nprofile spacing {np.median(sp):.2f} nm (bar scale, ±11 %)"
        else:
            label = f"hexagonal lattice fringes, d = {d_fft:.3f} nm (bar)\n= MoSe$_2$ {{100}}; also in frame 0"
        ax.text(x + TILE / 2, y + TILE + 8, label, color="#ffcc00", fontsize=10, va="top", ha="center",
                bbox=dict(fc="black", alpha=0.55, lw=0))
        results[mid] = res
    fig.tight_layout()
    path = os.path.join(outdir, "movie_regions_9p2mW.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return results, path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies", default=os.path.join(HERE, "movies"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures"))
    a = ap.parse_args()
    r, p = annotate(a.movies, a.out)
    print(p)
    for k, v in r.items():
        print(k, v)


# ======================================================================================
# All-frame structural traces with pre-pulse / low-power controls (added after review)
# ======================================================================================
def read_frames(movie_path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", movie_path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         check=True, capture_output=True).stdout
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", movie_path], check=True, capture_output=True, text=True).stdout
    w, h = map(int, probe.strip().split(","))
    return np.frombuffer(out, np.uint8).reshape(-1, h, w).astype(float)


def frame_powers(movie_id):
    with open(os.path.join(HERE, "data", "movie-frame-pulse-map.csv")) as fh:
        rows = [r for r in csv.DictReader(fh) if r["movie_id"] == movie_id]
    rows.sort(key=lambda r: int(r["frame_index_0_based"]))
    return np.array([float(r["power_label_mW"]) for r in rows])


def full_spectrum(img, px, n=512, y0=90, x0=80):
    c = img[y0:y0 + n, x0:x0 + n]; c = c - c.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(c * np.outer(np.hanning(n), np.hanning(n))))) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(n, px)); KY, KX = np.meshgrid(k, k, indexing="ij")
    return F, np.hypot(KX, KY), np.degrees(np.arctan2(KY, KX))


def mose2_traces(frames, px):
    """S2: the MoSe2 substrate lattice is visible as sharp hexagonal spots already in frame 0 (pre-pulse).
    Use it as an internal scale standard (MoSe2 d100 = 0.285 nm, a = 0.329 nm) and split the 0.25 nm-band
    signal into (i) the aligned spot set (substrate + epitaxial WSe2, indistinguishable here) and
    (ii) the off-spot ring (randomly oriented in-plane crystallites)."""
    F0, K, A = full_spectrum(frames[0], px)
    band = (K > 1 / 0.30) & (K < 1 / 0.21)
    i = np.argmax(np.where(band, F0, 0))
    d_meas, ang0 = 1 / K.flat[i], A.flat[i]
    dirs = [(ang0 + 60 * j + 180) % 360 - 180 for j in range(6)]
    near = np.zeros_like(band)
    for d in dirs:
        near |= np.abs((A - d + 180) % 360 - 180) < 12
    ring_band = (K > 1 / (d_meas * 1.10)) & (K < 1 / (d_meas * 0.90))
    ref = ((K > 1 / 0.40) & (K < 1 / 0.32)) | ((K > 1 / 0.20) & (K < 1 / 0.18))
    spots, ring = [], []
    for fr in frames:
        F, _, _ = full_spectrum(fr, px)
        b = np.median(F[ref])
        spots.append(np.percentile(F[ring_band & near], 99.5) / b)
        ring.append(F[ring_band & ~near].mean() / b)
    return dict(d_measured_nm=float(d_meas), spot_angle_deg=float(ang0), scale_correction=0.285 / d_meas,
                spots=np.array(spots), ring=np.array(ring))


def graphene_traces(frames, px, ctrl):
    """S1: (002) layer fringes (0.55-0.85 nm, coherent = directional) and in-plane ring (0.24-0.30 nm).
    Fringe metric = fraction of 128 px tiles whose directional score exceeds the 99th percentile of the
    control frames' tiles (frames in `ctrl`)."""
    def tile_scores(fr):
        out = []
        for y in range(90, fr.shape[0] - TILE - 70, 32):
            for x in range(20, fr.shape[1] - TILE - 20, 32):
                F, k, ang = tile_spectrum(fr[y:y + TILE, x:x + TILE], px)
                m = (k > 1 / 0.85) & (k < 1 / 0.55)
                bins = np.linspace(-np.pi, np.pi, 37)
                h = np.array([F[m & (ang >= bins[i]) & (ang < bins[i + 1])].sum() for i in range(36)])
                h = h[:18] + h[18:]
                out.append(h.max() / h.mean())
        return np.array(out)
    scores = [tile_scores(fr) for fr in frames]
    thr = np.percentile(np.concatenate([scores[i] for i in ctrl]), 99)
    frac = np.array([(s > thr).mean() for s in scores])
    ring = []
    for fr in frames:
        F, K, _ = full_spectrum(fr, px)
        ref = ((K > 1 / 0.40) & (K < 1 / 0.32)) | ((K > 1 / 0.21) & (K < 1 / 0.19))
        ring.append(F[(K > 1 / 0.30) & (K < 1 / 0.24)].mean() / np.median(F[ref]))
    return dict(fringe_tile_fraction=frac, threshold=float(thr), ring=np.array(ring))


def onset(power, y, ctrl, k=3, nsig=3):
    """First power at which y stays above the control band (mean + nsig*sd of ctrl frames) for k frames."""
    mu, sd = y[ctrl].mean(), y[ctrl].std(ddof=1)
    above = y > mu + nsig * sd
    for i in range(len(y) - k + 1):
        if i not in ctrl and above[i:i + k].all():
            return float(power[i]), int(i), float(mu + nsig * sd)
    return None, None, float(mu + nsig * sd)


def traces(movie_dir, outdir, ctrl_max_mW=2.6):
    """Controls: frame 0 (pre-pulse, 0 mW) plus the low-power frames up to ctrl_max_mW. Treating those low-power
    frames as structurally unchanged is an ASSUMPTION (Fig. S8 shows diffuse amorphous rings up to 5.4 mW on MoSe2)."""
    res = {}
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
    for ax, (mid, (fname, sub, bar_nm)) in zip(axes, MOVIES.items()):
        frames = read_frames(os.path.join(movie_dir, fname))
        P = frame_powers(mid)[:len(frames)]
        px, _ = scale_nm_per_px(np.stack([frames[0]] * 3, -1), bar_nm)
        for fr in frames:                                   # mask overlays
            fr[:70, 480:] = fr[70:200, :].mean(); fr[600:, :360] = fr[400:600, :].mean()
        ctrl = [i for i in range(len(P)) if P[i] <= ctrl_max_mW]
        if mid == "S2":
            t = mose2_traces(frames, px)
            series = {"aligned hexagonal spots (substrate + epitaxial)": t["spots"] / t["spots"][ctrl].mean(),
                      "off-spot ring (random in-plane crystallites)": t["ring"] / t["ring"][ctrl].mean()}
            info = {k: v for k, v in t.items() if not isinstance(v, np.ndarray)}
        else:
            t = graphene_traces(frames, px, ctrl)
            ff = t["fringe_tile_fraction"]
            series = {"(002) fringe tiles above control 99th pct (÷ control mean)": ff / max(ff[ctrl].mean(), 1e-3),
                      "in-plane 0.24-0.30 nm ring": t["ring"] / t["ring"][ctrl].mean()}
            info = {"fringe_threshold": t["threshold"]}
        on = {}
        for (name, y), c in zip(series.items(), ("#d0632a", "#2a7ab9")):
            o = onset(P, y, ctrl)
            on[name] = dict(onset_mW=o[0], onset_frame=o[1], control_threshold=o[2],
                            value_at_9p2=float(np.mean(y[(P > 9.15) & (P < 9.25)])),
                            control_mean=float(y[ctrl].mean()))
            ax.plot(np.arange(len(y)), y, color=c, lw=1.3,
                    label=f"{name}: onset {o[0] if o[0] is not None else 'none'} mW")
            ax.axhline(o[2], color=c, lw=0.7, ls=":")
        ax.axvspan(min(ctrl) - 0.5, max(ctrl) + 0.5, color="#ccc", alpha=0.5, label=f"controls (0–{ctrl_max_mW} mW)")
        i92 = np.where((P > 9.15) & (P < 9.25))[0]
        ax.axvspan(i92[0] - 0.5, i92[-1] + 0.5, color="#ffd27f", alpha=0.6, label="9.2 mW block")
        ax2 = ax.twinx(); ax2.step(np.arange(len(P)), P, where="mid", color="#999", lw=0.8); ax2.set_ylabel("power (mW)", color="#777")
        ax.set_title(f"Movie {mid} (WSe$_2$ on {sub}): structural proxies, every frame (MEASURED proxies, not phase fractions)", fontsize=9.5)
        ax.set_xlabel("frame (= pulse number)"); ax.set_ylabel("signal / control")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        res[mid] = dict(info, onsets=on, n_frames=len(frames), control_frames=ctrl)
    fig.tight_layout()
    path = os.path.join(outdir, "movie_traces_all_frames.png")
    fig.savefig(path, dpi=140); plt.close(fig)
    return res, path


# ======================================================================================
# Robustness of the onsets (registration, ROI size, control definition)
# ======================================================================================
def phase_corr_shift(a, b):
    """Integer-pixel translation of b relative to a by phase correlation (Kuglin & Hines; cf. Guizar-Sicairos 2008)."""
    Fa, Fb = np.fft.fft2(a - a.mean()), np.fft.fft2(b - b.mean())
    R = Fa * np.conj(Fb); R /= np.abs(R) + 1e-12
    c = np.abs(np.fft.ifft2(R))
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    H, W = a.shape
    dy = dy - H if dy > H // 2 else dy; dx = dx - W if dx > W // 2 else dx
    return dy, dx, float(c.max() / c.mean())


def roi_signal(frames, px, mid, size, shifts, d_lat=None):
    H, W = frames[0].shape
    cy, cx = 90 + 256, 80 + 256
    vals = []
    for fr, (dy, dx) in zip(frames, shifts):
        y0 = int(np.clip(cy - size // 2 - dy, 70, H - 70 - size)); x0 = int(np.clip(cx - size // 2 - dx, 0, W - size))
        F, K, A = full_spectrum(fr, px, n=size, y0=y0, x0=x0)
        if mid == "S2":
            band = (K > 1 / (d_lat * 1.10)) & (K < 1 / (d_lat * 0.90))
            ref = ((K > 1 / 0.40) & (K < 1 / 0.32)) | ((K > 1 / 0.20) & (K < 1 / 0.18))
            vals.append(np.percentile(F[band], 99.5) / np.median(F[ref]))
        else:
            ref = ((K > 1 / 0.40) & (K < 1 / 0.32)) | ((K > 1 / 0.21) & (K < 1 / 0.19))
            vals.append(F[(K > 1 / 0.30) & (K < 1 / 0.24)].mean() / np.median(F[ref]))
    return np.array(vals)


def robustness(movie_dir, ctrl_max_mW=2.6):
    out = {}
    for mid, (fname, sub, bar_nm) in MOVIES.items():
        frames = read_frames(os.path.join(movie_dir, fname))
        P = frame_powers(mid)[:len(frames)]
        px, _ = scale_nm_per_px(np.stack([frames[0]] * 3, -1), bar_nm)
        for fr in frames:
            fr[:70, 480:] = fr[70:200, :].mean(); fr[600:, :360] = fr[400:600, :].mean()
        # registration: consecutive-frame phase correlation on the central 384 px, accumulated
        sh = [(0, 0)]; conf = []
        for i in range(1, len(frames)):
            a = frames[i - 1][150:534, 150:534]; b = frames[i][150:534, 150:534]
            dy, dx, c = phase_corr_shift(a, b); conf.append(c)
            sh.append((sh[-1][0] + dy, sh[-1][1] + dx))
        d_lat = mose2_traces(frames[:1], px)["d_measured_nm"] if mid == "S2" else None
        ctrl = [i for i in range(len(P)) if P[i] <= ctrl_max_mW]
        rows = {}
        for size in (256, 384, 512):
            for reg in ("none", "registered"):
                shifts = sh if reg == "registered" else [(0, 0)] * len(frames)
                y = roi_signal(frames, px, mid, size, shifts, d_lat)
                y = y / y[ctrl].mean()
                o_low = onset(P, y, ctrl)[0]
                noise = 1.4826 * np.median(np.abs(np.diff(y))) / np.sqrt(2)        # robust frame-to-frame noise
                above = y > y[0] + 3 * noise
                o0 = next((float(P[i]) for i in range(1, len(y) - 2) if above[i:i + 3].all()), None)
                rows[f"ROI {size}px, {reg}"] = dict(onset_lowpower_controls_mW=o_low, onset_frame0_only_mW=o0)
        out[mid] = dict(max_cumulative_shift_px=int(np.max(np.abs(np.array(sh)))),
                        median_registration_peak_ratio=float(np.median(conf)), variants=rows)
    return out
