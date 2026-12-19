"""Turn a Nanosurf WaveMode NMA .nhf file into images.

Usage:  python nhf_to_images.py scan.nhf output_folder
Needs:  h5py numpy scipy matplotlib
"""
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

N = 512          # pixels per line, and lines per image
M = 612          # waveform samples stored per pixel (one tapping cycle)
RINGING = 39     # samples in one cantilever resonance period (77.8 kHz vs 4.9 kHz tapping)


# ---------- Step 1: open the file and find a channel by name ----------
def channel(segment, name):
    for d in segment.values():
        if isinstance(d, h5py.Dataset) and d.attrs.get("signal_name") == name:
            return d
    raise KeyError(name)


# ---------- Step 2: stored integers -> physical units ----------
def calibrate(dataset, raw):
    a = dataset.attrs
    raw = np.asarray(raw, dtype=float)
    if "signal_calibration_min" not in a:      # already in physical units (Topography)
        return raw
    int_lo, int_hi = a["signal_minmax"]
    lo, hi = a["signal_calibration_min"], a["signal_calibration_max"]
    return (raw - int_lo) / (int_hi - int_lo) * (hi - lo) + lo


# ---------- Step 3: long list of pixels -> 2-D image ----------
def image(segment, name):
    d = channel(segment, name)
    return calibrate(d, d[:]).reshape(N, N)    # row 0 = bottom line of the scan


# ---------- Step 4: remove sample tilt from topography ----------
def level(z):
    y, x = np.mgrid[0:N, 0:N] / N
    A = np.c_[x.ravel(), y.ravel(), np.ones(N * N)]
    keep = np.ones(N * N, bool)
    for _ in range(5):                         # refit, ignoring tall features
        plane = np.linalg.lstsq(A[keep], z.ravel()[keep], rcond=None)[0]
        r = z.ravel() - A @ plane
        keep = np.abs(r - np.median(r)) < 2 * r[keep].std()
    return (r - np.median(r)).reshape(N, N)


# ---------- Step 5: waveform (volts) -> tip-sample force (newtons) ----------
def load_free_wave(group, window):
    d = group["dataset_0000"]                  # "WaveMode Free Wave": tip not touching
    z_free = calibrate(d, d[:])
    if "volt" in str(d.attrs.get("signal_calibration_unit", "")).lower():         # Studio 18 stores volts, Studio 16 metres
        z_free = z_free * group.attrs["spm_probe_calibration_deflection_sensitivity"]
    return z_free - z_free[window].mean()


def force(volts, z_free, window, sens, k):
    z = (volts - volts[:, window].mean(axis=1, keepdims=True)) * sens   # volts -> metres
    f = k * (z - z_free)                                                # metres -> newtons
    return uniform_filter1d(f, RINGING, axis=1, mode="wrap")            # average out ringing


# ---------- Step 6: one force curve -> one number per map ----------
def features(f, z_free, k):
    i = np.arange(M)
    peak = f[:, 240:340].max(axis=1)
    i_min = f[:, 340:600].argmin(axis=1) + 340
    adhesion = -f[:, 340:600].min(axis=1)
    # Unloading part: after the turning point, before pull-off
    m = (i >= 306) & (i < i_min[:, None]) & (f < 0.8 * peak[:, None]) & (f > -0.4 * adhesion[:, None])
    n = np.maximum(m.sum(axis=1), 1)
    zm = (m * z_free).sum(axis=1) / n
    fm = (m * f).sum(axis=1) / n
    dz, df = z_free - zm[:, None], f - fm[:, None]
    slope = -(m * dz * df).sum(axis=1) / (m * dz**2).sum(axis=1)        # least-squares line
    return adhesion, slope / k, m


def main(path, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "r") as h:
        g = h["group_0000"]
        fwd = g["subgroup_0000"]               # forward scan (subgroup_0001 = backward)
        a = g.attrs
        sens = a["spm_probe_calibration_deflection_sensitivity"]        # m/V
        k = a["spm_probe_calibration_spring_constant"]                  # N/m
        window = np.r_[int(a["wavemode_baseline_window_begin"] * M) + 1:M,
                       0:int(a["wavemode_baseline_window_end"] * M)]    # tip is off the surface here

        topo = level(image(fwd, "Topography"))
        x = image(fwd, "Position X")
        width = (x[:, -1].mean() - x[:, 0].mean()) * 1e6 * N / (N - 1)  # measured, not nominal
        height = float(a["rect_axis_range"][1]) * 1e6

        waves = channel(fwd, "Fast In Deflection (16bit)")
        z_free = load_free_wave(g, window)
        adhesion, slope = np.empty(N * N), np.empty(N * N)
        for row in range(0, N, 32):            # 32 lines at a time to save memory
            p = slice(row * N, (row + 32) * N)
            volts = calibrate(waves, waves[p.start * M:p.stop * M]).reshape(-1, M)
            adhesion[p], slope[p], _ = features(force(volts, z_free, window, sens, k), z_free, k)
        adhesion, slope = adhesion.reshape(N, N), slope.reshape(N, N)

        # ---------- Step 7: numbers -> colours ----------
        extent = [0, width, 0, height]
        fig, ax = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
        for axis, data, title, cmap in (
            (ax[0], topo * 1e9, "Topography (nm)", "afmhot"),
            (ax[1], adhesion * 1e9, "Adhesion, trial (nN)", "viridis"),
            (ax[2], slope, "Unloading slope / k, uncalibrated", "viridis"),
        ):
            lo, hi = np.percentile(data, [0.5, 99.5])
            im = axis.imshow(data, origin="lower", extent=extent, cmap=cmap, vmin=lo, vmax=hi)
            axis.set(title=title, xlabel="x (µm)", ylabel="y (µm)")
            fig.colorbar(im, ax=axis, extend="both")
        fig.savefig(out / (Path(path).stem + "_maps.png"), dpi=130)
        np.savez_compressed(out / (Path(path).stem + "_maps.npz"), topo=topo, adhesion=adhesion, slope=slope)

        # ---------- The same steps drawn for two real pixels ----------
        stiff, soft = (int(np.argmin(np.abs(slope - np.percentile(slope, q)))) for q in (95, 20))
        fig, ax = plt.subplots(1, 4, figsize=(22, 5), layout="constrained")
        for px, colour, name in ((stiff, "#2a78d6", "stiff pixel"), (soft, "#eb6834", "soft pixel")):
            volts = calibrate(waves, waves[px * M:(px + 1) * M])[None]
            f = force(volts, z_free, window, sens, k)
            ad, sl, m = features(f, z_free, k)
            m = m[0]
            ax[0].plot(volts[0], color=colour, lw=2, label=name)
            ax[1].plot(f[0] * 1e9, color=colour, lw=2, label=name)
            i_min = f[0, 340:600].argmin() + 340
            ax[1].plot(i_min, f[0, i_min] * 1e9, "v", ms=11, color=colour, mec="w")
            s = slice(306, M)
            ax[2].plot(z_free[s] * 1e9, f[0, s] * 1e9, color=colour, lw=1.5, alpha=.6)
            ax[2].plot(z_free[m] * 1e9, f[0, m] * 1e9, color=colour, lw=5,
                       label=f"{name}: slope/k {sl[0]:.2f}, adhesion {ad[0] * 1e9:.1f} nN")
            r, c = divmod(px, N)
            ax[3].plot((c + .5) / N * width, (r + .5) / N * height, "o", ms=12, mfc=colour, mec="w", mew=2)
        base = calibrate(waves, waves[stiff * M:(stiff + 1) * M])[window].mean()
        ax[0].plot(z_free / sens + base, "k--", lw=1, label="free wave (no contact)")
        ax[0].set(title="1. Raw waveform at one pixel", xlabel="sample in tapping cycle", ylabel="deflection (V)")
        ax[1].set(title="2. Subtract free wave, convert to force\n(triangle = adhesion)", xlabel="sample in tapping cycle", ylabel="force (nN)")
        ax[2].set(title="3. Force vs tip position, unloading half\n(thick = part fitted for slope)", xlabel="uncalibrated tip position (nm)", ylabel="force (nN)")
        for axis in ax[:3]:
            axis.legend(frameon=False, fontsize=9)
            axis.grid(alpha=.2)
        im = ax[3].imshow(slope, origin="lower", extent=extent, cmap="viridis", vmin=np.percentile(slope, .5), vmax=np.percentile(slope, 99.5))
        ax[3].set(title="4. Repeat for 262,144 pixels: slope map", xlabel="x (µm)", ylabel="y (µm)")
        fig.colorbar(im, ax=ax[3], label="slope / k")
        fig.savefig(out / (Path(path).stem + "_steps.png"), dpi=110)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
