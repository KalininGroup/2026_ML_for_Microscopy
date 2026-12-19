"""P6: where does the remaining potential error come from, and how far does one sample reach?

Oracle analysis on the dense CoPc data (it reads reference volumes by design; it is a
diagnostic, not an acquisition policy). Writes reports/floor/*.csv and footprint.png.

1. Z floor     : exact Δf at the 451 test columns, only Z is subsampled → PCHIP → SJ.
2. Noise floor : potential of the 0.2 Å XY-smoothed data vs the original target.
3. Footprint   : per height, plane std, half-correlation length of the smooth part,
                 pixel-texture rms, and the GP length / noise fraction fitted by the
                 "wide" prior on the P5 16×32 scan.
"""
import csv
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from active_eval import invert, MEV, rms
from dwell_sweep import design
from full_reference import build
from gp_xy import predict
from layered import test_columns, targets, layers, smooth_columns
from run_experiment import ROOT

OUT = ROOT / "reports" / "floor"


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def half_length(plane, step):
    m = plane - plane.mean()
    if not np.any(m):
        return 0.0
    ac = np.fft.ifft2(np.abs(np.fft.fft2(m, s=(2 * m.shape[0],) * 2)) ** 2).real
    r = 0.5 * (ac[0, :m.shape[1]] + ac[:m.shape[0], 0]) / ac[0, 0]
    return float(np.argmax(r < 0.5) * step)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache, native, params = build()
    y, x, z = native
    ij = test_columns()
    df = np.load(cache / "FrequencyShift.npy", mmap_mode="r")
    exact = np.asarray(df[tuple(ij.T)], dtype=float)
    u_ref, u_smooth = targets(cache, native, params, ij)
    exact_s = smooth_columns(cache, native, ij)

    rows = []
    for nz in (8, 12, 16, 24, 32):
        h = z[0] + np.ptp(z) * np.linspace(0, 1, nz) ** 2
        k = np.unique([int(np.argmin(abs(z - v))) for v in h])
        f = PchipInterpolator(z[k], exact[:, k], axis=1)(z)
        u = invert(z * 1e-10, f, *params)[1] / MEV
        fs = PchipInterpolator(z[k], exact_s[:, k], axis=1)(z)
        us = invert(z * 1e-10, fs, *params)[1] / MEV
        # Each column against its own target: raw→original, smoothed→smooth.
        rows.append(dict(layers=nz, spacing="quadratic", energy_meV=round(rms(u - u_ref), 4),
                         smooth_meV=round(rms(us - u_smooth), 4)))
    write("z_floor.csv", rows)
    print(rows)

    write("noise_floor.csv", [dict(sigma_A=0.2, columns=len(ij),
                                   rms_smooth_vs_ref_meV=round(rms(u_smooth - u_ref), 4))])

    heights = design(25.6, 16, native)[0][2]
    scan = np.load(glob.glob(str(cache / "9d0aa9*" / "16-32-25.6-0.001.npz"))[0])["rows"]
    planes = layers(scan)
    fp = []
    for (h, xy, v) in planes:
        k = int(np.argmin(abs(z - h)))
        plane = np.asarray(df[:, :, k], dtype=float)
        smooth = gaussian_filter(plane, 2, mode="nearest")
        _, _, fit = predict(xy, v[:, None], xy[:1], "wide")
        length, _, noise, var = fit[0]
        fp.append(dict(z_A=round(float(h), 4), std_Hz=float(plane.std()),
                       texture_rms_Hz=float((plane - smooth).std()),
                       smooth_half_length_A=half_length(smooth, x[1] - x[0]),
                       gp_length_A=float(length), gp_noise_fraction=float(noise / (1 + noise))))
    write("footprint.csv", fp)

    zs = np.array([r["z_A"] for r in fp])[:-1]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    ax[0].semilogy(zs, [r["std_Hz"] for r in fp][:-1], "o-", label="plane std")
    ax[0].semilogy(zs, [r["texture_rms_Hz"] for r in fp][:-1], "s--", label="pixel texture rms")
    ax[0].set(xlabel="Z (Å)", ylabel="Δf (Hz)", title="Signal vs pixel texture")
    ax[0].legend()
    ax[1].plot(zs, [r["gp_length_A"] for r in fp][:-1], "o-", label="GP length (wide, fitted)")
    ax[1].plot(zs, [r["smooth_half_length_A"] for r in fp][:-1], "s--", label="half-corr. length (oracle)")
    ax[1].set(xlabel="Z (Å)", ylabel="Å", title="Footprint of one sample")
    ax[1].legend()
    ax[2].plot(zs, [r["gp_noise_fraction"] for r in fp][:-1], "o-")
    ax[2].set(xlabel="Z (Å)", ylabel="fraction", ylim=(-.02, 1.02), title="GP noise fraction (wide)")
    fig.savefig(OUT / "footprint.png", dpi=150)
    for r in fp:
        print({k: round(v, 5) for k, v in r.items()})


if __name__ == "__main__":
    main()
