"""Independently generated SYNTHETIC demonstration inputs for the AFM TRIAD portable app.

These are not experimental data and are not used for any scientific claim. They exist so the
portable application can demonstrate all three modules without bundling restricted raw NHF
datasets. Users may load their own authorized NHF files for simulation/assessment/reconstruction.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
DEMO.mkdir(exist_ok=True)
LABEL = "SYNTHETIC DEMO INPUT — generated analytically for software demonstration only; not experimental data"


def make_reconstruct_demo(seed=20261217, S=166, n_train=384, n_test=48, turn=84):
    rng = np.random.default_rng(seed)
    t = np.arange(S) / S
    t_turn = turn / (S - 1)

    def curves(n, anomalous_frac=0.0):
        A = np.clip(rng.normal(3.1, 0.28, n), 2.2, 4.0)
        B = np.clip(rng.normal(1.25, 0.18, n), 0.75, 1.8)
        wl = rng.uniform(0.060, 0.090, n); wr = rng.uniform(0.027, 0.043, n)
        t_adh = t_turn + rng.uniform(0.085, 0.115, n); w_adh = rng.uniform(0.035, 0.055, n)
        phase = rng.uniform(0, 2 * np.pi, n); ripple = rng.normal(0.18, 0.04, n)
        out = np.empty((n, S), dtype=np.float64)
        for i in range(n):
            dt = t - t_turn
            left = np.exp(-0.5 * (dt / wl[i]) ** 2); right = np.exp(-0.5 * (dt / wr[i]) ** 2)
            rep = A[i] * np.where(dt <= 0, left, right)
            adh = -B[i] * np.exp(-0.5 * ((t - t_adh[i]) / w_adh[i]) ** 2)
            bg = ripple[i] * np.sin(2 * np.pi * 4.3 * t + phase[i]) * np.exp(-0.5 * ((t - 0.25) / 0.20) ** 2) - 0.12
            noise = rng.normal(0, 0.015, S)
            out[i] = rep + adh + bg + noise
            if anomalous_frac > 0 and rng.random() < anomalous_frac:
                out[i] += rng.uniform(0.6, 1.6) * np.sin(2 * np.pi * rng.uniform(14, 24) * t + phase[i]) * (t > 0.35)
        return out.astype(np.float32)

    train = curves(n_train, anomalous_frac=0.03)
    test = curves(n_test, anomalous_frac=0.06)
    np.savez_compressed(DEMO / "reconstruct_demo.npz", train_curves_nN=train, test_curves_nN=test,
                        turn_index=np.array(turn), samples=np.array(S), sampling_rate_hz=np.array(2988000.0),
                        label=np.array(LABEL))
    return train.shape, test.shape


def make_assess_demo(seed=20261218, n=192):
    rng = np.random.default_rng(seed)
    # smooth deterministic rough surface using FFT Gaussian correlation
    white = rng.normal(size=(n, n))
    ky = np.fft.fftfreq(n)[:, None]; kx = np.fft.fftfreq(n)[None, :]
    filt = np.exp(-(kx ** 2 + ky ** 2) * (2 * np.pi * 9.0) ** 2 * 0.5)
    surf = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    surf = surf / surf.std() * 2.2  # nm
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
    # gentle terrace step
    surf += 5.0 / (1.0 + np.exp(-(xx - 0.58 + 0.12 * (yy - 0.5)) / 0.025))
    # localized lattice-like patch
    patch = np.exp(-(((xx - 0.30) / 0.13) ** 2 + ((yy - 0.34) / 0.12) ** 2))
    surf += 2.2 * patch * np.cos(2 * np.pi * (xx * 14 + yy * 3))
    # deterministic particles
    for _ in range(28):
        cx, cy = rng.uniform(0.08, 0.92, 2)
        amp = rng.uniform(2.0, 8.5); sig = rng.uniform(0.008, 0.022)
        surf += amp * np.exp(-0.5 * (((xx - cx) / sig) ** 2 + ((yy - cy) / (sig * rng.uniform(0.8, 1.3))) ** 2))
    surf = surf - np.polyval(np.polyfit(xx.ravel(), surf.ravel(), 1), xx)  # rough planar detrend only
    forward = surf + rng.normal(0, 0.28, (n, n)) + 0.35 * np.sin(np.arange(n) * 0.9)[None, :] * 0
    backward = surf + rng.normal(0, 0.28, (n, n))
    np.savez_compressed(DEMO / "assess_demo.npz", forward_nm=forward.astype(np.float32), backward_nm=backward.astype(np.float32),
                        scan_size_nm=np.array(1000.0), label=np.array(LABEL))
    return forward.shape


if __name__ == "__main__":
    a = make_reconstruct_demo(); b = make_assess_demo()
    print("synthetic demo written:", a, b)
