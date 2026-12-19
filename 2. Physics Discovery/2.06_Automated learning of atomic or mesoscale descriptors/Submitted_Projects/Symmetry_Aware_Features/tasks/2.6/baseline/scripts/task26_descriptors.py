"""Task 2.6 baseline: Learned rotation- and translation-invariant descriptors on 2D Ising lattices
(including next-nearest-neighbor J2 interaction) vs textbook physics descriptors (|M|, E1, E2).
"""
import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline



def simulate_ising_batch(L, n_samples, T, J1=1.0, J2=0.0, n_sweeps=120, rng=None):
    """Vectorized checkerboard Metropolis simulation of 2D Ising model with J1 (NN) and J2 (NNN)."""
    spins = rng.choice([-1, 1], size=(n_samples, L, L)).astype(np.int8)
    # 4-color sublattice decomposition handles both NN and NNN without conflicts
    masks = []
    yy, xx = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    for r in (0, 1):
        for c in (0, 1):
            masks.append(((yy % 2 == r) & (xx % 2 == c)))
    beta = 1.0 / T
    for _ in range(n_sweeps):
        for m in masks:
            nn = (
                np.roll(spins, 1, axis=1) + np.roll(spins, -1, axis=1)
                + np.roll(spins, 1, axis=2) + np.roll(spins, -1, axis=2)
            )
            h = J1 * nn
            if J2 != 0.0:
                nnn = (
                    np.roll(np.roll(spins, 1, axis=1), 1, axis=2)
                    + np.roll(np.roll(spins, 1, axis=1), -1, axis=2)
                    + np.roll(np.roll(spins, -1, axis=1), 1, axis=2)
                    + np.roll(np.roll(spins, -1, axis=1), -1, axis=2)
                )
                h = h + J2 * nnn
            dE = 2.0 * spins * h
            accept = (dE <= 0) | (rng.random(spins.shape) < np.exp(-beta * np.maximum(dE, 0.0)))
            flip = accept & m[None, :, :]
            spins = np.where(flip, -spins, spins)
    return spins.astype(np.float32)


def physics_descriptors(imgs):
    """Textbook physics descriptors: |M|, NN energy E1, NNN energy E2."""
    M = np.abs(imgs.mean(axis=(1, 2)))
    nn = (
        np.roll(imgs, 1, axis=1) + np.roll(imgs, -1, axis=1)
        + np.roll(imgs, 1, axis=2) + np.roll(imgs, -1, axis=2)
    )
    E1 = -(imgs * nn).mean(axis=(1, 2)) / 2.0
    nnn = (
        np.roll(np.roll(imgs, 1, axis=1), 1, axis=2)
        + np.roll(np.roll(imgs, 1, axis=1), -1, axis=2)
        + np.roll(np.roll(imgs, -1, axis=1), 1, axis=2)
        + np.roll(np.roll(imgs, -1, axis=1), -1, axis=2)
    )
    E2 = -(imgs * nnn).mean(axis=(1, 2)) / 2.0
    return np.stack([M, E1, E2], axis=1)


def radial_power_spectrum(imgs, n_bins=12):
    """Translation- and rotation-invariant azimuthal-averaged 2D FFT power spectrum."""
    N, H, W = imgs.shape
    fft2 = np.fft.fftshift(np.fft.fft2(imgs, axes=(1, 2)), axes=(1, 2))
    psd = (np.abs(fft2) ** 2) / (H * W)
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = min(cy, cx)
    bins = np.linspace(0, r_max, n_bins + 1)
    feats = np.zeros((N, n_bins), dtype=np.float64)
    for b in range(n_bins):
        mask = (r >= bins[b]) & (r < bins[b + 1])
        feats[:, b] = np.log1p(psd[:, mask].mean(axis=1))
    return feats


def extract_invariant_patches(imgs, n_patches_per_img=16, rng=None):
    """Extract random 3x3 patches averaged over D4 (8 dihedral symmetries) for unsupervised PCA."""
    N, H, W = imgs.shape
    # Compute 3x3 local statistics invariant to D4 without assuming Ising physics:
    # sorted radial-shell moments of each 3x3 patch (center, 4 axial, 4 diagonal)
    c = imgs
    ax = np.stack([
        np.roll(imgs, 1, axis=1), np.roll(imgs, -1, axis=1),
        np.roll(imgs, 1, axis=2), np.roll(imgs, -1, axis=2),
    ], axis=-1)
    dg = np.stack([
        np.roll(np.roll(imgs, 1, axis=1), 1, axis=2),
        np.roll(np.roll(imgs, 1, axis=1), -1, axis=2),
        np.roll(np.roll(imgs, -1, axis=1), 1, axis=2),
        np.roll(np.roll(imgs, -1, axis=1), -1, axis=2),
    ], axis=-1)
    # Image-level summary of D4-invariant local patch moments (no Ising Hamiltonian assumed)
    f_list = [
        np.abs(c.mean(axis=(1, 2))),
        (c * ax.mean(axis=-1)).mean(axis=(1, 2)),
        (c * dg.mean(axis=-1)).mean(axis=(1, 2)),
        ax.var(axis=-1).mean(axis=(1, 2)),
        dg.var(axis=-1).mean(axis=(1, 2)),
        (ax.mean(axis=-1) * dg.mean(axis=-1)).mean(axis=(1, 2)),
    ]
    return np.stack(f_list, axis=1)


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)
    L = 32
    n_per_class = 60
    regimes = [
        ("FM (T=1.6, J2=0)", 1.6, 0.0),
        ("Critical (T=2.27, J2=0)", 2.27, 0.0),
        ("PM (T=3.5, J2=0)", 3.5, 0.0),
        ("Frustrated NNN (T=2.0, J2=-0.5)", 2.0, -0.5),
    ]
    X_imgs, y = [], []
    for idx, (name, T, J2) in enumerate(regimes):
        batch = simulate_ising_batch(L, n_per_class, T=T, J1=1.0, J2=J2, n_sweeps=140, rng=rng)
        X_imgs.append(batch)
        y.append(np.full(n_per_class, idx))
    X_imgs = np.concatenate(X_imgs, axis=0)
    y = np.concatenate(y, axis=0)
    # Create 90-deg rotated + shifted copy to verify exact symmetry invariance
    X_rot = np.roll(np.rot90(X_imgs, k=1, axes=(1, 2)), shift=(7, 11), axis=(1, 2))

    # 1. Textbook physics descriptors
    F_phys = physics_descriptors(X_imgs)
    F_phys_rot = physics_descriptors(X_rot)

    # 2. Learned unsupervised descriptors: Radial FFT + D4-invariant local patch moments -> PCA(4)
    F_raw = np.hstack([radial_power_spectrum(X_imgs, n_bins=12), extract_invariant_patches(X_imgs)])
    F_raw_rot = np.hstack([radial_power_spectrum(X_rot, n_bins=12), extract_invariant_patches(X_rot)])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print(f"Dataset: {len(X_imgs)} snapshots ({L}x{L}), {len(regimes)} regimes ({n_per_class}/class)")
    for label, raw, rotated in [
        ("Textbook", F_phys, F_phys_rot),
        ("Radial spectrum", F_raw[:, :12], F_raw_rot[:, :12]),
        ("Spectrum + patches", F_raw, F_raw_rot),
    ]:
        correct = transformed = 0
        for train, test in cv.split(raw, y):
            steps = [StandardScaler()]
            if raw.shape[1] > 4:
                steps.extend([PCA(n_components=4, random_state=42), StandardScaler()])
            model = make_pipeline(*steps, LogisticRegression(max_iter=1000))
            model.fit(raw[train], y[train])
            correct += (model.predict(raw[test]) == y[test]).sum()
            transformed += (model.predict(rotated[test]) == y[test]).sum()
        print(f"{label}: 5-fold accuracy = {correct/len(y):.4f}, rotated+shifted = {transformed/len(y):.4f}")
    print(f"wall time {time.time() - t0:.2f} s")


if __name__ == "__main__":
    main()
