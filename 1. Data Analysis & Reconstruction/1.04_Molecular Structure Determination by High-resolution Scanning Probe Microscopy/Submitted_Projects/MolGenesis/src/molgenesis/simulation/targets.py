from ._env import configure_runtime_env
configure_runtime_env()

from pathlib import Path
from typing import Tuple
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, Draw

from .config import SimulationConfig
from .molecule import AdsorbedMolecule


def generate_atomic_disks(mol: AdsorbedMolecule, shape_hw: Tuple[int, int], cfg: SimulationConfig) -> np.ndarray:
    """Render pixel-aligned ASD-AFM Gaussian atomic disks for heavy atoms."""
    ny, nx = shape_hw
    xs = np.linspace(cfg.scan_min[0], cfg.scan_max[0], nx)
    ys = np.linspace(cfg.scan_min[1], cfg.scan_max[1], ny)
    grid_x, grid_y = np.meshgrid(xs, ys)

    disks = np.zeros((ny, nx), dtype=np.float32)
    heavy_atom_z = [float(coord[2]) for sym, coord in zip(mol.symbols, mol.coords) if sym in cfg.disk_params]
    z_max = max(heavy_atom_z, default=0.0)
    for sym, (x, y, z) in zip(mol.symbols, mol.coords):
        if sym not in cfg.disk_params:
            continue
        sigma_a, amp_a = cfg.disk_params[sym]
        if cfg.z_decay_angstrom is not None:
            amp_a *= float(np.exp(-(z_max - float(z)) / cfg.z_decay_angstrom))
        dist2 = (grid_x - x) ** 2 + (grid_y - y) ** 2
        disks += amp_a * np.exp(-0.5 * dist2 / (sigma_a ** 2))

    max_val = float(disks.max())
    if max_val > 1e-6:
        disks /= max_val
    return np.clip(disks, 0.0, 1.0)


def apply_experimental_noise(df_clean: np.ndarray, cfg: SimulationConfig, seed: int = 42) -> np.ndarray:
    """Simulate finite tip PSF, fast-scan horizontal line flicker, and detector noise."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = df_clean.shape
    df_exp = np.empty_like(df_clean)

    for k in range(nz):
        img = gaussian_filter(df_clean[k], sigma=cfg.psf_sigma_px) if cfg.psf_sigma_px > 0 else df_clean[k].copy()
        dyn = max(float(np.percentile(img, 99.5) - np.percentile(img, 0.5)), 0.3)
        row_noise = gaussian_filter(rng.normal(0.0, cfg.row_flicker_ratio * dyn, size=(ny, 1)), sigma=1.0)
        det_noise = rng.normal(0.0, cfg.detector_noise_ratio * dyn, size=(ny, nx))
        df_exp[k] = img + row_noise + det_noise

    return df_exp


def save_preview_panel(
    out_path: Path,
    smiles: str,
    df_exp: np.ndarray,
    atomic_disks: np.ndarray,
) -> None:
    """Save a 1x4 visual inspection strip (HR-AFM close, HR-AFM mid, Atomic Disks, 2D Structure)."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=150)
    z_close = min(2, df_exp.shape[0] - 1)
    z_mid = min(5, df_exp.shape[0] - 1)

    for ax, img, title in [
        (axes[0], df_exp[z_close], f"HR-AFM close (z_{z_close:02d})"),
        (axes[1], df_exp[z_mid], f"HR-AFM mid (z_{z_mid:02d})"),
    ]:
        neg_lim = min(float(np.percentile(img, 0.2)), -0.25)
        pos_lim = max(float(np.percentile(img, 99.8)), 0.25)
        ax.imshow(img, cmap="gray", origin="lower", vmin=neg_lim, vmax=max(pos_lim, -1.20 * neg_lim))
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    axes[2].imshow(atomic_disks, cmap="gray", origin="lower", vmin=0.0, vmax=1.0)
    axes[2].set_title("ASD-AFM Atomic Disks", fontsize=9)
    axes[2].axis("off")

    mol_2d = Chem.MolFromSmiles(smiles)
    if mol_2d is not None:
        AllChem.Compute2DCoords(mol_2d)
        axes[3].imshow(Draw.MolToImage(mol_2d, size=(240, 240)))
    axes[3].set_title("2D Structure", fontsize=9)
    axes[3].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
