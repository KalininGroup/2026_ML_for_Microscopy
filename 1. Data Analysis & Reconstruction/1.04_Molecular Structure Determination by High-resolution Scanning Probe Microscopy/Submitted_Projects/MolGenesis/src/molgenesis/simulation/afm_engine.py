from ._env import configure_runtime_env
configure_runtime_env()

import tempfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import numpy as np
import ppafm
import ppafm.HighLevel as hl
from ppafm.common import Fz2df

from .config import SimulationConfig
from .molecule import AdsorbedMolecule

SPECIES_FILE = str(Path(ppafm.__file__).parent / "defaults" / "atomtypes.ini")


def _extract_ff_and_lvec(out):
    items = out if isinstance(out, tuple) else (out,)
    ff = next(np.asarray(x) for x in items if x is not None and np.asarray(x).ndim == 4)
    lvec = next((np.asarray(x) for x in items if x is not None and np.asarray(x).shape == (4, 3)), None)
    return ff, lvec


def _extract_fz(out) -> np.ndarray:
    items = out if isinstance(out, tuple) else (out,)
    return next(x for x in items if isinstance(x, np.ndarray) and x.ndim == 3)


def force_scan_config(cfg: SimulationConfig) -> SimulationConfig:
    """Extend the force scan for valid convolution, preserving old preset shapes."""
    dz = cfg.scan_step[2]
    if cfg.scan_z_reference == "closest":
        extra = int(np.ceil(cfg.amplitude / dz))
    elif cfg.scan_z_reference == "legacy":
        extra = 1
    else:
        raise ValueError(f"Unknown scan_z_reference: {cfg.scan_z_reference}")
    return replace(cfg, scan_max=(*cfg.scan_max[:2], cfg.scan_max[2] + extra * dz))


def _limit_field(field):
    """Apply the PPAFM force cap in cache-sized tiles without full-grid masks."""
    limit = hl.Fmax_DEFAULT
    if limit is None:
        return
    for start in range(0, len(field), 4):
        tile = field[start:start + 4]
        norms = np.sqrt(tile[..., 0]**2 + tile[..., 1]**2 + tile[..., 2]**2)
        mask = norms > limit
        if mask.any():
            tile[mask] *= (limit / norms[mask])[:, None]


def _combined_field(mol, cfg, params, xyz_path):
    """Only exactly uncharged atoms may be omitted from the electrostatic sum."""
    xyz_path.write_text(mol.to_xyz_string(), encoding="utf-8")
    field, lvec = _extract_ff_and_lvec(
        hl.computeLJ(str(xyz_path), SPECIES_FILE, save_format=None, parameters=params, Fmax=None)
    )
    _limit_field(field)
    charged = np.flatnonzero(mol.charges)
    if len(charged) and params.charge:
        if len(charged) < len(mol.symbols):
            subset = AdsorbedMolecule(mol.smiles, [mol.symbols[i] for i in charged],
                                      mol.coords[charged], mol.charges[charged])
            xyz_path.write_text(subset.to_xyz_string(), encoding="utf-8")
        electric, _ = _extract_ff_and_lvec(
            hl.computeELFF_pointCharge(str(xyz_path), tip=cfg.tip_multipole, save_format=None,
                                      parameters=params, Fmax=None)
        )
        _limit_field(electric)
        electric *= params.charge
        field += electric
    return field, lvec


def _convolve(fzs, kernel, cfg):
    windows = np.lib.stride_tricks.sliding_window_view(fzs, len(kernel), axis=-1)
    df = np.vecdot(windows, kernel)
    df *= 16.0217656
    df *= cfg.f0
    df /= cfg.k0
    return df


@lru_cache(maxsize=32)
def _matching_kernel(amplitude, dz, k0, f0):
    """Select the dot-product reduction that matches this NumPy/PPAFM build."""
    if not hasattr(np, "vecdot") or not hasattr(hl.PPU, "get_df_weight"):
        return None
    weights = hl.PPU.get_df_weight(amplitude, dz=dz)
    cfg = SimulationConfig(k0=k0, f0=f0)
    test = np.random.default_rng(42).standard_normal((4, 8, len(weights) + 15))
    expected = Fz2df(test, dz=dz, k0=k0, f0=f0, amplitude=amplitude)
    # NumPy's short and long convolution kernels can accumulate in different orders.
    for kernel in (weights[::-1], weights[::-1].copy()):
        if np.array_equal(_convolve(test, kernel, cfg), expected):
            return kernel
    return None


def _frequency_stack(fzs, cfg):
    dz = float(cfg.scan_step[2])
    kernel = _matching_kernel(cfg.amplitude, dz, cfg.k0, cfg.f0)
    if kernel is not None and fzs.shape[-1] >= len(kernel):
        df = _convolve(fzs, kernel, cfg)
    else:
        df = Fz2df(fzs, dz=dz, k0=cfg.k0, f0=cfg.f0, amplitude=cfg.amplitude)
    return df.transpose(2, 1, 0).astype(np.float32)


def run_ppafm_scans(mol: AdsorbedMolecule, configs: list[SimulationConfig],
                    tag: str = "sample") -> list[np.ndarray]:
    """Share one force field within a fixed geometry and probe model.

    PPAFM has process-global native state. Call from separate processes, never
    concurrently from threads. Relax from the actual far end of each scan.
    """
    if not configs:
        return []
    base = configs[0]
    for cfg in configs[1:]:
        if replace(cfg, klat=base.klat, amplitude=base.amplitude) != base:
            raise ValueError("Shared scans may differ only in klat and amplitude")
    stacks = []
    with tempfile.TemporaryDirectory(prefix=f"ppafm_{tag}_") as tmp_dir:
        ini_path = Path(tmp_dir) / "params.ini"
        for index, cfg in enumerate(configs):
            ini_path.write_text(force_scan_config(cfg).to_params_ini(), encoding="utf-8")
            params = hl.PPU.PpafmParameters.from_file(str(ini_path))
            if index == 0:
                field, lvec = _combined_field(mol, cfg, params, Path(tmp_dir) / "input.xyz")
            # perform_relaxation copies the combined array. Do not add electrostatics twice.
            relaxed = hl.perform_relaxation(lvec, field, parameters=params)
            if not cfg.periodic and cfg.grid_origin[2] > 0:
                probe_z = relaxed[1][..., 2]
                lower = cfg.grid_origin[2]
                upper = lower + cfg.grid_c[2]
                if not (lower + .3 < probe_z.min() and probe_z.max() < upper - .3):
                    raise ValueError(f"{tag}: relaxed probe outside the padded force grid")
            stacks.append(_frequency_stack(_extract_fz(relaxed), cfg))
    return stacks


def run_ppafm_scan(mol: AdsorbedMolecule, cfg: SimulationConfig, tag: str = "sample") -> np.ndarray:
    return run_ppafm_scans(mol, [cfg], tag)[0]
