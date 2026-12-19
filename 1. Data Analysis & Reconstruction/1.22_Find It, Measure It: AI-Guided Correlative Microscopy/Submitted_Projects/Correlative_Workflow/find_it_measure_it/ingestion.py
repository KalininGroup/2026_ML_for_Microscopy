"""Ingestion: reads each channel with its sidecar, builds the mask and records empty files."""

import json
from pathlib import Path

import numpy as np
import tifffile

from find_it_measure_it.config import ChannelConfig, load_config
from find_it_measure_it.core import Channel, Scene


class EmptyChannelError(Exception):
    """The file has no finite value, or all finite values are equal."""


def read_channel(data: Path, cfg: ChannelConfig) -> Channel:
    path = data / cfg.file
    raw = np.load(path, allow_pickle=False) if path.suffix == ".npy" else tifffile.imread(path)
    a = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(a)
    if not finite.any():
        raise EmptyChannelError(f"{cfg.name}: no finite value in {path.name}")
    # Zero standard deviation equals minimum equal to maximum; the std of a constant value can be 1e-17 due to rounding.
    if np.min(a, where=finite, initial=np.inf) == np.max(a, where=finite, initial=-np.inf):
        raise EmptyChannelError(f"{cfg.name}: all finite values are equal in {path.name}")
    sidecar = data / cfg.sidecar if cfg.sidecar else path.with_suffix(".json")
    origin = {
        "file": cfg.file,
        "px_source": cfg.px_source,
        "transforms": [],  # the declared one must exist
        "sidecar": json.loads(sidecar.read_text(encoding="utf-8")) if cfg.sidecar or sidecar.exists() else None,
    }
    energy = None
    if cfg.energy:
        energy = np.load(data / cfg.energy, allow_pickle=False).astype(np.float64) / 1000.0
        if energy.shape != a.shape[-1:]:
            raise ValueError(f"{cfg.name}: {energy.size} energies for {a.shape[-1]} channels of the cube")
        origin["energy"] = cfg.energy
        origin["transforms"].append("energy converted from eV to keV")
    mask = finite if a.ndim == 2 else finite.all(axis=-1)
    return Channel(cfg.name, a, mask, cfg.px_um, cfg.unit, origin, energy)


def load(sample: str, data: Path) -> Scene:
    channels, findings = {}, []
    for cfg in load_config(sample).channels:
        try:
            channels[cfg.name] = read_channel(data, cfg)
        except EmptyChannelError as e:
            findings.append({"kind": "empty file", "file": Path(cfg.file).name, "detail": str(e)})
    return Scene(sample, channels, {}, findings)
