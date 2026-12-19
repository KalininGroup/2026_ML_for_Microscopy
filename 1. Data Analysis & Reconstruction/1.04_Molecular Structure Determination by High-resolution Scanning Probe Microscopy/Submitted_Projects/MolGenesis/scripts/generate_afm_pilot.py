"""Generate the raw HR-AFM pilot in an unused directory, then validate and zip it."""
import argparse
import csv
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from molgenesis.simulation.afm_engine import force_scan_config, run_ppafm_scan
from molgenesis.simulation.molecule import RADII
from molgenesis.simulation.pilot import pilot_cases, pilot_config, prepare_case

import numpy as np
from rdkit import Chem, rdBase


def scan_metadata(cfg):
    origin = np.array(cfg.scan_min)
    step = np.array(cfg.scan_step)
    nx, ny, nz = np.rint((cfg.scan_max - origin) / step).astype(int) + 1
    closest = origin[2] + np.arange(nz) * step[2]
    amp = cfg.amplitude / 2
    return {
        "array": "df_clean.npy", "quantity": "raw delta f", "units": "Hz",
        "dtype": "float32", "shape": [int(nz), int(ny), int(nx)],
        "axes": ["height (+z)", "row (+y)", "column (+x)"],
        "origin_xyz_A": origin.tolist(), "step_xyz_A": step.tolist(),
        "fov_center_to_center_xy_A": (np.array(cfg.scan_max) - origin)[:2].round(6).tolist(),
        "height_reference": "Tip support in XYZ frame. max(z_atom + R_atom) = R_C.",
        "reference_radii_A": RADII,
        "z_closest_A": closest.round(6).tolist(),
        "z_center_A": (closest + amp).round(6).tolist(),
        "z_farthest_A": (closest + cfg.amplitude).round(6).tolist(),
        "z_unrelaxed_O_closest_A": (closest - cfg.r0_probe[2]).round(6).tolist(),
        "force_scan_max_z_A": round(force_scan_config(cfg).scan_max[2], 6),
        "oscillation_amplitude_pm": amp * 100, "peak_to_peak_A": cfg.amplitude,
        "tip": "CO, flexible O probe particle", "r0_probe_A": cfg.r0_probe,
        "klat_N_m": cfg.klat, "krad_N_m": cfg.krad, "k0_N_m": cfg.k0, "f0_Hz": cfg.f0,
        "tip_multipole": cfg.tip_multipole, "ppafm_charge_parameter": cfg.tip_charge,
        "substrate": "None, isolated molecule", "periodic": cfg.periodic,
        "method": "ETKDGv3 + MMFF94, PPAFM LJ + MMFF94 point charges, relaxed probe, Fz2df",
        "software": {"ppafm": version("ppafm"), "rdkit": rdBase.rdkitVersion,
                     "numpy": np.__version__, "scipy": version("scipy")},
    }


def save_sample(folder, graph, mol, meta, stack, scan):
    np.save(folder / "df_clean.npy", np.ascontiguousarray(stack), allow_pickle=False)
    with Chem.SDWriter(str(folder / "structure.sdf")) as writer:
        writer.write(graph)
    (folder / "structure.xyz").write_text(Chem.MolToXYZBlock(graph, precision=4), encoding="ascii")
    top = float(mol.coords[:, 2].max())
    meta.update(scan={**scan, "highest_atom_z_A": top,
                      "z_closest_above_top_atom_A": (np.array(scan["z_closest_A"]) - top).round(6).tolist()},
                df_min_hz=float(stack.min()), df_max_hz=float(stack.max()))
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")


def generate(root):
    root.mkdir(parents=True, exist_ok=False)
    cfg = pilot_config()
    cfg.save_json(root / "config.json")
    scan = scan_metadata(cfg)
    rows = []
    for case in pilot_cases():
        graph, mol, meta = prepare_case(case)
        stack = run_ppafm_scan(mol, cfg, case.sample_id)
        if list(stack.shape) != scan["shape"] or not np.isfinite(stack).all():
            raise ValueError(f"Bad scan for {case.sample_id}: {stack.shape}")
        folder = root / case.sample_id
        folder.mkdir()
        save_sample(folder, graph, mol, meta, stack, scan)
        rows.append({key: meta[key] for key in (
            "sample_id", "mol_id", "variant", "core", "group", "attachment_index",
            "smiles", "formula", "df_min_hz", "df_max_hz")})
        print(f"Saved {case.sample_id}  {stack.min():.3f} to {stack.max():.3f} Hz", flush=True)
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    from package_afm_pilot import package

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "MolGenesis_HR_AFM_pilot")
    args = parser.parse_args()
    generate(args.output)
    package(args.output)
