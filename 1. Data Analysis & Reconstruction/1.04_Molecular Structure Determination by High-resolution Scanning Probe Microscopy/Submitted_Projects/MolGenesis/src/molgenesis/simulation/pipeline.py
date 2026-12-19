import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np

from .afm_engine import run_ppafm_scan
from .config import SimulationConfig
from .molecule import build_adsorbed_molecule
from .targets import apply_experimental_noise, generate_atomic_disks, save_preview_panel


@dataclass
class SimulationResult:
    sample_id: str
    mol_id: str
    variant: int
    smiles: str
    df_clean: np.ndarray
    df_exp: np.ndarray
    atomic_disks: np.ndarray
    symbols: List[str]
    coords: np.ndarray
    charges: np.ndarray


def simulate_molecule(
    mol_id: str,
    smiles: str,
    cfg: Optional[SimulationConfig] = None,
    seed: int = 42,
    variant: int = 0,
    sample_id: Optional[str] = None,
) -> SimulationResult:
    """Run the full end-to-end multimodal HR-AFM simulation for a single molecule."""
    cfg = cfg or SimulationConfig()
    sid = sample_id or mol_id

    mol = build_adsorbed_molecule(smiles=smiles, cfg=cfg, seed=seed)
    df_clean = run_ppafm_scan(mol=mol, cfg=cfg, tag=sid)
    df_exp = apply_experimental_noise(df_clean=df_clean, cfg=cfg, seed=seed)
    atomic_disks = generate_atomic_disks(mol=mol, shape_hw=df_clean.shape[1:], cfg=cfg)

    return SimulationResult(
        sample_id=sid,
        mol_id=mol_id,
        variant=variant,
        smiles=smiles,
        df_clean=df_clean,
        df_exp=df_exp,
        atomic_disks=atomic_disks,
        symbols=mol.symbols,
        coords=mol.coords,
        charges=mol.charges,
    )


def _worker_job(task: tuple) -> dict:
    sample_id, mol_id, variant, smiles, out_dir_str, cfg_dict, seed, make_preview = task
    t0 = time.perf_counter()
    sample_dir = Path(out_dir_str) / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)

    meta_path = sample_dir / "metadata.json"
    if (
        (sample_dir / "df_clean.npy").exists()
        and (sample_dir / "df_exp.npy").exists()
        and (sample_dir / "atomic_disks.npy").exists()
        and meta_path.exists()
    ):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "sample_id": sample_id,
            "mol_id": mol_id,
            "variant": variant,
            "smiles": smiles,
            "status": "skipped",
            "elapsed": 0.0,
            "num_atoms": len(meta["symbols"]),
            "df_min_hz": meta["df_min_hz"],
            "df_max_hz": meta["df_max_hz"],
        }

    cfg = SimulationConfig(**cfg_dict)
    res = simulate_molecule(
        mol_id=mol_id,
        smiles=smiles,
        cfg=cfg,
        seed=seed,
        variant=variant,
        sample_id=sample_id,
    )

    np.save(sample_dir / "df_clean.npy", res.df_clean)
    np.save(sample_dir / "df_exp.npy", res.df_exp)
    np.save(sample_dir / "atomic_disks.npy", res.atomic_disks)

    meta = {
        "sample_id": sample_id,
        "mol_id": mol_id,
        "variant": variant,
        "smiles": smiles,
        "seed": seed,
        "stack_shape": list(res.df_clean.shape),
        "df_min_hz": float(res.df_clean.min()),
        "df_max_hz": float(res.df_clean.max()),
        "symbols": res.symbols,
        "coords": res.coords.tolist(),
        "charges_mmff94": res.charges.tolist(),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if make_preview:
        save_preview_panel(sample_dir / "preview.png", smiles, res.df_exp, res.atomic_disks)

    return {
        "sample_id": sample_id,
        "mol_id": mol_id,
        "variant": variant,
        "smiles": smiles,
        "status": "ok",
        "elapsed": time.perf_counter() - t0,
        "num_atoms": len(res.symbols),
        "df_min_hz": meta["df_min_hz"],
        "df_max_hz": meta["df_max_hz"],
    }


def load_molecules_csv(csv_path: Path, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            smiles = row.get("smiles") or row.get("SMILES")
            mol_id = row.get("id") or row.get("mol_id") or f"mol_{idx:06d}"
            if smiles:
                items.append((mol_id.strip(), smiles.strip()))
            if limit and len(items) >= limit:
                break
    return items


def run_batch_generation(
    molecules: List[Tuple[str, str]],
    output_dir: Path,
    cfg: Optional[SimulationConfig] = None,
    workers: int = 4,
    variants: int = 1,
    preview_count: int = 4,
    base_seed: int = 42,
) -> Path:
    """Generate a parallel dataset and write `config.json` + `manifest.csv`."""
    cfg = cfg or SimulationConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.save_json(output_dir / "config.json")

    cfg_dict = asdict(cfg)
    tasks = []
    task_idx = 0
    for mol_id, smiles in molecules:
        for v in range(variants):
            sample_id = mol_id if variants == 1 else f"{mol_id}_v{v:02d}"
            tasks.append((
                sample_id,
                mol_id,
                v,
                smiles,
                str(output_dir),
                cfg_dict,
                base_seed + task_idx,
                task_idx < preview_count,
            ))
            task_idx += 1

    print(f"Simulating {len(tasks)} samples ({len(molecules)} molecules x {variants} variants) with {workers} workers...")
    t0 = time.perf_counter()
    records = []
    errors = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker_job, t): t[0] for t in tasks}
        for i, future in enumerate(as_completed(futures), start=1):
            sid = futures[future]
            try:
                rec = future.result()
                records.append(rec)
                print(f"[{i}/{len(tasks)}] {sid} -> {rec['status']} ({rec['elapsed']:.2f}s)")
            except Exception as exc:
                errors += 1
                print(f"[ERROR] {sid}: {exc}", file=sys.stderr)

    records.sort(key=lambda r: r["sample_id"])
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["sample_id", "mol_id", "variant", "smiles", "num_atoms", "df_min_hz", "df_max_hz"],
        )
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s | Saved: {len(records)} | Errors: {errors}")
    print(f"Manifest written to: {manifest_path}")
    if errors:
        raise RuntimeError(f"Dataset generation failed for {errors} sample(s); see errors above.")
    return manifest_path
