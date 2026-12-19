"""Generate and resume a matched batch of 100 distinct molecular stacks."""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from generate_afm_pilot import ROOT, save_sample, scan_metadata
from molgenesis.simulation.afm_engine import run_ppafm_scans
from molgenesis.simulation.complex_batch import Comparison, batch_config, designs, prepare, required_pixels, scan_config
from molgenesis.simulation.targets import apply_experimental_noise, generate_atomic_disks
import numpy as np

KNOWN = ROOT / "data" / "known_molecules.csv"
FIELDS = ["sample_id", "mol_id", "family", "core", "group", "reference",
          "formula", "smiles", "ring_count", "relief_A", "df_min_hz", "df_max_hz"]


def _worker_init():
    # Keep the native progress meter out of the parent process's progress log.
    if sys.stdout is not None:
        sys.stdout.flush()
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())


def geometry_key(case):
    """Only tip controls share a pose. Keep tilt, torsion, seed and sites in the key."""
    if isinstance(case, Comparison) and case.variant.startswith(("k", "A")):
        return replace(case, variant="base", klat=.34, amplitude_pm=60)
    return case


def _row(case, meta):
    fields = FIELDS + (["variant", "klat_N_m", "amplitude_pm"] if isinstance(case, Comparison) else [])
    return {key: meta[key] for key in fields}


def _write_sample(root, case, cfg, graph, mol, template, stack, disks):
    scan = scan_metadata(cfg)
    scan.update(field_origin_A=cfg.grid_origin, field_cell_A=[cfg.grid_a, cfg.grid_b, cfg.grid_c])
    if template["core_plane_k_kcal_mol_A2"]:
        scan["method"] += " with a harmonic plane restraint during geometry optimization"
    if list(stack.shape) != scan["shape"] or not np.isfinite(stack).all():
        raise ValueError(f"Bad stack for {case.sample_id}")
    graph.SetProp("_Name", case.sample_id)
    meta = dict(template, sample_id=case.sample_id)
    if isinstance(case, Comparison):
        meta.update(variant=case.variant, klat_N_m=case.klat, amplitude_pm=case.amplitude_pm)
    noise_seed = getattr(case, "noise_seed", case.seed)
    if case.family == "site":
        meta.update(panel_id=case.panel_id, noise_seed=noise_seed,
                    site_group=case.groups[0][1], site_index=case.groups[0][0])
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "sample"
        out.mkdir()
        save_sample(out, graph, mol, meta, stack, scan)
        np.save(out / "df_exp.npy", apply_experimental_noise(stack, cfg, noise_seed))
        np.save(out / "atomic_disks.npy", disks)
        out.rename(root / case.sample_id)
    return _row(case, meta)


def simulate_group(root, cases):
    key = geometry_key(cases[0])
    if any(geometry_key(case) != key for case in cases):
        raise ValueError("Cannot reuse a force field across molecular poses")
    graph, mol, meta = prepare(key)
    size = required_pixels(mol.coords)
    configs = [scan_config(case, size) for case in cases]
    stacks = run_ppafm_scans(mol, configs, key.sample_id)
    disks = generate_atomic_disks(mol, stacks[0].shape[1:], configs[0])
    return [_write_sample(root, case, cfg, graph, mol, meta, stack, disks)
            for case, cfg, stack in zip(cases, configs, stacks, strict=True)]


def _completed(root, case):
    folder = root / case.sample_id
    if not folder.exists():
        return None
    files = ("df_clean.npy", "df_exp.npy", "atomic_disks.npy", "metadata.json", "structure.xyz", "structure.sdf")
    if not all((folder / f).is_file() and (folder / f).stat().st_size for f in files):
        raise ValueError(f"Incomplete sample in {folder}. Use a fresh output directory.")
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if meta["sample_id"] != case.sample_id or meta["mol_id"] != case.mol_id:
        raise ValueError(f"Wrong sample ID in {folder}")
    return _row(case, meta)


def simulate(root, case):
    return _completed(root, case) or simulate_group(root, [case])[0]


def batch_path(batch):
    return ROOT / "data" / f"MolGenesis_complex_{batch:03d}"


def export_plan(path, batch=2):
    """Preflight the matched geometries and scan settings without running PPAFM."""
    rows = []
    for case in designs(KNOWN, batch):
        _, mol, meta = prepare(case)
        size = required_pixels(mol.coords)
        row = {key: meta[key] for key in ("sample_id", "mol_id", "core", "group", "variant",
                                          "smiles", "formula", "klat_N_m", "amplitude_pm")}
        row.update(attachment_indices="|".join(str(i) for i, _ in case.groups),
                   tilt_deg=case.tilt, initial_dihedral_deg=case.torsion_deg,
                   optimized_dihedral_deg=meta["pose"].get("dihedral_deg"),
                   pixels=size, spacing_A=.18, span_A=round((size-1)*.18, 2), seed=case.seed)
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def generate(root, workers, batch=1):
    cases = designs(KNOWN, batch)
    root.mkdir(exist_ok=True, parents=True)
    spec = root / "designs.json"
    cfg_file = root / "config.json"
    cfg = batch_config(compact=isinstance(cases[0], Comparison))
    plan = json.dumps([asdict(c) for c in cases], indent=2)
    if spec.exists():
        if spec.read_text() != plan or cfg_file.read_text() != json.dumps(asdict(cfg), indent=2):
            raise ValueError("Incompatible batch configuration. Use a new directory.")
    elif any(root.iterdir()):
        raise FileExistsError(root)
    else:
        cfg.save_json(cfg_file)
        spec.write_text(plan)
    start = time.perf_counter()
    rows, groups = {}, {}
    for case in cases:
        cached = _completed(root, case)
        if cached:
            rows[case.sample_id] = cached
        else:
            groups.setdefault(geometry_key(case), []).append(case)
    print(f"{len(rows)} cached, {len(groups)} field calculations, {workers} workers, "
          f"{os.environ['OMP_NUM_THREADS']} OpenMP threads per worker", flush=True)
    if groups:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as pool:
            jobs = [pool.submit(simulate_group, root, group)
                    for group in sorted(groups.values(), key=len, reverse=True)]
            for job in as_completed(jobs):
                for row in job.result():
                    rows[row["sample_id"]] = row
                print(f"Completed {len(rows)}/{len(cases)} in {time.perf_counter()-start:.1f}s", flush=True)
    if len(rows) != 100 or len({r["smiles"] for r in rows.values()}) != (68 if batch in (2, 3) else 100):
        raise ValueError("Unexpected sample or molecule count")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[cases[0].sample_id].keys())
        writer.writeheader()
        writer.writerows(rows[c.sample_id] for c in cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--omp-threads", type=int, help="OpenMP threads per worker")
    parser.add_argument("--plan-only", type=Path, help="Preflight a comparison batch and write a design CSV")
    args = parser.parse_args()
    if args.workers < 1 or (args.omp_threads is not None and args.omp_threads < 1):
        parser.error("Worker and thread counts must be positive")
    if args.omp_threads:
        os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    if args.plan_only:
        if args.batch not in (2, 3):
            parser.error("--plan-only requires --batch 2 or 3")
        export_plan(args.plan_only, args.batch)
    else:
        generate(args.output or batch_path(args.batch), args.workers, args.batch)
