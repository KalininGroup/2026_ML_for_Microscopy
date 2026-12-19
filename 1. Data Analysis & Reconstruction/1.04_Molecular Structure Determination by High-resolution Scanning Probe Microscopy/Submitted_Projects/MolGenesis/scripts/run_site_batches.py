"""Generate and validate 100-stack archives locally until a fixed deadline."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import ctypes
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from generate_complex_batch import ROOT, _completed, _worker_init, geometry_key, simulate_group
from package_complex_batch import package
from molgenesis.simulation.complex_batch import batch_config, prepare, required_pixels
from molgenesis.simulation.site_series import (
    FLIPS, SiteCase, core_for_batch, digest, has_swaps, panel_groups, site_cases, targets_depth,
)
import numpy as np
from rdkit import Chem

DEFAULT_ROOT = ROOT / "data" / "MolGenesis_site_run"


def write_text(path, text):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def angle_gap(a, b):
    return abs((a-b+180.) % 360.-180.)


def check_panel(cases):
    """Reject the entire comparison if a member fails geometry checks."""
    flips = {}
    anchor_z = None
    try:
        for case in cases:
            _, mol, meta = prepare(case)
            if case.groups[0][1] == "H":
                anchor_z = mol.coords[case.groups[0][0], 2]
            if required_pixels(mol.coords) > 160:
                raise ValueError("Unusually large field of view")
            if case.groups[0][1] in FLIPS and not case.panel_id.endswith(("p01", "p02")):
                alt = replace(case, variant="rot180", torsion_deg=180-case.torsion_deg)
                try:
                    other = prepare(alt)[2]
                except ValueError:
                    continue
                gap = angle_gap(meta["pose"]["dihedral_deg"], other["pose"]["dihedral_deg"])
                if gap >= 90:
                    flips[case.groups[0][1]] = (gap, alt)
    except ValueError as exc:
        return str(exc), {}, None
    return "", flips, anchor_z


def plan(batch, pool):
    # Some sterically constrained cores relax both starting torsions to the
    # same minimum. Try new panels without weakening the rotamer criterion.
    for offset in range(0, 100, 20):
        cases = _plan_candidate(batch, pool, offset)
        if cases is not None:
            return cases
        print(f"Retrying batch {batch:03d} for additional rotamers", flush=True)
    raise ValueError("Insufficient independent controls")


def _plan_candidate(batch, pool, offset):
    # Keep tilt triplets and position pairs together during any geometry retry.
    clusters = ((0, 1, 2), (3, 4), (5,))
    clusters += ((6, 7),) if has_swaps(batch) or targets_depth(batch) else ((6,), (7,))
    clusters += ((8, 9),) if has_swaps(batch) else ((8,), (9,))
    chosen, rotations = {}, {}
    tips = []
    for attempt in range(offset, offset+20):
        proposal = site_cases(batch, attempt)
        pending = [i for i in range(10) if i not in chosen]
        panels = {i: proposal[i*8:i*8+8] for i in pending}
        checks = dict(zip(pending, pool.map(check_panel, panels.values()), strict=True))
        for cluster in clusters:
            if cluster[0] in chosen:
                continue
            if any(checks[i][0] for i in cluster):
                print("Retrying panel", batch, cluster, [checks[i][0] for i in cluster], flush=True)
                continue
            if cluster[0] == 0 and targets_depth(batch) and abs(checks[1][2] - checks[2][2]) <= .25:
                print("Retrying shallow tilt contrast", batch, flush=True)
                continue
            for i in cluster:
                chosen[i] = panels[i]
                rotations[i] = checks[i][1]
            if 0 in cluster:
                tips = proposal[80:96]
        if len(chosen) == 10:
            break
    if len(chosen) != 10:
        raise ValueError("Could not assemble valid complete panels")
    # Prefer different functions. A hindered COOH sometimes has only one minimum.
    flips = []
    candidates = [rotations[i][name] for name in FLIPS for i in (5, 0, 3, 4, 6, 7, 8, 9)
                  if name in rotations[i]]
    for name in FLIPS:
        if len(flips) == 4:
            break
        opts = [(d, c) for d, c in candidates if c.groups[0][1] == name]
        if opts:
            flips.append(max(opts, key=lambda x: x[0])[1])
    for _, c in candidates:
        if len(flips) == 4:
            break
        if c not in flips:
            flips.append(c)
    if len(flips) < 4:
        return None
    cases = [c for i in range(10) for c in chosen[i]] + tips + flips
    if len(cases) != 100 or len({c.sample_id for c in cases}) != 100:
        raise ValueError("Expected 100 distinct scan IDs")
    return cases


def prepare_stage(root, batch, pool):
    cfg = json.dumps(asdict(batch_config(compact=True)), indent=2)
    root.mkdir(exist_ok=True, parents=True)
    spec = root / "designs.json"
    cfg_file = root / "config.json"
    if spec.exists():
        if cfg_file.read_text() != cfg:
            raise ValueError("Incompatible simulation settings")
        cases = []
        for record in json.loads(spec.read_text()):
            record["groups"] = tuple(tuple(a) for a in record["groups"])
            cases.append(SiteCase(**record))
        if len(cases) != 100 or any(c.core != core_for_batch(batch) for c in cases):
            raise ValueError("Incompatible checkpoint")
        return cases
    if any(f.name not in ("config.json", "config.json.part", "designs.json.part") for f in root.iterdir()):
        raise FileExistsError(root)
    cases = plan(batch, pool)
    write_text(cfg_file, cfg)
    write_text(spec, json.dumps([asdict(c) for c in cases], indent=2))
    return cases


def simulate_cases(root, cases, pool):
    rows, work = {}, {}
    for case in cases:
        cached = _completed(root, case)
        if cached:
            rows[case.sample_id] = cached
        else:
            work.setdefault(geometry_key(case), []).append(case)
    jobs = [pool.submit(simulate_group, root, group)
            for group in sorted(work.values(), key=len, reverse=True)]
    for job in as_completed(jobs):
        for row in job.result():
            rows[row["sample_id"]] = row
    write_csv(root / "manifest.csv", [rows[c.sample_id] for c in cases])


def site_labels(root, cases):
    """Use a single frame per panel, independent of the unknown side group."""
    meta = {c.sample_id: json.loads((root / c.sample_id / "metadata.json").read_text()) for c in cases}
    anchors = {c.panel_id: c for c in cases if c.groups[0][1] == "H"}
    if len(anchors) != 10:
        raise ValueError("Missing controls")
    rows = []
    core = Chem.MolFromSmiles(cases[0].smiles)
    for c in cases:
        m = meta[c.sample_id]
        a = anchors[c.panel_id]
        site, name = c.groups[0]
        if (c.tilt, c.angle, c.groups[1:], site) != (a.tilt, a.angle, a.groups[1:], a.groups[0][0]):
            raise ValueError("Mismatched panel geometry")
        if m["mol_id"] != "mol_" + digest(m["smiles"]) or m["site_group"] != name or m["site_index"] != site:
            raise ValueError("Incorrect labels")
        ref = np.asarray(meta[a.sample_id]["coords_A"])
        adjacent = [atom.GetIdx() for atom in core.GetAtomWithIdx(site).GetNeighbors()]
        outward = ref[site, :2] - ref[adjacent, :2].mean(0)
        outward /= np.linalg.norm(outward)
        origin = np.array(m["scan"]["origin_xyz_A"][:2])
        col, row = (ref[site, :2] - origin) / .18
        actual = np.asarray(m["coords_A"])
        shift = float(np.linalg.norm(actual[site, :2] - ref[site, :2]))
        base = meta[replace(c, variant="base").sample_id]
        gap = ""
        if c.variant == "rot180":
            gap = angle_gap(m["pose"]["dihedral_deg"], base["pose"]["dihedral_deg"])
            if gap < 90:
                raise ValueError("Rotamer relaxed back to original state")
        elif c.variant != "base":
            if any(m[k] != base[k] for k in ("coords_A", "charges_mmff94_e", "mol_id")):
                raise ValueError("Tip controls must have identical geometries")
        rows.append(dict(sample_id=c.sample_id, mol_id=c.mol_id, panel_id=c.panel_id, core=c.core,
                         site_index=site, site_group=name, h_control=a.sample_id,
                         base_id=base["sample_id"], variant=c.variant, row_px=row, column_px=col,
                         outward_x=outward[0], outward_y=outward[1], anchor_shift_A=shift,
                         tilt_deg=c.tilt, azimuth_deg=c.angle, klat_N_m=c.klat, amplitude_pm=c.amplitude_pm,
                         pixels=m["scan"]["shape"][1], torsion_deg=m["pose"].get("dihedral_deg", ""),
                         rotamer_gap_deg=gap, fixed_groups="|".join(f"{i}:{g}" for i, g in c.groups[1:])))
    for p in anchors:
        labels = [r["site_group"] for r in rows if r["panel_id"] == p and r["variant"] == "base"]
        if sorted(labels) != sorted(panel_groups(int(p[1:-3]), int(p[-2:]))):
            raise ValueError("Incomplete panel")
    write_csv(root / "site_labels.csv", rows)
    return rows


@contextmanager
def keep_running():
    if os.name == "nt":
        if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            raise OSError("Temporary sleep inhibition failed")
    try:
        yield
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


@contextmanager
def queue_lock(dest):
    # OS locks are released even if Windows or the Python process terminates.
    with (dest / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stage_scans(root, batch, pool):
    start = time.monotonic()
    print(f"{datetime.now().isoformat(timespec='seconds')}  {root.name}  {core_for_batch(batch)}", flush=True)
    cases = prepare_stage(root, batch, pool)
    simulate_cases(root, cases, pool)
    return start, cases, time.monotonic() - start


def generate_one(dest, batch, pool, unpack, *, staged=None, prefetch=None):
    name = f"MolGenesis_complex_{batch:03d}"
    work = dest / ".staging"
    root = work / name
    archive = dest / (name + ".zip")
    checksum = dest / (name + ".zip.sha256")
    index = dest / "index" / name
    done = index / "verified.json"
    if done.exists() and archive.exists() and checksum.exists():
        if archive.stat().st_size != json.loads(done.read_text())["bytes"]:
            raise ValueError(f"Archive size changed for {name}")
        return
    if archive.exists() or checksum.exists() or (dest / name).exists():
        raise FileExistsError(f"Refusing to overwrite {name}")
    start, cases, generated = staged.result() if staged is not None else stage_scans(root, batch, pool)
    labels = site_labels(root, cases)
    sha = package(root, batch, site_cases=cases, pool=pool, on_rendered=prefetch)
    index.mkdir(exist_ok=True, parents=True)
    for fn in ("manifest.csv", "site_labels.csv", "overview.png", "README.md"):
        shutil.copyfile(root / fn, index / fn)
    (work / archive.name).rename(archive)
    (work / checksum.name).rename(checksum)
    record = dict(batch=batch, core=cases[0].core, stacks=len(cases), sha256=sha, bytes=archive.stat().st_size,
                  graphs=len({c.mol_id for c in cases}), max_pixels=max(r["pixels"] for r in labels),
                  max_shift_A=max(r["anchor_shift_A"] for r in labels), simulation_s=round(generated, 2),
                  total_s=round(time.monotonic()-start, 2), finished_utc=datetime.now(timezone.utc).isoformat())
    write_text(done, json.dumps(record, indent=2))
    if unpack:
        root.rename(dest / name)
    else:
        # Only the queue's own verified staging output may be discarded.
        if (root.resolve() != dest.resolve() / ".staging" / name or not done.is_file()
                or not archive.is_file() or not checksum.is_file()):
            raise ValueError("Unsafe scratch path")
        shutil.rmtree(root)
    print(f"Verified {batch:03d}: {record['graphs']} graphs, {record['total_s']} s", flush=True)
    return record


def queue(args):
    import psutil
    dest = args.output.resolve()
    dest.mkdir(exist_ok=True, parents=True)
    failures = 0
    durations = [100.]
    staged = {}
    with queue_lock(dest), keep_running(), ProcessPoolExecutor(
            max_workers=args.workers, initializer=_worker_init) as pool, ThreadPoolExecutor(1) as planner:
        def prefetch(batch):
            # Use only idle slots in the same process pool after the gallery jobs.
            # The planner thread never calls PPAFM or writes the current batch.
            if not args.overlap or batch >= args.start + args.count or (dest / "STOP").exists():
                return
            name = f"MolGenesis_complex_{batch:03d}"
            root = dest / ".staging" / name
            if root.exists() or any((dest / (name + suffix)).exists() for suffix in ("", ".zip", ".zip.sha256")):
                return
            if args.until and args.until.timestamp() - time.time() < max(180, 1.8*max(durations[-6:])):
                return
            if (psutil.virtual_memory().available < 1.8*2**30
                    or shutil.disk_usage(dest).free < (args.reserve_gib + 2)*2**30):
                return
            battery = psutil.sensors_battery()
            if not battery or battery.power_plugged:
                staged[batch] = planner.submit(stage_scans, root, batch, pool)

        for n in range(args.start, args.start + args.count):
            remaining = args.until.timestamp() - time.time() if args.until else float("inf")
            free = shutil.disk_usage(dest).free / 2**30
            battery = psutil.sensors_battery()
            if n not in staged and (remaining < max(110, 1.35*max(durations[-6:])) or (dest / "STOP").exists()):
                print("Queue drained at the checkpoint boundary.", flush=True)
                break
            if free < args.reserve_gib + 1. or (battery and not battery.power_plugged and battery.percent < 30):
                print(f"Resource stop: {free:.1f} GiB free, {battery}", flush=True)
                break
            if psutil.virtual_memory().available < 1.2*2**30:
                print("Memory pressure, stopping between batches.", flush=True)
                break
            try:
                result = generate_one(dest, n, pool, n == args.unpack, staged=staged.pop(n, None),
                                      prefetch=lambda: prefetch(n+1))
                if result:
                    durations.append(result["total_s"])
                failures = 0
            except (ValueError, RuntimeError, AssertionError) as exc:
                failures += 1
                traceback.print_exc()
                write_text(dest / f"error_{n:03d}.txt", traceback.format_exc())
                if failures >= 2:
                    raise
                print(f"Quarantined batch {n}: {exc}", flush=True)
    print("Queue closed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=4)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--omp-threads", type=int, default=4)
    parser.add_argument("--overlap", action="store_true", help="Stage the next batch during ZIP compression")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--reserve-gib", type=float, default=18.)
    parser.add_argument("--unpack", type=int, default=4, help="Also retain this batch unpacked")
    parser.add_argument("--until", type=datetime.fromisoformat, help="ISO timestamp including UTC offset")
    args = parser.parse_args()
    if args.until and args.until.tzinfo is None:
        parser.error("--until needs an explicit UTC offset")
    if min(args.workers, args.omp_threads, args.count) < 1 or args.start < 4 or args.reserve_gib < 0:
        parser.error("Invalid resource limits or batch range")
    os.environ["OMP_NUM_THREADS"] = str(args.omp_threads)
    queue(args)
