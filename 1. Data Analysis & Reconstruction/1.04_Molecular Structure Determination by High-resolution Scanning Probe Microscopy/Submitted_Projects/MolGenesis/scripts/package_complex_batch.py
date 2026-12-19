"""Validate and package the 100-molecule HR-AFM batch."""
import argparse
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import time
import json
import zipfile
from pathlib import Path

from generate_complex_batch import batch_path, KNOWN, ROOT
from molgenesis.simulation.complex_batch import build_graph, designs, required_pixels, scan_config
from molgenesis.simulation.molecule import AdsorbedMolecule, lj_reference_height
from molgenesis.simulation.targets import generate_atomic_disks

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

FILES = ("df_clean.npy", "df_exp.npy", "atomic_disks.npy", "structure.sdf", "structure.xyz",
         "metadata.json", "preview.png")
COLORS = {"C": "#193049", "N": "#287ad1", "O": "#db4938", "Cl": "#389254", "Br": "#9b4134"}
COLORS.update(S="#c78900", F="#008a8e")


def validate(folder, row, case):
    meta = json.loads((folder / "metadata.json").read_text())
    if any(str(meta[k]) != v for k, v in row.items()) or meta["sample_id"] != case.sample_id:
        raise ValueError(f"{folder.name}: manifest mismatch")
    clean, noisy, disks = [np.load(folder / f, allow_pickle=False) for f in FILES[:3]]
    coords = np.array(meta["coords_A"])
    size = required_pixels(coords)
    cfg = scan_config(case, size)
    if meta["mol_id"] != case.mol_id:
        raise ValueError(f"{folder.name}: inconsistent grouping")
    for arr in (clean, noisy, disks):
        if arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"{folder.name}: invalid values or dtype")
    for stack in (clean, noisy):
        if stack.shape != (16, size, size) or np.any(np.ptp(stack, axis=(1, 2)) == 0):
            raise ValueError(f"{folder.name}: bad stack")
        if len({a.tobytes() for a in stack}) != 16:
            raise ValueError(f"{folder.name}: repeated layer")
    np.testing.assert_allclose([clean.min(), clean.max()], [meta["df_min_hz"], meta["df_max_hz"]])
    scan = meta["scan"]
    np.testing.assert_allclose(scan["origin_xyz_A"], cfg.scan_min)
    np.testing.assert_allclose([scan["klat_N_m"], scan["peak_to_peak_A"]], [cfg.klat, cfg.amplitude])
    np.testing.assert_allclose(scan["step_xyz_A"], [.18, .18, .1])
    np.testing.assert_allclose(scan["z_closest_A"], 6.8 + .1 * np.arange(16))
    symbols = meta["symbols"]
    mol = AdsorbedMolecule(meta["smiles"], symbols, coords, np.array(meta["charges_mmff94_e"]))
    np.testing.assert_allclose(disks, generate_atomic_disks(mol, (size, size), cfg))
    if np.abs(coords[:, :2]).max() > cfg.scan_max[0] - 1.33 + 1e-6 or abs(lj_reference_height(coords, symbols)) > .00006:
        raise ValueError(f"{folder.name}: coordinates outside the specified frame")
    sdf = Chem.SDMolSupplier(str(folder / "structure.sdf"), removeHs=False)[0]
    xyz = Chem.MolFromXYZFile(str(folder / "structure.xyz"))
    for m in (sdf, xyz):
        if [a.GetSymbol() for a in m.GetAtoms()] != symbols:
            raise ValueError(f"{folder.name}: atom order differs")
        np.testing.assert_allclose(m.GetConformer().GetPositions(), coords, atol=.00001)
    graph, _ = build_graph(case)
    if Chem.MolToSmiles(graph) != meta["smiles"] or rdMolDescriptors.CalcMolFormula(sdf) != meta["formula"]:
        raise ValueError(f"{folder.name}: wrong graph or formula")
    np.testing.assert_array_equal(Chem.GetAdjacencyMatrix(sdf, useBO=True),
                                  Chem.GetAdjacencyMatrix(Chem.AddHs(graph), useBO=True))
    for group in meta["attachments"]:
        if not sdf.GetBondBetweenAtoms(group["attachment_index"], group["group_indices"][0]):
            raise ValueError(f"{folder.name}: broken attachment")
    for ring, center in zip(meta["ring_indices"], meta["ring_centers_A"], strict=True):
        np.testing.assert_allclose(coords[ring].mean(0), center)
    return meta, sdf, clean, noisy, disks


def plot_row(axes, data):
    meta, sdf, clean, noisy, disks = data
    k = 3 if clean.max() > 12 else 0
    z = meta["scan"]["z_closest_A"][k]
    coords = np.array(meta["coords_A"])[:, :2]
    heavy = np.array(meta["symbols"]) != "H"
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in sdf.GetBonds()]
    segments = [coords[[i, j]] for i, j in edges if heavy[i] and heavy[j]]
    half = clean.shape[-1] * meta["scan"]["step_xyz_A"][0] / 2
    extent = (-half, half, -half, half)
    for ax in axes:
        ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
        ax.set_axis_off()
    for ax, layer in zip(axes[:2], (clean[k], noisy[k])):
        ax.imshow(layer, origin="lower", cmap="gray", extent=extent,
                  vmin=clean[k].min(), vmax=clean[k].max(), interpolation="nearest")
        edge = 1.52 - half
        ax.plot([edge, edge + 5], [edge, edge], color="white", lw=2)
    axes[2].imshow(disks, cmap="gray", origin="lower", extent=extent)
    axes[3].add_collection(LineCollection(segments, colors="#536679", linewidths=1.1))
    axes[3].scatter(*coords[heavy].T, s=12, c=[COLORS[s] for s in meta["symbols"] if s != "H"], zorder=3)
    for indices, center in zip(meta["ring_indices"], meta["ring_centers_A"]):
        if len(indices) <= 6:
            axes[3].plot(*center[:2], ".", color="#e59325", markersize=4)
    label = meta["sample_id"]
    if "variant" in meta:
        label = meta["core"].title() + "   " + meta["variant"] + "\n" + " + ".join(
            f"{g['group']} [{g['attachment_index']}]" for g in meta["attachments"])
    axes[0].text(-.04, .5, label + "\n" + meta["formula"] + f"   ·   {z:.1f} Å",
                 ha="right", va="center", transform=axes[0].transAxes, color="#193049", fontsize=9)


def sheet(data, path):
    fig, grid = plt.subplots(len(data), 4, figsize=(12, 2.25*len(data)+.8), squeeze=False)
    fig.subplots_adjust(left=.245, right=.985, bottom=.08/fig.get_figheight(),
                        top=1-.68/fig.get_figheight(), wspace=.04, hspace=.03)
    for axes, sample in zip(grid, data):
        plot_row(axes, sample)
    for ax, title in zip(grid[0], ("Raw Δf", "Synthetic noise", "Atomic target", "Projected bonds")):
        ax.set_title(title, fontsize=11, color="#193049", weight="bold")
    fig.text(.025, 1-.39/fig.get_figheight(), "MolGenesis   /   5 Å scale", color="#136968", weight="bold")
    fig.savefig(path, dpi=135)
    plt.close(fig)


def _render_page(root, number, entries):
    """Validate and render one gallery page. Workers never write to the ZIP."""
    page, hashes = [], []
    for row, case in entries:
        folder = root / case.sample_id
        sample = validate(folder, row, case)
        hashes.append(hashlib.sha256(np.ascontiguousarray(sample[2])).digest())
        sheet([sample], folder / "preview.png")
        page.append(sample)
    path = root / "gallery" / f"{number:02d}.png"
    sheet(page, path)
    return path, hashes


def _write_splits(root, rows, batch):
    paths = []
    if batch not in (2, 3):
        for name, reference in (("reference_series.csv", True), ("other_series.csv", False)):
            paths.append(root / name)
            with paths[-1].open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(r for r in rows if (r["family"] == "reference_series") == reference)
    return paths


def package(root, batch=1, workers=4, *, site_cases=None, pool=None, on_rendered=None):
    start = time.perf_counter()
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 100 or (site_cases is None and
                            len({r["smiles"] for r in rows}) != (68 if batch in (2, 3) else 100)):
        raise ValueError("Unexpected sample or molecule count")
    entries = list(zip(rows, site_cases if site_cases is not None else designs(KNOWN, batch), strict=True))
    guide = {2: "matched_batch.md", 3: "perylene_batch.md"}.get(batch, "complex_batch.md")
    if site_cases is not None:
        guide = "sf_batch.md" if any(c.groups[0][1] == "F" for c in site_cases) else "site_batch.md"
        if any(c.groups[0][1] == "Cl" for c in site_cases):
            guide = "mixed_batch.md"
    (root / "README.md").write_bytes((ROOT / "docs" / guide).read_bytes())
    (root / "gallery").mkdir(exist_ok=True)
    paths = [root / n for n in ("manifest.csv", "config.json", "designs.json", "README.md", "overview.png")]
    splits = [root / "site_labels.csv"] if site_cases is not None else _write_splits(root, rows, batch)
    archive = root.with_name(root.name + ".zip")
    tmp = archive.with_suffix(".zip.tmp")
    pages = [entries[i:i+10] for i in range(0, len(entries), 10)]
    selected = {2: (0, 7, 25, 50, 64, 69, 75, 91), 3: (0, 7, 8, 11, 12, 13, 57, 67)}
    hashes = set()
    if site_cases is not None:
        selected[batch] = range(8)
    with (nullcontext(pool) if pool is not None else ProcessPoolExecutor(max_workers=workers)) as pool:
        jobs = [pool.submit(_render_page, root, i, page) for i, page in enumerate(pages, 1)]
        examples = [validate(root / case.sample_id, row, case)
                    for i, (row, case) in enumerate(entries)
                    if case.reference or i in selected.get(batch, (35, 40, 58, 84, 99))]
        sheet(examples, root / "overview.png")
        if on_rendered is not None:
            on_rendered()
        # Overlap compression with rendering. Retain the original deterministic member order.
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
            for path in paths:
                z.write(path, path.relative_to(root.parent))
            for i, (job, page) in enumerate(zip(jobs, pages, strict=True), 1):
                gallery, digests = job.result()
                hashes.update(digests)
                files = [root / case.sample_id / name for _, case in page for name in FILES]
                files.append(gallery)
                for path in files:
                    z.write(path, path.relative_to(root.parent))
                paths.extend(files)
                if site_cases is None:
                    print(f"Checked and packed {10*i} samples in {time.perf_counter()-start:.1f}s", flush=True)
            for path in splits:
                z.write(path, path.relative_to(root.parent))
            paths.extend(splits)
    if len(hashes) != 100:
        raise ValueError("Duplicate raw stacks")
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(paths):
            raise ValueError("ZIP check failed")
    tmp.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    archive.with_suffix(".zip.sha256").write_text(f"{digest.hexdigest()}  {archive.name}\n")
    print(f"{archive} ({archive.stat().st_size} bytes)")
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4, help="Parallel gallery processes")
    args = parser.parse_args()
    package(args.dataset or batch_path(args.batch), args.batch, args.workers)
