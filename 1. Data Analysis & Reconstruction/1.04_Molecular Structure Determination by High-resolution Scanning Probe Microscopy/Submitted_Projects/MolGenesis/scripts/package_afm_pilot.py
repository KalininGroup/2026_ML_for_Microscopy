"""Validate, plot and package a complete MolGenesis pilot without rerunning PPAFM."""
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from molgenesis.simulation.pilot import pilot_cases, prepare_case

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem


def validate(folder, row, case):
    graph, mol, expected = prepare_case(case)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    scan = meta["scan"]
    stack = np.load(folder / "df_clean.npy", allow_pickle=False)
    if stack.shape != (16, 128, 128) or stack.dtype != np.float32 or list(stack.shape) != scan["shape"]:
        raise ValueError(f"{folder.name}: unexpected stack format")
    if not np.isfinite(stack).all() or np.any(np.ptp(stack, axis=(1, 2)) == 0):
        raise ValueError(f"{folder.name}: non-finite or constant layer")
    if len({layer.tobytes() for layer in stack}) != len(stack):
        raise ValueError(f"{folder.name}: repeated layer")
    if any(str(meta[k]) != v for k, v in row.items()) or any(
        meta[k] != expected[k] for k in ("mol_id", "sample_id", "smiles", "formula", "symbols",
                                         "attachment_index", "group_indices", "charges_mmff94_e")
    ):
        raise ValueError(f"{folder.name}: inconsistent metadata")
    np.testing.assert_allclose([stack.min(), stack.max()], [meta["df_min_hz"], meta["df_max_hz"]])
    np.testing.assert_allclose(scan["step_xyz_A"], [.16, .16, .1])
    np.testing.assert_allclose(scan["origin_xyz_A"], [-10.16, -10.16, 6.8])
    np.testing.assert_allclose(scan["z_closest_A"], 6.8 + np.arange(16) * .1)
    np.testing.assert_allclose(scan["z_center_A"], 7.4 + np.arange(16) * .1)
    np.testing.assert_allclose(meta["coords_A"], mol.coords, atol=1e-5)
    sdf = Chem.SDMolSupplier(str(folder / "structure.sdf"), removeHs=False)[0]
    xyz = Chem.MolFromXYZFile(str(folder / "structure.xyz"))
    for structure in (sdf, xyz):
        if structure is None or [a.GetSymbol() for a in structure.GetAtoms()] != mol.symbols:
            raise ValueError(f"{folder.name}: atom order differs")
        np.testing.assert_allclose(structure.GetConformer().GetPositions(), mol.coords, atol=1e-5)
    # MMFF uses its own aromaticity model (e.g. the bridging bonds in perylene).
    # Compare both graphs under RDKit's standard SDF sanitization rules.
    Chem.SanitizeMol(graph)
    np.testing.assert_array_equal(Chem.GetAdjacencyMatrix(sdf, useBO=True),
                                  Chem.GetAdjacencyMatrix(graph, useBO=True, force=True))
    pixels = (mol.coords[:, :2] - scan["origin_xyz_A"][:2]) / scan["step_xyz_A"][:2]
    if pixels.min() < 0 or pixels.max() > 127:
        raise ValueError(f"{folder.name}: structure out of bounds")
    return stack, meta


def panel(ax, layer, title):
    ax.imshow(layer, origin="lower", cmap="gray", interpolation="nearest")
    ax.set_title(title, fontsize=9, color="#18384b", loc="left")
    ax.axis("off")


def previews(folder, stack, meta, overview_ax):
    fig, axes = plt.subplots(4, 4, figsize=(8, 9), layout="constrained")
    fig.suptitle(f"{folder.name}    /    closest support height   ·   Δf range per layer", fontsize=12)
    for k, (ax, layer, z) in enumerate(zip(axes.flat, stack, meta["scan"]["z_closest_A"])):
        panel(ax, layer, f"{k:02}   {z:.1f} Å    {layer.min():.1f} … {layer.max():.1f} Hz")
    fig.savefig(folder / "preview.png", dpi=125)
    plt.close(fig)
    # A closer section is more informative for high-relief geometries.
    k = 0 if stack.max() < 10 else 3
    label = meta["core"].title()
    if meta["group"] != "H":
        label += f" · {meta['group']} [{meta['attachment_index']}]"
    if meta["variant"] != "base":
        label += " " + meta["variant"]
    panel(overview_ax, stack[k], f"{label}  /  {meta['scan']['z_closest_A'][k]:.1f} Å")


def package(root):
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cases = pilot_cases()
    if [r["sample_id"] for r in rows] != [c.sample_id for c in cases]:
        raise ValueError("Missing or unexpected pilot samples")
    files = [root / name for name in ("config.json", "manifest.csv", "overview.png", "README.md")]
    fig, axes = plt.subplots(5, 4, figsize=(11, 14), layout="constrained")
    fig.suptitle("MolGenesis   /   CO HR-AFM pilot\n"
                 "Closest support height   ·   20.32 Å across   ·   grayscale scaled per panel",
                 fontsize=14, color="#18384b")
    for row, case, ax in zip(rows, cases, axes.flat, strict=True):
        folder = root / case.sample_id
        stack, meta = validate(folder, row, case)
        previews(folder, stack, meta, ax)
        files.extend(folder / name for name in ("df_clean.npy", "metadata.json", "structure.sdf",
                                                "structure.xyz", "preview.png"))
    fig.savefig(root / "overview.png", dpi=150)
    plt.close(fig)
    guide = (ROOT / "docs" / "afm_pilot.md").read_text(encoding="utf-8")
    (root / "README.md").write_text(guide.replace("../figures/afm_pilot.png", "overview.png"), encoding="utf-8")
    archive = root.with_name(root.name + ".zip")
    tmp = archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(path, path.relative_to(root.parent))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(files):
            raise ValueError("Archive verification failed")
    tmp.replace(archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(f"Validated {len(rows)} stacks. Saved {archive} ({archive.stat().st_size} bytes)")


if __name__ == "__main__":
    package(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "MolGenesis_HR_AFM_pilot")
