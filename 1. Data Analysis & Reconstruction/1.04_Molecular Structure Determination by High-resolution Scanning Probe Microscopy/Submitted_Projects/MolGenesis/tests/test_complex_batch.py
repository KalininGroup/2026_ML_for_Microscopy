from collections import Counter
from pathlib import Path

from molgenesis.simulation.complex_batch import (
    batch_config, build_graph, designs, prepare, required_pixels, scan_config,
)
from molgenesis.simulation.molecule import lj_reference_height
import numpy as np
from rdkit import Chem

KNOWN = Path(__file__).resolve().parents[1] / "data" / "known_molecules.csv"


def test_unique_structures_across_batches():
    all_smiles = set()
    for batch in (1, 4):
        cases = designs(KNOWN, batch)
        assert len(cases) == len({c.sample_id for c in cases}) == 100
        assert set(Counter(c.core for c in cases).values()) == {4}
        assert sum(c.family == "chain" for c in cases) == 8
        refs = {c.reference for c in cases if c.reference}
        assert refs == ({"TOAT", "TOAT_Cl_2Br", "PTCDA", "H2Pc"} if batch == 1 else set())
        for case in cases:
            graph, _ = build_graph(case)
            smiles = Chem.MolToSmiles(graph)
            assert smiles not in all_smiles
            all_smiles.add(smiles)
    matched = designs(KNOWN, 2)
    assert len({c.sample_id for c in matched}) == 100
    assert Counter(c.core for c in matched) == dict.fromkeys(
        ["pentacene", "pyrene", "perylene", "tetracene"], 25)
    by_id = {}
    for case in matched:
        smiles = Chem.MolToSmiles(build_graph(case)[0])
        assert smiles not in all_smiles
        assert by_id.setdefault(case.mol_id, smiles) == smiles
    assert len(by_id) == len(set(by_id.values())) == 68


def test_matched_controls_and_fov():
    cases = designs(KNOWN, 2)
    for core in {c.core for c in cases}:
        group = [c for c in cases if c.core == core]
        for label in ("OH", "OCH3"):
            pair = [prepare(c)[2]["pose"]["dihedral_deg"] for c in group
                    if c.torsion_deg is not None and c.groups[0][1] == label]
            assert len(pair) == 2 and np.cos(np.deg2rad(pair[0]-pair[1])) < -.95
        controls = [c for c in group if c.variant.startswith(("k", "A"))]
        assert len({c.mol_id for c in controls}) == 1
        base = next(c for c in group if c.mol_id == controls[0].mol_id and c.variant == "base")
        assert {(c.klat, c.amplitude_pm) for c in controls} == {
            (.25, 60), (.50, 60), (.34, 50), (.34, 70)}
        coords = prepare(base)[1].coords
        for c in controls:
            np.testing.assert_array_equal(prepare(c)[1].coords, coords)
            assert scan_config(c).amplitude * 50 == c.amplitude_pm
    pixels = required_pixels(np.array([[13., 0., 0.]]))
    cfg = scan_config(cases[0], pixels)
    assert pixels > 128 and cfg.scan_max[0] >= 14.33
    assert cfg.scan_step[:2] == (.18, .18)


def test_complex_scan_and_ring_labels():
    cfg = batch_config()
    extent = np.subtract(cfg.scan_max, cfg.scan_min)
    np.testing.assert_allclose(extent / cfg.scan_step + 1, [128, 128, 16])
    cases = designs(KNOWN)
    for case in [c for c in cases if c.reference] + [cases[72], cases[-1]]:
        graph, mol, meta = prepare(case)
        assert abs(lj_reference_height(mol.coords, mol.symbols)) < .00006
        assert np.all(np.abs(mol.coords[:, :2]) < cfg.scan_max[:2])
        for group in meta["attachments"]:
            assert graph.GetBondBetweenAtoms(group["attachment_index"], group["group_indices"][0])
        sizes = sorted(map(len, meta["ring_indices"]))
        if case.reference == "H2Pc":
            assert sizes == [5]*4 + [6]*4 + [16]
        elif case.reference == "PTCDA":
            assert sizes == [6]*7
        for ring, center in zip(meta["ring_indices"], meta["ring_centers_A"], strict=True):
            np.testing.assert_allclose(mol.coords[ring].mean(axis=0), center)


def test_perylene_matrix_and_variants():
    cases = designs(KNOWN, 3)
    assert len({c.sample_id for c in cases}) == 100
    assert {c.core for c in cases} == {"perylene"}
    base = [c for c in cases if c.variant == "base"]
    assert Counter(len(c.groups) for c in base) == {1: 7, 2: 49, 3: 12}
    pairs = {c.groups for c in base if len(c.groups) == 2}
    groups = ("OH", "NH2", "CH3", "CH2CH3", "COOH", "OCH3", "CHO")
    assert pairs == {((2, a), (11, b)) for a in groups for b in groups}
    previous = {Chem.MolToSmiles(build_graph(c)[0]) for n in (1, 2) for c in designs(KNOWN, n)}
    by_id = {c.mol_id: Chem.MolToSmiles(build_graph(c)[0]) for c in base}
    assert len(set(by_id.values())) == 68 and previous.isdisjoint(by_id.values())
    for c in cases:
        assert Chem.MolToSmiles(build_graph(c)[0]) == by_id[c.mol_id]
        assert scan_config(c).grid_origin[2] == 1.
    assert batch_config().grid_origin[2] == -5.
