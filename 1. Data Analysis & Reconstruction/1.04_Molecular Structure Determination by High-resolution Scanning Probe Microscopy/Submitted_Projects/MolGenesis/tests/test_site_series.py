import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from molgenesis.site_patches import core_split, extract_patch, registration_stress
from molgenesis.simulation.complex_batch import build_graph, prepare
from molgenesis.simulation.site_series import (
    BENCHMARK, DIFFICULT, GROUPS, PRIMARY, TRANSFER, digest, has_swaps, site_cases, targets_depth,
)


def test_benchmark_cores_are_held_out():
    path = Path(__file__).resolve().parents[1] / "data" / "known_molecules.csv"
    with path.open(encoding="utf-8") as f:
        rows = {r["id"]: r["smiles"] for r in csv.DictReader(f)}
    for batch, core in zip((98, 116, 134), BENCHMARK, strict=True):
        cases = site_cases(batch)
        assert {c.smiles for c in cases} == {rows[core]}
        assert {core_split(c.core) for c in cases} == {"challenge"}


def test_balanced_site_panels_and_graph_ids():
    seen, graph_ids, seeds = set(), {}, set()
    for batch in range(4, 10):
        cases = site_cases(batch)
        assert len(cases) == 100
        assert cases[24].angle != cases[32].angle
        assert cases[24].groups[1:] == cases[32].groups[1:]
        for c in cases:
            assert c.sample_id not in seen and c.noise_seed not in seeds
            seen.add(c.sample_id)
            seeds.add(c.noise_seed)
            smiles = Chem.MolToSmiles(build_graph(c)[0])
            assert c.mol_id == "mol_" + digest(smiles)
            assert graph_ids.setdefault(smiles, c.mol_id) == c.mol_id
        for i in range(10):
            panel = cases[i*8:i*8+8]
            assert {c.groups[0][1] for c in panel} == set(GROUPS)
            assert len({(c.angle, c.tilt, c.seed, c.groups[0][0], c.groups[1:]) for c in panel}) == 1
        for group in DIFFICULT:
            controls = [c for c in cases if c.panel_id.endswith("p00") and c.groups[0][1] == group]
            assert len({c.mol_id for c in controls}) == 1
            assert {(c.klat, c.amplitude_pm) for c in controls} == {
                (.25, 60), (.5, 60), (.34, 50), (.34, 60), (.34, 70)}
    assert {core_split(k) for k in PRIMARY + TRANSFER} == {"train", "val", "test"}
    assert core_split("pentacene") == "test"


def test_targeted_tilt_is_train_only():
    selected = [n for n in range(142, 300) if targets_depth(n)]
    assert 40 < len(selected) < 100
    for batch in selected[:12]:
        cases = site_cases(batch)
        assert core_split(cases[0].core) == "train"
        assert abs(cases[48].tilt) == 6.
        if not has_swaps(batch):
            assert replace(cases[48], tilt=cases[56].tilt, panel_id=cases[56].panel_id) == cases[56]
        a, b = [prepare(cases[i])[1].coords[cases[i].groups[0][0], 2] for i in (8, 16)]
        assert abs(a-b) > .25


def test_isomer_swaps_at_fixed_sites():
    for batch in (58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69):
        cases = site_cases(batch)
        for p in (6, 8):
            left, right = cases[p*8:p*8+8], cases[p*8+8:p*8+16]
            x = next(c for c in left if c.groups[0][1] == right[0].groups[1][1])
            y = next(c for c in right if c.groups[0][1] == left[0].groups[1][1])
            assert (x.seed, x.angle, x.tilt, x.groups[2:]) == (y.seed, y.angle, y.tilt, y.groups[2:])
            assert x.mol_id != y.mol_id
            assert CalcMolFormula(build_graph(x)[0]) == CalcMolFormula(build_graph(y)[0])
            assert [i for i, g in x.groups] == [i for i, g in y.groups]


def test_alignment_and_tilt():
    cases = site_cases(4)
    baseline = prepare(cases[0])[1].coords
    n = Chem.MolFromSmiles(cases[0].smiles).GetNumAtoms()
    for c in cases[:8]:
        _, mol, m = prepare(c)
        assert np.isclose(np.linalg.det(m["pose"]["rotation_matrix"]), 1.)
        assert np.linalg.norm(mol.coords[:n, :2] - baseline[:n, :2], axis=1).max() < .15
    for i in range(8):
        a, b, c = (cases[i+k] for k in (0, 8, 16))
        assert (a.tilt, b.tilt, c.tilt) == (0., -6., 6.)
        assert replace(b, panel_id=a.panel_id, tilt=0.) == replace(c, panel_id=a.panel_id, tilt=0.) == a


def test_sulfur_fluorine_series():
    from molgenesis.simulation.site_series import SF_CORES, panel_groups
    from molgenesis.simulation.molecule import RADII
    from molgenesis.simulation.config import SimulationConfig
    assert (RADII["F"], RADII["S"]) == (1.75, 2.)
    assert {"F", "S"} <= SimulationConfig().disk_params.keys()
    for batch, core in SF_CORES.items():
        cases = site_cases(batch)
        assert len({c.sample_id for c in cases}) == 100
        assert {c.core for c in cases} == {core}
        assert {c.groups[0][1] for c in cases} == {
            "H", "F", "CF3", "CHF2", "OCF3", "SH", "SCH3", "SO2CH3", "SO3H"}
        for i in range(10):
            assert tuple(c.groups[0][1] for c in cases[i*8:i*8+8]) == panel_groups(batch, i)
        for c in cases[:8]:
            graph = build_graph(c)[0]
            assert Chem.GetFormalCharge(graph) == 0
        assert {c.groups[0][1] for c in cases[80:96]} == {"F", "CF3", "SH", "SO2CH3"}


def test_mixed_panels_cover_all_supported_elements():
    from molgenesis.simulation.site_series import MIXED_CORES, panel_groups
    for batch in MIXED_CORES:
        cases = site_cases(batch)
        assert len({c.sample_id for c in cases}) == 100
        for i in range(10):
            assert tuple(c.groups[0][1] for c in cases[8*i:8*i+8]) == panel_groups(batch, i)
        atoms = {a.GetSymbol() for c in cases[:8] for a in Chem.AddHs(build_graph(c)[0]).GetAtoms()}
        assert atoms == {"C", "H", "O", "N", "F", "S", "Cl", "Br"}


def test_known_site_patch_axes_and_coverage():
    assert registration_stress([dict(panel_id="a", anchor_shift_A=".36"),
                                dict(panel_id="b", anchor_shift_A=".04"),
                                dict(panel_id="b", anchor_shift_A=".37")]) == {"b"}
    yy, xx = np.indices((128, 128))
    img = (xx + 100*yy).astype(np.float32)
    stack = np.stack([img + i for i in range(16)])
    label = dict(column_px=50., row_px=62., outward_x=1., outward_y=0.)
    patch, valid = extract_patch(stack, label)
    assert valid.all() and patch.shape == (16, 28, 28) and patch.dtype == np.float32
    assert patch[0, 0, 0] == 44 + 100*48.5
    np.testing.assert_array_equal(np.diff(patch, axis=0), 1.)
    np.testing.assert_array_equal(np.diff(patch, axis=1), 100.)
    np.testing.assert_array_equal(np.diff(patch, axis=2), 1.)
    patch, valid = extract_patch(stack, dict(label, column_px=120.))
    assert not valid.all() and not patch[:, ~valid].any()
    patch, _ = extract_patch(stack, dict(label, outward_x=0., outward_y=1.))
    np.testing.assert_array_equal(np.diff(patch, axis=1), -1.)
    np.testing.assert_array_equal(np.diff(patch, axis=2), 100.)
