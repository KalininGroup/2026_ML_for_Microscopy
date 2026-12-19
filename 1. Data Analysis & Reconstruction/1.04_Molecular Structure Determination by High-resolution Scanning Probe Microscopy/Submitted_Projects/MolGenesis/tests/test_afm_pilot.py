from molgenesis.simulation.afm_engine import force_scan_config
from molgenesis.simulation.config import SimulationConfig
from molgenesis.simulation.molecule import lj_reference_height
from molgenesis.simulation.pilot import GROUPS, pilot_cases, pilot_config, prepare_case

import numpy as np
from ppafm.common import Fz2df


def test_pilot_valid_convolution_and_legacy_scan():
    cfg = pilot_config()
    dz = cfg.scan_step[2]
    n = round((force_scan_config(cfg).scan_max[2] - cfg.scan_min[2]) / dz) + 1
    assert n == 28 and cfg.amplitude * 50 == 60
    result = Fz2df(np.zeros((2, 3, n)), dz=dz, k0=cfg.k0, f0=cfg.f0, amplitude=cfg.amplitude)
    assert result.shape == (2, 3, 16)
    old = SimulationConfig.from_preset("ai_3d")
    np.testing.assert_allclose(force_scan_config(old).scan_max[2], 8.5)


def test_pilot_alignment_and_identity():
    samples = {}
    for case in pilot_cases():
        graph, mol, meta = prepare_case(case)
        assert case.sample_id not in samples
        samples[case.sample_id] = meta
        assert graph.GetBondBetweenAtoms(case.site, meta["group_indices"][0]) is not None
        assert abs(lj_reference_height(mol.coords, mol.symbols)) <= 0.000051
        assert np.abs(mol.coords[:, :2]).max() < 10.16
        np.testing.assert_allclose(np.linalg.det(meta["pose"]["rotation_matrix"]), 1.)
    assert len(samples) == 20
    assert len({m["smiles"] for m in samples.values()}) == 18
    assert len({m["mol_id"] for m in samples.values()}) == 18
    matched = [m for m in samples.values() if m["core"] == "naphthalene"
               and m["variant"] == "base" and m["attachment_index"] == 1]
    assert {m["group"] for m in matched} == set(GROUPS)
    for m in matched:
        np.testing.assert_allclose(np.array(m["coords_A"])[:10, :2],
                                   np.array(matched[0]["coords_A"])[:10, :2], atol=0.1)
    first = samples["naphthalene_OH_i1_base"]["pose"]
    second = samples["naphthalene_OH_i1_rotamer"]["pose"]
    assert abs(np.cos(np.deg2rad(first["dihedral_deg"] - second["dihedral_deg"])) + 1) < 0.01
