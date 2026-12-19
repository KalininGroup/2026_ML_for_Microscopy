import json, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import dft_es as D


def _fake(tmp: Path) -> Path:
    """CBr-like toy: 2 atoms + 1 extra point on Br."""
    (tmp / "m.xyz").write_text("2\ntoy\nC 0.0 0.0 0.0\nBr 1.9 0.0 0.0\n")
    ep = (1.9 + 1.6) / D.BOHR
    (tmp / "m_charges.json").write_text(json.dumps({
        "elements": ["C", "Br"], "charges_esp": [0.1, -0.2, 0.1],
        "extra_points_bohr": [[ep, 0.0, 0.0]]}))
    return tmp / "m"


def test_load_splits_atoms_and_extra_points(tmp_path):
    d = D.load(_fake(tmp_path))
    assert d["el"] == ["C", "Br"] and list(d["q"]) == [0.1, -0.2] and list(d["q_ep"]) == [0.1]
    assert np.allclose(d["ep"], [[3.5, 0.0, 0.0]], atol=1e-6)          # Bohr -> Å


def test_load_rejects_count_mismatch(tmp_path):
    stem = _fake(tmp_path)
    c = json.loads((tmp_path / "m_charges.json").read_text()); c["charges_esp"] = [0.1, -0.1]
    (tmp_path / "m_charges.json").write_text(json.dumps(c))
    with pytest.raises(ValueError):
        D.load(stem)


def test_extra_points_only_in_electrostatic_input(tmp_path):
    fa, fe, (a, b) = D.write_inputs(D.load(_fake(tmp_path)), tmp_path / "w")
    atoms, elec = fa.read_text().splitlines(), fe.read_text().splitlines()
    assert atoms[0] == "2" and elec[0] == "3"                          # LJ field: atoms only
    assert [l.split()[0] for l in atoms[2:]] == ["6", "35"]
    assert elec[2:4] == atoms[2:4] and elec[4].split()[4] == "+0.1000"   # extra point = charge-only site
    xs = [float(l.split()[1]) for l in elec[2:]]
    assert abs(xs[2] - xs[1] - 1.6) < 1e-4 and a == b == 20.0          # geometry as-is, same box rule
