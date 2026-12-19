import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.evaluation import crossfit as CF
from src.label_free import experiments as E, recon_basic as R
from src.synthetic import benchmark as B

ROOT = Path(__file__).resolve().parents[1]
DATA_OK = (ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c").exists()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.argv = [name]
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_runner_refuses_evaluation_block_without_frozen(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run_synthetic_segmentation.py"), "held_out", "S0", str(tmp_path / "x.csv")],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "require --frozen" in (r.stderr + r.stdout)


@pytest.mark.skipif(not DATA_OK, reason="organizer data not present")
def test_real_training_data_come_only_from_fold_development_fields():
    rec = _load("run_reconstruction")
    for fold in CF.folds():
        pairs, singles, sig, used = rec.fold_dev_data(fold)
        fields = {CF.field_of(u) for u in used}
        assert fields == set(fold.development) and not fields & set(fold.held_out)
        assert len(pairs) == 12 and set(sig) == {"SDM", "PFM"}


def test_leakage_guard_rejects_any_held_out_file():
    fold = CF.folds()[0]
    with pytest.raises(CF.LeakageError):
        CF.assert_no_leakage(fold, [Path("/x/HZO/Position 1/SDM/Z Height_Forward_1.tiff")])


def test_reconstruction_label_constant():
    rec = _load("run_reconstruction")
    assert rec.LABEL == "Reconstructed, not measured data."


def test_hybrid_variants_return_full_size_labels():
    d = B.generate(0)
    f = d["forward"].astype(float); fu = R.r2_average(f, d["backward"].astype(float))[0]
    for v in ("a", "c"):
        lab = E.run_method("S6", dict(img=f, params={"S6_variant": v, "S6_recon": "R2"}, recon={"R0": f, "R2": fu}))
        assert lab.shape == f.shape and lab.max() > 0
