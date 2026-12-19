"""Real-data integration smoke test (skipped cleanly if the official NHF file is absent)."""
from pathlib import Path
import numpy as np
import pytest

from force_recon.data import describe_file, discover_files, read_force_blocks, sample_chunk_ranges
from force_recon.models import fit_pca, reconstruct
from force_recon.metrics import curve_errors
from force_recon.sampling import make_mask, retained_count

DATA = Path(__file__).resolve().parents[2] / "datasets" / "1.14"
FILES = discover_files(DATA, Path(__file__).resolve().parents[2] / "execution-tracking") if DATA.exists() else []


@pytest.mark.skipif(not FILES, reason="official 1.14 NHF files not downloaded")
def test_real_curve_reconstruction_smoke():
    from afm_nhf_io import open_nma
    p = FILES[0]
    info = describe_file(p, "F01")
    assert info.samples >= 100 and info.turn_index > 0
    with open_nma(p) as f:
        m = f.meta
        chunks = sample_chunk_ranges([(0, m.n_points)], 8, 64)
        X, idx = read_force_blocks(f, chunks, "Forward")
    assert X.shape == (512, info.samples)
    assert np.isfinite(X).all()
    # calibrated forces are in the nN range, not volts or raw counts
    assert 0.2 < np.max(np.abs(X)) < 200.0
    model = fit_pca(X[:448], 16)
    k = retained_count(info.samples, 0.1)
    mask = make_mask(info.samples, k, "importance", model["basis"])
    pred = reconstruct("pca", X[448:], mask, model, rank=4, ridge=1e-4)
    assert pred.shape == X[448:].shape and np.isfinite(pred).all()
    e = curve_errors(pred, X[448:], info.turn_index)
    assert np.all(np.isfinite(e["rmse"])) and np.mean(e["rmse"]) < 50.0
