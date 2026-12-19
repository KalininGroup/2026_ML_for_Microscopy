import numpy as np
import pytest

pytestmark = pytest.mark.smoke
torch = pytest.importorskip("torch")


def test_set_regressor_shapes_and_padding_is_ignored():
    from semafas.model import N_CLASSES, SetRegressor

    model = SetRegressor().eval()
    images = torch.rand(2, 3, 1, 64, 64)
    rel = torch.zeros(2, 3, 3)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    with torch.no_grad():
        a = model(images, rel, mask)
        images[1, 1:] = 0.0  # padded slots must not change the answer
        b = model(images, rel, mask)
    assert a.shape == (2, 3, N_CLASSES)
    assert torch.allclose(a[1], b[1], atol=1e-5)


def test_session_folds_hold_out_whole_dates(tmp_path):
    from semafas import volumes

    csv = tmp_path / "volumes.csv"
    csv.write_text("volume_id,acquired_date\nvol_01,2026-03-29\nvol_02,2026-03-29\nvol_03,2026-04-03\n")
    folds = volumes.session_folds(csv)
    assert [f["test"] for f in folds] == [["vol_01", "vol_02"], ["vol_03"]]
    assert all(not set(f["train"]) & set(f["test"]) for f in folds)
    train, val = volumes.inner_split(["a", "b", "c", "d", "e", "f"], n_val=2)
    assert len(val) == 2 and not set(train) & set(val) and np.all(sorted(train + val) == sorted("abcdef"))
