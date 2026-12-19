"""Wei import must not score copied raw images against another scene's labels."""

import hashlib
import json
import pickle

import numpy as np
import pytest

from atoms_challenge import prepare
from atoms_challenge.data import read_manifest, read_sample

h5py = pytest.importorskip("h5py")


@pytest.fixture
def wei_source(tmp_path):
    path = tmp_path / "wei.h5"
    keys = ["0000", "0001", "0131", "0144"] + [f"{i:04d}" for i in range(145, 155)]
    dtype = np.dtype([("values_block_0", "f8", (1,)), ("values_block_1", "S32", (3,))])
    rows = np.zeros(len(keys), dtype=dtype)
    reference = np.arange(400, dtype=float).reshape(20, 20)
    with h5py.File(path, "w") as f:
        for i, key in enumerate(keys):
            bad = key in prepare.WEI_BAD_RAW_KEYS
            rows[i] = (
                [10.95 if bad else 15.46],
                [key.encode(), b"simulated" if key == "0131" else b"experimental", b"WS2"],
            )
            image = reference if bad or key == "0144" else reference + i + 1
            xy = np.array([[3., 8.], [7., 9.]])
            if key == "0001":
                xy = xy[::-1]  # same labels despite a different storage order
            elif key == "0144":
                xy = np.array([[4., 4.], [9., 7.], [11., 11.]])
            elif bad:
                xy = np.array([[2., 2.], [10., 10.]])
            f.create_dataset("raw/" + key, data=image)
            f.create_dataset("imgs/" + key, data=np.full((20, 20), i, dtype="u1"))
            f.create_dataset("coords/" + key, data=xy)
        table = f.create_dataset("metadata/table", data=rows)
        table.attrs["values_block_0_kind"] = np.bytes_(pickle.dumps(["pixelsize_pm"]))
        table.attrs["values_block_1_kind"] = np.bytes_(
            pickle.dumps(["key", "Type", "Material_orientation"])
        )
    return path


@pytest.mark.parametrize("audited", [True, False])
def test_wei_excludes_bad_raw_and_preserves_reference(wei_source, tmp_path, monkeypatch, audited):
    before = wei_source.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    if audited:
        monkeypatch.setattr(prepare, "WEI_AUDITED_SHA256", digest)
    with pytest.warns(UserWarning) as notices:
        out = prepare.wei(wei_source, tmp_path / "prepared", digest.upper())
    messages = [str(n.message) for n in notices]
    assert any("Excluded 10" in m for m in messages)
    assert any("differs from the audited" in m for m in messages) == (not audited)
    rows = {r["image_id"]: r for r in read_manifest(out)}
    assert set(rows) == {"wei-0000", "wei-0001", "wei-0144"}
    assert all(r["split"] == "test" for r in rows.values())
    assert rows["wei-0000"]["group_id"] == rows["wei-0001"]["group_id"]
    assert rows["wei-0144"]["group_id"] != rows["wei-0000"]["group_id"]
    image, xy = read_sample(out, rows["wei-0144"])
    np.testing.assert_array_equal(image, np.arange(400).reshape(20, 20))
    np.testing.assert_array_equal(xy, [[4, 4], [9, 7], [11, 11]])
    assert float(rows["wei-0144"]["pixel_size_nm"]) == pytest.approx(.01546)
    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["source_sha256"] == digest
    assert metadata["source_bytes"] == len(before)
    assert metadata["matches_audited_snapshot"] == audited
    assert metadata["n_images"] == 3
    assert metadata["image_key"] == "/raw"
    assert metadata["records"] == {
        "wei-0000": {"material": "WS2"},
        "wei-0001": {"material": "WS2"},
        "wei-0144": {"material": "WS2"},
    }
    assert {e["key"] for e in metadata["excluded_records"]} == prepare.WEI_BAD_RAW_KEYS
    assert len(list((out / "images").glob("*.npz"))) == 3
    assert wei_source.read_bytes() == before


def test_wei_changed_snapshot_not_excluded_by_key_alone(wei_source, tmp_path):
    with h5py.File(wei_source, "r+") as f:
        f["raw/0145"][...] = np.flipud(f["raw/0144"][()])
    digest = hashlib.sha256(wei_source.read_bytes()).hexdigest()
    with pytest.warns(UserWarning) as notices:
        out = prepare.wei(wei_source, tmp_path / "prepared", digest)
    assert any("differs from the audited" in str(n.message) for n in notices)
    assert any("Excluded 9" in str(n.message) for n in notices)
    assert "wei-0145" in {r["image_id"] for r in read_manifest(out)}
    # Admission is not a claim that a changed file's registration is validated.
    assert not json.loads((out / "metadata.json").read_text())["matches_audited_snapshot"]


def test_wei_wrong_checksum_fails_before_output(wei_source, tmp_path):
    out = tmp_path / "prepared"
    with pytest.raises(ValueError, match="SHA256 does not match"):
        prepare.wei(wei_source, out, "0" * 64)
    assert not out.exists()
