import numpy as np, pytest, tifffile
from src.data_loader import read_array, ROISpec, scan_folder_layout, load_manifest, generate_dataset, validate_arrays


def test_roundtrip_formats(tmp_path):
    a = (np.random.default_rng(0).random((8, 9)) * 255).astype(np.uint8)
    tifffile.imwrite(tmp_path / "a.tif", a); np.save(tmp_path / "a.npy", a); np.savez(tmp_path / "a.npz", x=a)
    for n in ("a.tif", "a.npy", "a.npz"):
        assert np.array_equal(read_array(tmp_path / n), a)


def test_missing_and_unsupported(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_array(tmp_path / "nope.tif")
    (tmp_path / "x.bin").write_bytes(b"0")
    with pytest.raises(ValueError):
        read_array(tmp_path / "x.bin")


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        validate_arrays("r", np.zeros((4, 4), np.float32), {"a": np.zeros((5, 5), bool)})


def test_layout_manifest_and_no_gt_by_default(tmp_path):
    generate_dataset(tmp_path, n_rois=2, ndim=2, n_variants=3)
    specs = scan_folder_layout(tmp_path)
    assert len(specs) == 2 and specs[0].has_gt
    assert specs[0].load().gt is None                      # inference never sees GT
    assert specs[0].load(with_gt=True).gt is not None
    m = load_manifest(tmp_path / "manifest.csv")
    assert len(m) == 2 and set(m[0].pred_paths) == set(specs[0].pred_paths)


def test_multiclass_label_selection(tmp_path):
    img = np.random.default_rng(0).random((16, 16)).astype(np.float32)
    lab = np.zeros((16, 16), np.uint8); lab[2:6, 2:6] = 1; lab[8:12, 8:12] = 2
    tifffile.imwrite(tmp_path / "i.tif", img); tifffile.imwrite(tmp_path / "p.tif", lab)
    s = ROISpec("r", str(tmp_path / "i.tif"), {"v": str(tmp_path / "p.tif")})
    assert s.load({"data": {"foreground_label": 2}}).predictions["v"].sum() == 16
    assert s.load().predictions["v"].sum() == 32
