import numpy as np, h5py, tifffile
from src.data_loader import read_array, specs_from_patterns, generate_dataset


def test_hdf5_default_dataset_and_key(tmp_path):
    a = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
    with h5py.File(tmp_path / "v.h5", "w") as f:
        f.create_dataset("other", data=a + 1); f.create_dataset("data", data=a)
    assert np.array_equal(read_array(tmp_path / "v.h5"), a)
    assert np.array_equal(read_array(tmp_path / "v.h5", key="other"), a + 1)


def test_patterns_models_in_subfolders(tmp_path):
    for sub in ("images", "gt", "preds/modelA", "preds/modelB"):
        (tmp_path / sub).mkdir(parents=True)
    for rid in ("img1", "img2"):
        tifffile.imwrite(tmp_path / "images" / f"{rid}.tif", np.zeros((8, 8), np.float32))
        tifffile.imwrite(tmp_path / "gt" / f"{rid}.tif", np.zeros((8, 8), np.uint8))
        for m in ("modelA", "modelB"):
            tifffile.imwrite(tmp_path / "preds" / m / f"{rid}.tif", np.zeros((8, 8), np.uint8))
    tifffile.imwrite(tmp_path / "images" / "orphan.tif", np.zeros((8, 8), np.float32))
    specs, rep = specs_from_patterns(tmp_path, "images/*.tif", "preds/*/*.tif", "gt/*.tif",
                                     variant_regex=r"preds/([^/]+)/")
    assert [s.roi_id for s in specs] == ["img1", "img2"]
    assert set(specs[0].pred_paths) == {"modelA", "modelB"} and specs[0].has_gt
    assert rep["images_without_predictions"] == ["orphan"] and rep["rois_ready"] == 2


def test_patterns_on_standard_synthetic_layout(tmp_path):
    generate_dataset(tmp_path, n_rois=2, n_variants=3)
    specs, rep = specs_from_patterns(tmp_path, "*/image.tif", "*/pred_*.tif", "*/gt.tif",
                                     roi_regex=r"^([^/]+)/", variant_regex=r"pred_([^/.]+)\.tif$")
    assert rep["rois_ready"] == 2 and len(specs[0].pred_paths) == 3 and rep["duplicate_variant_keys"] == 0
