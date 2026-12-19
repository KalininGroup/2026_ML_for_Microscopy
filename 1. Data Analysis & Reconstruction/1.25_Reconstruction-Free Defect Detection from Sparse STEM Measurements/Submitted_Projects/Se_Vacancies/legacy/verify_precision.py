"""Verify the expanded study using source hashes and independent graph matching."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

root = Path(__file__).resolve().parent
tree = json.loads((root / "wse2-tree.json").read_text(encoding="utf-8-sig"))
by_path = {r["path"]: r for r in tree}
image_hashes = []
for image_id in range(1, 26):
    for kind in ["image", "label", "bbox"]:
        ext = "txt" if kind == "bbox" else "png"
        source = f"atomic_defects/WSe2/{kind}/{image_id}.{ext}"
        data = (root / "data" / source.replace("/", "__")).read_bytes()
        item = by_path[source]
        if "lfs" in item:
            assert hashlib.sha256(data).hexdigest() == item["lfs"]["oid"]
        else:
            assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == item["oid"]
        if kind == "image":
            image_hashes.append(hashlib.sha256(data).hexdigest())
assert len(set(image_hashes)) == 25
calibration_bytes = (root / "precision_calibration.json").read_bytes()
calibration_hash = hashlib.sha256(calibration_bytes).hexdigest()
calibration = json.loads(calibration_bytes)
config_hash = hashlib.sha256((root / "precision_config.json").read_bytes()).hexdigest()
assert calibration["config_sha256"] == config_hash
assert calibration["development_frames"] == ["1", "2", "3"] and not calibration["expanded_labels_used"]
verified = 0
for role, expected in [("development", 84), ("expanded", 560)]:
    out = root / "results" / f"precision_{role}"
    with (out / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == expected
    if role == "expanded":
        run = json.loads((out / "run.json").read_text())
        assert run["frozen_calibration_sha256"] == calibration_hash
        assert run["image_ids"] == [str(i) for i in range(6, 26)]
        assert not run["labels_opened_during_inference"]
    for row in rows:
        image_id, count, method, policy = row["image_id"], row["pixels_per_8x8"], row["method"], row["policy"]
        assert row["config_sha256"] == config_hash and row["calibration_sha256"] == calibration_hash
        raw = np.array(Image.open(root / "data" / f"atomic_defects__WSe2__image__{image_id}.png"))
        indices = np.load(root / "masks" / "provisional_block8_seed125" / f"k{count}.npz")["indices"]
        values = raw.ravel()[indices].astype(float)/255
        digest = hashlib.sha256(indices.astype("<i8").tobytes()+values.astype("<f8").tobytes()).hexdigest()
        assert digest == row["observation_sha256"]
        saved = np.load(out / f"scored_image{image_id}_{method}_{policy}_k{count}.npz")
        points = saved["coordinates_yx"]
        boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
        assert boxes.shape[1] == 5 and np.all(boxes[:,0] == 0)
        truth = boxes[:, [2, 1]]*1024-.5
        distances = np.linalg.norm(points[:, None]-truth[None, :], axis=2)
        match = maximum_bipartite_matching(csr_matrix(distances <= 5), perm_type="column")
        tp = int(np.sum(match >= 0))
        assert tp == int(row["tp"]) and len(points)-tp == int(row["fp"]) and len(truth)-tp == int(row["fn"])
        pi, ti = saved["matched_prediction_indices"], saved["matched_truth_indices"]
        assert len(set(pi)) == len(set(ti)) == tp
        assert np.allclose(distances[pi, ti], saved["errors_px"])
        if len(points)>1:
            assert cKDTree(points).query(points,k=2)[0][:,1].min()>8
        if tp:
            assert np.isclose(saved["errors_px"].mean(), float(row["localization_error_px"]))
        if policy == "development_calibrated":
            choice = [c for c in calibration["choices"] if c["method"] == method and c["pixels_per_8x8"] == int(count)][0]
            assert float(row["threshold"]) == choice["threshold"]
        verified += 1
for method in ["legacy_direct", "lattice_site_direct", "nearest_lattice_sites", "harmonic_lattice_sites"]:
    filename = f"candidates_image1_{method}_k6.npz"
    original = np.load(root / "results" / "precision_smoke" / filename)
    control = np.load(root / "results" / "precision_smoke_input_control" / filename)
    assert np.array_equal(original["coordinates_yx"], control["coordinates_yx"])
    assert np.array_equal(original["scores"], control["scores"])
report = dict(status="PASS", source_files_verified=75, unique_image_files=25,
    expanded_frames=20, scored_metric_rows_verified=verified,
    independent_maximum_matching=True, observed_values_and_coordinates_verified=True,
    frozen_calibration_hash=calibration_hash, thresholds_development_only=True,
    unobserved_pixel_randomization_invariance="bitwise identical for all four methods",
    official_split=None, independent_acquisition_claim=False)
(root / "results" / "precision_comparison" / "verification.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
