"""Verify provenance, matching, paired observations and unobserved-pixel invariance."""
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
config_hash = hashlib.sha256((root / "lattice_config.json").read_bytes()).hexdigest()
tree = json.loads((root / "wse2-tree.json").read_text(encoding="utf-8-sig"))
by_path = {item["path"]: item for item in tree}
for image_id in ["1", "2", "3", "4", "5"]:
    for kind in ["image", "label", "bbox"]:
        ext = "txt" if kind == "bbox" else "png"
        source = f"atomic_defects/WSe2/{kind}/{image_id}.{ext}"
        data = (root / "data" / source.replace("/", "__")).read_bytes()
        entry = by_path[source]
        if "lfs" in entry:
            assert hashlib.sha256(data).hexdigest() == entry["lfs"]["oid"]
        else:
            assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest() == entry["oid"]
verified_rows = 0
for role, expected_rows in [("development", 24), ("additional", 16)]:
    out = root / "results" / f"lattice_{role}"
    with (out / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == expected_rows
    for row in rows:
        image_id, count, method = row["image_id"], row["pixels_per_8x8"], row["method"]
        raw = np.array(Image.open(root / "data" / f"atomic_defects__WSe2__image__{image_id}.png"))
        indices = np.load(root / "masks" / "provisional_block8_seed125" / f"k{count}.npz")["indices"]
        values = raw.ravel()[indices].astype(float)/255
        digest = hashlib.sha256(indices.astype("<i8").tobytes()+values.astype("<f8").tobytes()).hexdigest()
        assert digest == row["observation_sha256"] and config_hash == row["config_sha256"]
        assert int(row["budget"]) == len(indices)
        result = np.load(out / f"predictions_image{image_id}_{method}_k{count}.npz")
        points = result["coordinates_yx"]
        boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
        truth = boxes[:, [2, 1]]*raw.shape-.5
        distances = np.linalg.norm(points[:, None]-truth[None, :], axis=2)
        matching = maximum_bipartite_matching(csr_matrix(distances <= 5), perm_type="column")
        tp = int(np.sum(matching >= 0))
        assert tp == int(row["tp"])
        assert len(points)-tp == int(row["fp"]) and len(truth)-tp == int(row["fn"])
        pi, ti = result["matched_prediction_indices"], result["matched_truth_indices"]
        assert len(set(pi)) == len(set(ti)) == tp
        assert np.allclose(distances[pi, ti], result["errors_px"])
        assert np.all(result["errors_px"] <= 5)
        if len(points) > 1:
            assert cKDTree(points).query(points, k=2)[0][:, 1].min() > 8
        if tp:
            assert np.isclose(result["errors_px"].mean(), float(row["localization_error_px"]))
        paired = [r for r in rows if r["image_id"] == image_id and r["pixels_per_8x8"] == count]
        assert len(paired) == 2 and paired[0]["observation_sha256"] == paired[1]["observation_sha256"]
        if role == "development":
            with (root / "results" / "real_diagnostic_sweep" / "metrics.csv").open() as handle:
                old_rows = list(csv.DictReader(handle))
            old = [r for r in old_rows if r["image_id"] == image_id and r["pixels_per_8x8"] == count]
            assert old[0]["observation_sha256"] == digest
        verified_rows += 1
for method in ["sparse_lattice_deficit", "nearest_then_lattice_deficit"]:
    filename = f"predictions_image1_{method}_k6.npz"
    reference = np.load(root / "results" / "lattice_smoke" / filename)
    control = np.load(root / "results" / "lattice_smoke_input_control" / filename)
    assert np.array_equal(reference["coordinates_yx"], control["coordinates_yx"])
    assert np.array_equal(reference["scores"], control["scores"])
report = dict(status="PASS", input_files_verified=15, metric_rows_verified=verified_rows,
    paired_observations_verified=20, source_config_hash=config_hash,
    independent_maximum_matching=True, matching_errors_verified=True, nms_verified=True,
    old_baseline_observation_match=True, unobserved_pixel_randomization_invariance="bitwise identical predictions and scores",
    official_challenge_validity="NOT_ESTABLISHED")
(root / "results" / "lattice_comparison" / "verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
