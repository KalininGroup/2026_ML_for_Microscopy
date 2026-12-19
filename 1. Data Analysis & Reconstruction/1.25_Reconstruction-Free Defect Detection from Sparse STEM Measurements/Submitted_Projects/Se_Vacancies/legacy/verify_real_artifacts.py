"""Independent integrity and maximum-cardinality checks on real diagnostic outputs."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parent
tree = json.loads((root / "wse2-tree.json").read_text(encoding="utf-8-sig"))
by_path = {item["path"]: item for item in tree}
for image_id in ["1", "2", "3"]:
    for kind in ["image", "label", "bbox"]:
        ext = "txt" if kind == "bbox" else "png"
        source = f"atomic_defects/WSe2/{kind}/{image_id}.{ext}"
        data = (root / "data" / source.replace("/", "__")).read_bytes()
        entry = by_path[source]
        if "lfs" in entry:
            assert hashlib.sha256(data).hexdigest() == entry["lfs"]["oid"]
        else:
            assert hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == entry["oid"]

mask_root = root / "masks" / "provisional_block8_seed125"
manifest = json.loads((mask_root / "manifest.json").read_text())
previous = np.array([], dtype=int)
for item in manifest["masks"]:
    indices = np.load(mask_root / item["file"])["indices"]
    assert len(np.unique(indices)) == item["budget"]
    assert np.all(np.isin(previous, indices))
    mask = np.zeros((1024, 1024), dtype=int)
    mask.ravel()[indices] = 1
    blocks = mask.reshape(128, 8, 128, 8).sum(axis=(1, 3))
    assert np.all(blocks == item["pixels_per_block"])
    previous = indices

out = root / "results" / "real_diagnostic_sweep"
with (out / "metrics.csv").open() as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 24
for row in rows:
    image_id = row["image_id"]
    count = row["pixels_per_8x8"]
    raw = np.array(Image.open(root / "data" / f"atomic_defects__WSe2__image__{image_id}.png"))
    measurements = np.load(out / f"measurements_image{image_id}_k{count}.npz")
    indices = measurements["indices"]
    values = measurements["values"]
    assert len(indices) == int(row["budget"])
    assert np.array_equal(values, raw.ravel()[indices].astype(float)/255)
    assert np.array_equal(np.ravel_multi_index(measurements["coordinates_yx"].T, raw.shape), indices)
    digest = hashlib.sha256(indices.tobytes() + values.astype("<f8").tobytes()).hexdigest()
    assert digest == row["observation_sha256"]
    predictions = np.load(out / f"predictions_image{image_id}_{row['method']}_k{count}.npz")["coordinates_yx"]
    boxes = np.loadtxt(root / "data" / f"atomic_defects__WSe2__bbox__{image_id}.txt", ndmin=2)
    truth = boxes[:, [2, 1]] * raw.shape - 0.5
    distances = np.linalg.norm(predictions[:, None] - truth[None, :], axis=2)
    # Independent graph algorithm checks match cardinality, not the Hungarian implementation.
    graph_matching = maximum_bipartite_matching(csr_matrix(distances <= 5), perm_type="column")
    tp = int(np.sum(graph_matching >= 0))
    assert tp == int(row["tp"])
    assert len(predictions)-tp == int(row["fp"]) and len(truth)-tp == int(row["fn"])
    if len(predictions) > 1:
        assert cKDTree(predictions).query(predictions, k=2)[0][:, 1].min() > 8
report = dict(status="PASS", input_files_verified=9, nested_block_masks_verified=4,
    metric_rows_verified=len(rows), independent_matching="maximum bipartite cardinality",
    measurement_equality=True, nms_separation=True, official_challenge_validity="NOT_ESTABLISHED")
(out / "verification.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
