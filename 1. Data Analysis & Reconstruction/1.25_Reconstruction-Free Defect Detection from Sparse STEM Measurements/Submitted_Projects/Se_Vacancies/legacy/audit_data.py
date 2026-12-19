"""Inspect official metadata without inventing split or acquisition identities."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
tree = json.loads((root / "wse2-tree.json").read_text(encoding="utf-8-sig"))
manifest = []
for item in tree:
    if item["type"] != "file":
        continue
    path = item["path"]
    if "/._" in path:
        continue
    manifest.append(dict(path=path, bytes=item["size"], git_oid=item["oid"],
                         parent_micrograph=None, acquisition_sequence=None, split=None))
report = dict(status="SPLIT_BLOCKED", files=len(manifest),
              dataset_revision=json.loads((root / "dataset-info.json").read_text(encoding="utf-8-sig"))["sha"],
              note="No split/parent mapping in inspected root, WSe2 listing, or dataset card. Numeric filenames are not acquisition IDs.",
              inspected=[])
for path in sorted((root / "data").glob("*")):
    item = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if path.suffix == ".png":
        data = np.array(Image.open(path))
        item.update(shape=list(data.shape), dtype=str(data.dtype))
        if "label" in path.name:
            colors = np.unique(data.reshape(-1, data.shape[-1]), axis=0) if data.ndim == 3 else np.unique(data)
            item["colors"] = colors.tolist()
    else:
        boxes = np.loadtxt(path, ndmin=2)
        assert boxes.shape[1] == 5 and np.all((boxes[:, 1:] >= 0) & (boxes[:, 1:] <= 1))
        item.update(box_count=len(boxes), classes=np.unique(boxes[:, 0]).tolist())
    report["inspected"].append(item)
(root / "data_manifest.json").write_text(json.dumps(manifest, indent=2))
(root / "data_audit.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
