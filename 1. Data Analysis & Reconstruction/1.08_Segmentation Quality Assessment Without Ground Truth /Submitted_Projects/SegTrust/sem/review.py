"""V3.5. Review three machine masks, estimate quality and flag likely label errors."""
import json

import joblib
import numpy as np
from PIL import Image

from regions import export_sem_queue
from sem import boundaries, cracks, edges, localizer, quality, walls
from sem.common import ROOT, seed, sha, write
from sem.features import context, describe, normalize
from sem.outputs import alternate, hotspots, pack, render, risk, viewdata


def predict(image, masks):
    """Start with one shared label distribution, then refine cracks and boundaries."""
    seed(391)
    fields = localizer.predict(
        [localizer.models(0), localizer.models(1)], normalize(image), masks
    )
    support = json.loads((ROOT / "support_validation.json").read_text())
    if not support["advance"] or support["weights"] != sha(ROOT / "support.joblib"):
        raise ValueError("Boundary model differs from its calibration.")
    p = boundaries.apply_support(
        image, masks, fields, joblib.load(ROOT / "support.joblib")
    )
    ctx = context(image)
    x = np.stack([list(describe(m, ctx).values()) for m in masks])
    areas = np.stack([np.bincount(m.ravel(), minlength=5) for m in masks])
    estimates = quality.estimates(
        joblib.load(ROOT / "quality.joblib"),
        quality.quality_features(masks, fields, x),
        areas,
    )
    estimates = quality.enhance(
        image, masks, fields, p, estimates, support["setting"]["threshold"]
    )
    p, _ = boundaries.localize(image, masks, fields)
    p, _, estimates = cracks.combine_models(image, masks, fields, p, estimates)
    p, _ = edges.refine(image, masks, fields, p)
    p, threshold = walls.refine(image, masks, fields, p)
    return p, threshold, estimates


def run(image, masks, dst):
    probabilities, cutoff, values = predict(image, masks)
    assets = {"SEM": pack(np.rint(normalize(image) * 255).astype("uint8"))}
    records, table, classes = [], [], []
    for position, (mask, (est, rates)) in enumerate(zip(masks, values), 1):
        key = str(position)
        score = risk(probabilities, mask)
        alt = alternate(probabilities, mask)
        flagged = score >= cutoff
        rank = 1 + sum(v[0]["dice"] > est["dice"] for v in values)
        records.append(
            dict(
                id="SEM",
                slot=key,
                split="inference",
                rates=[viewdata(r) for r in rates],
                windows=hotspots(score, cutoff),
                dice=est["dice"],
                iou=est["iou"],
                rank=rank,
                info="Three machine predictions · no reference supplied · Full-height wall review",
            )
        )
        assets["SEM_" + key] = pack(np.stack([score, mask * 8 + alt, mask], 2))
        assets["draft_" + key] = pack(np.where(flagged, alt, mask).astype("uint8"))
        table.append(
            dict(position=position, rank=rank, **est, flagged=int(flagged.sum()))
        )
        classes.extend(dict(position=position, **r) for r in rates)
        # Reserve zero for unflagged pixels, including where background is the proposed label.
        for name, z in [
            ("risk", score),
            ("extra", np.where(flagged, mask + 1, 0)),
            ("missed", np.where(flagged, alt + 1, 0)),
        ]:
            Image.fromarray(z.astype("uint8")).save(dst / f"{key}_{name}.png")
    write(dst / "quality.csv", table)
    write(dst / "classes.csv", classes)
    (dst / "review.json").write_text(
        json.dumps(
            dict(
                variant="walls",
                locator="walls",
                cutoff=cutoff,
                records=records,
                assessment="posterior",
            ),
            indent=2,
        )
    )
    render(dst / "review.html", records, cutoff, assets)
    export_sem_queue(dst)
    return next(row["position"] for row in table if row["rank"] == 1)
