"""Recreate the Otsu gate on set B. Only donor centres supply training labels."""

import sys
from collections import defaultdict
from math import isfinite

from .dataset import LONG, QUICK, crop, fields, locations, pixel_hash, scan_id
from .files import check, checked

# DL4EM/michack3-reliable-sem at 9521d94c5ecef9b7bf823643dae11a317b577593.
CORE_SHA256 = "2a8b20db0f817f21ba424a316ee1467b0d6f1afc3da2375cacdd72c355d0eed2"


def blocks(regions):
    """Use the original test-fold order to break ties, including zero scores."""
    groups = defaultdict(list)
    for region in regions:
        for site in locations(region):
            if site["panel"] == "shift2":
                groups[region["specimen"], site["window"]].append((region, site))
    check(len(groups) == 24, "Expected 24 specimen/window groups")
    for (specimen, _), group in groups.items():
        check(len({s["scan"] for _, s in group}) == len(group) == 4, "Bad gate group")
        yield specimen, group


def upgrades(scores):
    """The starter buys two long scans per four short scans, before scoring."""
    check(len(scores) == 4 and all(isfinite(x) and x >= 0 for x in scores), "Bad risks")
    return set(sorted(range(4), key=scores.__getitem__, reverse=True)[:2])


def crop_predictor(images, model):
    """Load each frame at most once in this fold and check every purchased crop."""
    import numpy as np
    from PIL import Image

    frames = {}

    def predict(region, site, view):
        number = scan_id(region, view)
        if number not in frames:
            path = images / f"{number}.png"
            with Image.open(path) as image:
                frames[number] = np.asarray(image.convert("L"))
        pixels = crop(frames[number], site)
        check(pixel_hash(pixels) == site[view], f"Wrong crop of image {number}")
        return model.predict(pixels, view)

    return predict


def rebuild(starter):
    """Run the pinned starter on registered pixels without reading the set B labels."""
    src = starter.resolve() / "src"
    code = checked(src / "reliable_sem/core.py", CORE_SHA256)
    sys.path.insert(0, str(src))
    try:
        from reliable_sem import core
    finally:
        sys.path.pop(0)
    check(code.samefile(core.__file__), "Another copy of reliable_sem was loaded")

    data = core.Dataset(starter / "data/processed")
    check(not data.synthetic and data.regions == fields(), "Different HCCI fields")
    groups = defaultdict(list)
    for specimen, group in blocks(data.regions):
        groups[specimen].append(group)
    result = []
    for held, train, test in data.folds():
        print(f"Fitting the Otsu gate on eight donor centres for {held}", flush=True)
        model = core.ThresholdModel("otsu").fit(train, data.image, data.label)
        gate = core.QualityGate().fit(train, data, "otsu")
        check(
            held not in model.training_specimens | gate.training_specimens, "Fold leak"
        )
        check([r for r, _ in groups[held][0]] == test, "Starter order changed")
        predict = crop_predictor(starter / "data/raw/Images", model)
        for group in groups[held]:
            short = [predict(r, s, QUICK) for r, s in group]
            risks = [100 * gate.error_score(p) for p in short]
            selected = upgrades(risks)
            for i, (region, site) in enumerate(group):
                buy = i in selected
                result.append(
                    {
                        "scan": site["scan"],
                        "panel": site["panel"],
                        "window": site["window"],
                        "x": site["x"],
                        "y": site["y"],
                        "specimen": held,
                        "risk_pp": risks[i],
                        "short": short[i].fraction,
                        "long": predict(region, site, LONG).fraction if buy else "",
                        "short_sha256": site[QUICK],
                        "long_sha256": site[LONG] if buy else "",
                    }
                )
    return result
