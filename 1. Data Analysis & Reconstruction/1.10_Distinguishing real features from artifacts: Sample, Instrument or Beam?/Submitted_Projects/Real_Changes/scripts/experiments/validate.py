"""Score the 5×CV models on the test set: the 30 labelled challenge recordings, each answered out of fold.

    uv run python -m scripts.experiments.validate        writes reports/validation.json

Our method and the supplied baseline get the same recordings, with 5, 4 and 3 frames. The labels give only the
cause, not when an instrument fault starts, so with fewer frames all 30 are kept, late faults included.
"""
import json

import numpy as np

from scripts.run import (  # the supplied baseline, as run.py loads it
    ENSEMBLE,
    KIT,
    RESULTS,
    classify,
    features,
    table,
)


def main():
    cases, labels = table(KIT / "data" / "cases.csv"), table(KIT / "data" / "dev_labels.csv")
    out = {"validation": "the 30 labelled challenge recordings", "cases": {}, "frames": {}}
    for n in (5, 4, 3):
        name = "evidence.json" if n == 5 else f"evidence-{n}-frames.json"
        evidence = {e["case"]: e for e in json.loads((RESULTS / name).read_text())}
        ours, theirs = {}, {}
        for k in labels:
            d = np.load(KIT / "data" / cases[k]["file"])
            theirs[k] = classify(features(d["frames"][:n], d["stage_nm"][:n], float(cases[k]["pixel_A"])))
            ours[k] = ENSEMBLE.decide(evidence[k], cases[k])
            if n == 5:
                out["cases"][k] = dict(truth=labels[k]["origin"], specimen=cases[k]["specimen"],
                                       ours=ours[k]["origin"], sure=ours[k]["sure"], baseline=theirs[k])
        out["frames"][str(n)] = dict(method=sum(ours[k]["origin"] == labels[k]["origin"] for k in labels),
                                     baseline=sum(theirs[k] == labels[k]["origin"] for k in labels),
                                     cases=len(labels))
    (RESULTS / "validation.json").write_text(json.dumps(out, indent=1) + "\n")
    c = out["cases"].values()
    print("ours", sum(v["ours"] == v["truth"] for v in c), "baseline", sum(v["baseline"] == v["truth"] for v in c),
          "sure", sum(v["sure"] == "sure" for v in c), "sure correct",
          sum(v["sure"] == "sure" and v["ours"] == v["truth"] for v in c), out["frames"])
    for k, v in out["cases"].items():
        if v["ours"] != v["truth"]:
            print("wrong:", k, v)


if __name__ == "__main__":
    main()
