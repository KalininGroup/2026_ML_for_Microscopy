"""Train the basal-lamina detector on the annotated images of a data folder.

    python train_detector.py DATA_FOLDER                 # cross-validate, then train on everything
    python train_detector.py DATA_FOLDER --probe         # time a few steps and print an estimate, train nothing
    python train_detector.py DATA_FOLDER --fold 0        # one cross-validation fold only (for parallel jobs)
    python train_detector.py DATA_FOLDER --no-cv         # the final model only

The cross-validation holds out whole tissue regions (see laminascope/detect.py). The final model is written
to models/detector.pt, where the app picks it up on its next start.

DATA_FOLDER must hold each annotated file together with its un-annotated original (Os80_IIb_05_Basallamina.nxs
next to Os80_IIb_05.nxs): the annotated copies carry the annotation tint, so training reads the pixels from the
original and only the mask from the annotated file.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from laminascope import detect  # noqa: E402
from laminascope.io import is_annotated_name, load_image, stem_of  # noqa: E402


def load_annotated(folder, allow_tinted=False):
    out, tinted = [], []
    for f in sorted(glob.glob(os.path.join(folder, "**", "*.nxs"), recursive=True)):
        if not is_annotated_name(f):
            continue
        im = load_image(f)
        if im.mask is not None and im.px_nm:
            if im.name == stem_of(f):       # pixels were not replaced by the un-annotated original
                tinted.append(os.path.basename(f))
            out.append({"image": im.data, "mask": im.mask, "px_nm": im.px_nm, "name": im.name})
    if tinted and not allow_tinted:
        sys.exit("These annotated files have no un-annotated original next to them, so their pixels carry the "
                 "annotation tint and a detector trained on them would learn the tint:\n  " + "\n  ".join(tinted) +
                 "\nPut the originals (same name without the annotation suffix) in the same folder, "
                 "or pass --allow-tinted if these files are known to be clean.")
    return out


def run_fold(tem, held, iters):
    """Train without the held-out images, then score the detector on them."""
    info = detect.train([s for s in tem if s["name"] not in held], "", iters=iters)
    model = info.pop("model")
    det = detect.Detector.__new__(detect.Detector)
    det.model, det.work_nm, det.info = model.eval(), info["work_nm"], info
    scores = {s["name"]: detect.centreline_f1(det.predict(s["image"], s["px_nm"]), s["mask"], s["px_nm"])
              for s in tem if s["name"] in held}
    return {"held_out": held, "scores": scores}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--fold", type=int, default=None,
                    help="run only this cross-validation fold (0-based) and write models/cv_fold_K.json; "
                         "lets the folds run as separate jobs")
    ap.add_argument("--allow-tinted", action="store_true",
                    help="train on annotated files even when their un-annotated original is missing")
    a = ap.parse_args()
    samples = load_annotated(a.data, a.allow_tinted)
    tem = [s for s in samples if s["image"].shape[0] <= 2200]
    print(f"{len(samples)} annotated images found, {len(tem)} of them TEM")
    if a.probe:
        t0 = time.time()
        info = detect.train(tem, "", iters=6, log=lambda *_: None)
        per = info["sec_per_iter"]
        runs = (0 if a.no_cv else a.folds) + 1
        print(json.dumps({"device": info["device"], "sec_per_iter": round(per, 2), "iters_per_run": a.iters, "runs": runs,
                          "estimated_hours": round(per * a.iters * runs / 3600, 1),
                          "setup_s": round(time.time() - t0 - per * 6, 1)}))
        return
    names = [s["name"] for s in tem]
    report = {"folds": []}
    folds = detect.make_folds(names, a.folds)
    model_dir = os.path.dirname(detect.default_checkpoint())
    if a.fold is not None:
        result = run_fold(tem, folds[a.fold], a.iters)
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, f"cv_fold_{a.fold}.json"), "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result))
        return
    if not a.no_cv:
        for held in folds:
            report["folds"].append(run_fold(tem, held, a.iters))
            print(json.dumps(report["folds"][-1]))
    info = detect.train(tem, detect.default_checkpoint(), iters=a.iters)
    info.pop("model")
    report["final"] = info
    with open(os.path.join(os.path.dirname(detect.default_checkpoint()), "training_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("saved", detect.default_checkpoint())


if __name__ == "__main__":
    main()
