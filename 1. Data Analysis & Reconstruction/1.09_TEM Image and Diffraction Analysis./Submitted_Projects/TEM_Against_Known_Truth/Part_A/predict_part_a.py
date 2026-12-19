"""Part A predictions: defocus and astigmatism for the 60 challenge CTF cases, from the trained CNN alone.

    python predict_part_a.py                      # writes the team's predictions.csv (Part A + Part B)
    python predict_part_a.py --test               # also scores the model on our 200-image test set first
    python predict_part_a.py --model path/to/resnet18_full.pt

predictions.csv (in the repo's top folder) is the team's submission: one row for every challenge case, with the
columns the organisers' scorer expects: case, defocus_nm, astigmatism_nm, astigmatism_deg, specimen, a_A.
  * CTF rows (Part A): written here.
  * Diffraction rows (Part B): taken from Part B's own file, ../Part_B/predictions_partB.csv (written by
    Part_B_Notebook.ipynb). If that file is missing, the specimen and a_A already in predictions.csv are kept.
    Either way, running this script never changes Part B's answers.
part_a_info.json records which model made the Part A predictions (file name, SHA-256, validation score).

The model is the ResNet-18 trained on the HPC with HPC/train_ctf_cnn.py (--arch resnet18 --input full), in
HPC/models/ (also looked for in the shared Drive's Part A/HPC/ and Part A/models/).
Needs numpy, pandas and PyTorch.
"""
import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import sys

import numpy as np

PART_A = os.path.dirname(os.path.abspath(__file__))     # this folder (Part_A/)
REPO = os.path.dirname(PART_A)                          # the repository: organisers' data and predictions.csv
sys.path.insert(0, PART_A)
import ctf_pipeline as cp  # noqa: E402

CHALLENGE = os.path.join(REPO, "03-analysis-ground-truth", "data")
TEST_SET = os.path.join(PART_A, "ctf_test_set")
PART_B_FILE = os.path.join(REPO, "Part_B", "predictions_partB.csv")   # Part B's answers
COLUMNS = ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"]
MODEL_NAME = "resnet18_full.pt"
DRIVE_PART_A = os.path.join("Shared drives", "ML_For_Microscopy_Hackathon", "Sheffield-Younguns-1-09", "Part A")


def find_model():
    candidates = [os.path.join(PART_A, "HPC", "models", MODEL_NAME)]
    for sub in ("HPC", "models"):
        candidates += glob.glob(os.path.expanduser(os.path.join("~/Library/CloudStorage", "GoogleDrive-*", DRIVE_PART_A, sub, MODEL_NAME)))
        candidates += glob.glob(os.path.join("/content/drive/Shareddrives", "ML_For_Microscopy_Hackathon",
                                             "Sheffield-Younguns-1-09", "Part A", sub, MODEL_NAME))      # Colab
    for c in candidates:
        if os.path.exists(c):
            return c
    sys.exit(f"model {MODEL_NAME} not found; pass --model PATH")


def short(path):
    """A path for printing, without the Drive account folder (its name contains an email address)."""
    return "Drive: " + path.split(DRIVE_PART_A + os.sep)[-1] if DRIVE_PART_A in path else os.path.relpath(path, REPO)


def read_cases(folder, part="ctf"):
    rows = list(csv.DictReader(open(os.path.join(folder, "cases.csv"))))
    return rows if part is None else [r for r in rows if r["part"] == part]


def predict(cnn, folder):
    rows = read_cases(folder)
    images = np.stack([np.load(os.path.join(folder, r["file"]))["image"] for r in rows]).astype(np.float32)
    for r in rows:                       # the model was trained for this microscope only
        assert float(r["kV"]) == 200 and float(r["Cs_mm"]) == 1.2 and abs(float(r["pixel_A"]) - 0.892857) < 1e-4, r["case"]
        assert images.shape[1:] == (224, 224)
    return [r["case"] for r in rows], cp.cnn_predict(cnn, images)


def score_test_set(cnn):
    """Score the model on our 200-image test set with the organisers' own scorer."""
    sys.path.insert(0, os.path.join(REPO, "03-analysis-ground-truth"))
    import score_analysis
    names, est = predict(cnn, TEST_SET)
    truth = {r["case"]: r for r in csv.DictReader(open(os.path.join(TEST_SET, "TRUTH.csv")))}
    dose = {r["case"]: r["counts_per_px"] for r in read_cases(TEST_SET)}
    scores = {}
    for name, (d, a, t) in zip(names, est):
        s = score_analysis.case_score({"defocus_nm": str(d), "astigmatism_nm": str(a), "astigmatism_deg": str(t)},
                                      {k: truth[name][k] for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")})
        scores.setdefault(dose[name], []).append(s)
    allv = [s for v in scores.values() for s in v]
    print(f"test set ({len(allv)} images): mean score {np.mean(allv):.1f}  ("
          + ", ".join(f"{k}: {np.mean(v):.1f}" for k, v in scores.items()) + f"); below 50: {sum(s < 50 for s in allv)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help=f"path to {MODEL_NAME} (default: search HPC/models and the shared Drive)")
    ap.add_argument("--out", default=os.path.join(REPO, "predictions.csv"))
    ap.add_argument("--part-b", default=PART_B_FILE, help="Part B's predictions (default: ../Part_B/predictions_partB.csv)")
    ap.add_argument("--test", action="store_true", help="score the model on the 200-image test set first (needs ctf_test_set/)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    path = args.model or find_model()
    cnn = cp.load_cnn(path, args.device)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"model: {short(path)}  ({cnn['description']}; sha256 {sha[:12]}; on {cnn['device']})")

    if args.test:
        if os.path.exists(os.path.join(TEST_SET, "TRUTH.csv")):
            score_test_set(cnn)
        else:
            print("test set not found (ctf_test_set/ is made by Part_A_1_local_CNN.ipynb, section 1); skipped")

    names, est = predict(cnn, CHALLENGE)
    ours = {n: {"defocus_nm": f"{d:.2f}", "astigmatism_nm": f"{a:.2f}", "astigmatism_deg": f"{t:.2f}"} for n, (d, a, t) in zip(names, est)}

    # one row per challenge case, in the organisers' order; keep anything Part B has already filled in
    existing, newline = {}, "\n"
    if os.path.exists(args.out):
        existing = {r["case"]: r for r in csv.DictReader(open(args.out))}
        newline = "\r\n" if b"\r\n" in open(args.out, "rb").read() else "\n"     # keep the file's line endings
    if args.part_b and os.path.exists(args.part_b):                             # Part B's own file takes precedence
        existing.update({r["case"]: r for r in csv.DictReader(open(args.part_b)) if r["case"].startswith("diff")})
        if not os.path.exists(args.out):
            newline = "\r\n" if b"\r\n" in open(args.part_b, "rb").read() else "\n"
    rows = []
    for c in read_cases(CHALLENGE, part=None):
        row = {k: "" for k in COLUMNS}
        row["case"] = c["case"]
        old = existing.get(c["case"], {})
        row["specimen"], row["a_A"] = old.get("specimen", ""), old.get("a_A", "")
        if c["part"] == "ctf":
            row.update(ours[c["case"]])
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator=newline)
        w.writeheader(); w.writerows(rows)

    info = {"model_file": os.path.basename(path), "model_sha256": sha, "model": cnn["description"],
            "made": datetime.date.today().isoformat(), "ctf_cases": len(ours),
            "defocus_nm_range": [round(float(est[:, 0].min()), 2), round(float(est[:, 0].max()), 2)],
            "astigmatism_nm_range": [round(float(est[:, 1].min()), 2), round(float(est[:, 1].max()), 2)]}
    json.dump(info, open(os.path.join(PART_A, "part_a_info.json"), "w"), indent=1)
    open(os.path.join(PART_A, "part_a_info.json"), "a").write("\n")

    n_b = sum(1 for r in rows if not r["defocus_nm"])
    filled_b = sum(1 for r in rows if not r["defocus_nm"] and r["specimen"])
    print(f"wrote {short(os.path.abspath(args.out))}: {len(ours)} CTF rows (Part A), {n_b} diffraction rows "
          f"({filled_b} already filled in by Part B)")
    print(f"defocus {info['defocus_nm_range'][0]} to {info['defocus_nm_range'][1]} nm, astigmatism "
          f"{info['astigmatism_nm_range'][0]} to {info['astigmatism_nm_range'][1]} nm "
          "(challenge: -150 to -20 nm, 0 to 40 nm)")


if __name__ == "__main__":
    main()
