"""Final evaluation, run ONCE on AWS after the method is frozen: ladder test, 10 experimental images, Wei.

From experiments/21_r118_atoms/aws:
  rehearsal (validation only, repeat as often as needed):
    python run.py run_final.py --hp tag=entrega_rehearsal3 --min 60 --inst ml.g5.xlarge --name entrega-rehearsal --extra entrega/run_final.py entrega/method entrega/weights
  the real one:
    python run.py run_final.py --hp i-am-sure=yes --min 240 --inst ml.g5.xlarge --name entrega-final --extra entrega/run_final.py entrega/method entrega/weights

Without --i-am-sure only validation images are opened. With it, a marker is written to S3 before the first sealed image is
read, and any later attempt stops there.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
import traceback
import warnings
from pathlib import Path

import boto3

p = argparse.ArgumentParser()
p.add_argument("--i-am-sure", default="no")
p.add_argument("--tag", default="entrega_rehearsal")
a, _ = p.parse_known_args()
SURE = a.i_am_sure == "yes"
TAG = "entrega_final" if SURE else a.tag
if TAG == "entrega_final" and not SURE:
    sys.exit("REFUSED: the tag entrega_final needs --i-am-sure yes")

HERE, W = Path(__file__).resolve().parent, Path("/tmp/entrega")
BUCKET, PREFIX = os.environ["RESULTS_BUCKET"], "datasets/reto118"   # our private results bucket
STARTER = "https://github.com/DL4EM/michack3-trustworthy-atoms/archive/cd3a2869c19a840492ccdd50ed6e9e414465baf3.zip"
SEALED = [("experimental", "test", 10), ("ladder", "test", 4848), ("wei", "test", 94)]   # slowest last; each one is uploaded when it ends
s3 = boto3.client("s3", "us-east-1")


def get(name):
    if not (W / name).exists():
        s3.download_file(BUCKET, f"{PREFIX}/prepared/{name}.tar", str(W / "t.tar"))
        with tarfile.open(W / "t.tar") as t:
            t.extractall(W, filter="data")
    return W / name


def upload(folder):
    for f in folder.rglob("*"):
        if f.is_file():
            s3.upload_file(str(f), BUCKET, f"{PREFIX}/results/{TAG}/{f.relative_to(W / 'out').as_posix()}")


def fingerprint():
    """Identifies exactly which code and weights produced the numbers."""
    files = sorted([*HERE.glob("method/**/*.py"), *HERE.glob("weights/*"), HERE / "run_final.py"])
    return {f.relative_to(HERE).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def evaluate(name, split, expected):
    import matplotlib.pyplot as plt
    from atoms_challenge.data import read_manifest
    from method import report

    data, out, t0 = get(name), W / "out" / f"{name}_{split}", time.time()
    n = len(read_manifest(data, split))
    if n != expected:
        raise ValueError(f"{name}/{split}: {n} images, expected {expected}")
    try:
        tables = report.run(data, split, out)
        for k, t in tables.items():
            print(f"\n== {name}/{split}: {k}\n{t.round(4).to_string(index=False)}", flush=True)
        report.figure(data, split, out)
        if n <= 10:                              # every experimental image, not only two
            report.figure(data, split, out, [r["image_id"] for r in read_manifest(data, split)], "figure_all.png")
        plt.close("all")
        if name == "wei":                        # extra table; its failure must not stop the rest
            try:
                info = wei_info()
                info.to_csv(out / "wei_metadata.csv", index=False)
                print(report.strata(out, info).round(4).to_string(index=False), flush=True)
            except Exception:
                traceback.print_exc()
    finally:
        if out.exists():
            upload(out)                          # whatever exists is kept, even after an error
    print(f"{name}/{split} done in {time.time() - t0:.0f} s", flush=True)


def wei_info():
    """Acquisition metadata of each Wei image (material, pixel size...), read as the official importer does."""
    import h5py
    import pandas as pd
    from atoms_challenge.prepare import load_names

    s3.download_file(BUCKET, f"{PREFIX}/raw/wei_atom.h5", str(W / "wei_atom.h5"))
    with h5py.File(W / "wei_atom.h5") as f:
        table = f["metadata/table"]
        numbers, strings = (load_names(table.attrs[f"values_block_{i}_kind"]) for i in (0, 1))
        rows = [dict(zip(numbers, map(float, r["values_block_0"]))) | dict(zip(strings, [x.decode().rstrip("\x00") for x in r["values_block_1"]])) for r in table]
    info = pd.DataFrame(rows)
    return info.assign(image_id="wei-" + info["key"].astype(object)).astype({"image_id": object})


def claim(key, body=b"{}"):
    """Writes a marker only if it does not exist yet (atomic in S3). False: somebody already started."""
    try:
        s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/results/{TAG}/{key}", Body=body, IfNoneMatch="*")
        return True
    except s3.exceptions.ClientError as e:
        if e.response["Error"]["Code"] not in ("PreconditionFailed", "ConditionalRequestConflict"):
            raise
        return False


def preflight():
    """Validation images only: scores must be sane and large images must fit, before anything sealed is opened."""
    import numpy as np
    from atoms_challenge.data import read_manifest, read_sample
    from atoms_challenge.metrics import localization_metrics, pooled
    from method import confidence, predict

    warnings.filterwarnings("error", message="CONFIDENCE FAILED")     # here it must stop, later it must not
    rows = read_manifest(get("ladder"), "validation")
    f1 = pooled([localization_metrics(predict(x).xy, xy) for r in rows[:: len(rows) // 48] for x, xy in [read_sample(W / "ladder", r)]])["f1"]
    image, _ = read_sample(W / "ladder", rows[6])
    times = {}
    for shape in ((200, 333), (512, 512), (1024, 1024)):      # Wei images are 200 to 1024 px
        t0 = time.time()
        predict(np.tile(image, (8, 8))[: shape[0], : shape[1]])
        times[str(shape)] = round(time.time() - t0, 2)
    print("preflight F1", round(f1, 4), "seconds", times, "confidence", confidence.CONFIDENCE.name, flush=True)
    warnings.filterwarnings("always", message="CONFIDENCE FAILED")
    key = f"lock_test/{time.time_ns()}.json"
    if not claim(key) or claim(key):
        raise SystemExit("REFUSED: the run-once lock does not work")
    print("run-once lock works", flush=True)
    if f1 < 0.95:
        raise SystemExit("REFUSED: the method does not work as in validation; nothing sealed was opened")
    return dict(f1=f1, seconds=times, confidence=confidence.CONFIDENCE.name)


if __name__ == "__main__":
    (W / "out").mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "pandas>=2,<3", "h5py", STARTER], check=True)
    import matplotlib

    matplotlib.use("Agg")
    record = dict(started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), files=fingerprint(), preflight=preflight())
    if SURE:
        if not claim("STARTED.json", json.dumps(record, indent=1)):
            sys.exit(f"REFUSED: the final evaluation was already started. See results/{TAG}/STARTED.json")
    jobs, failed = SEALED if SURE else [("ladder", "validation", 1152)], []
    for j in jobs:
        try:
            evaluate(*j)
        except Exception:                        # one broken dataset must not cost the others
            traceback.print_exc()
            failed.append(j[0])
    (W / "out" / "record.json").write_text(json.dumps(dict(record, failed=failed), indent=1))
    s3.upload_file(str(W / "out" / "record.json"), BUCKET, f"{PREFIX}/results/{TAG}/record.json")
    sys.exit(f"FAILED: {failed}" if failed else 0)
