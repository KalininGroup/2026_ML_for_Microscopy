"""Package one authorized official blind pass with the frozen A4 predictor."""
import argparse
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import sys
import time
import uuid

import cascade_hunters as ch
import numpy as np

from evaluation.check import DIGESTS, sha, verify
from evaluation.protocol import BASE, pack, predict, validate, write_csv
from evaluation.run import configuration, revision, save
from scripts.frozen_a4 import SPEC, checked_a4
from src.synthetic import FIELDS

COUNT = 240
HEADER = ("id", *BASE)
SUBMISSION = Path("submission")
CSV_NAME = "cascade_hunters.csv"


def check_ids(ids):
    if len(ids) != COUNT or len(set(ids)) != COUNT or not all(ids):
        raise ValueError("Expected 240 unique nonempty official IDs")


def load_maps(root, ids):
    check_ids(ids)
    return {
        pid: {key: np.load(root / pid / f"{key}.npy", allow_pickle=False).astype(float)
              for key in FIELDS}
        for pid in ids
    }


def validate_csv(path, rows, ids, official_ids):
    if validate(rows, ids) != BASE:
        raise ValueError("The frozen predictor must return only the three coordinates")
    check_ids(official_ids)
    if set(ids) != set(official_ids):
        raise ValueError("Predicted IDs do not cover the official cohort")
    expected = dict(zip(ids, rows, strict=True))
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != list(HEADER):
            raise ValueError("Invalid official CSV header")
        for pid, row in zip(sorted(official_ids), reader, strict=True):
            if row != [pid, *(str(expected[pid][key]) for key in BASE)]:
                raise ValueError("CSV row differs from the frozen predictor or ID mapping")


def reserve(folder):
    """Reserve a local attempt. Also reject any prior output, receipt or partial run."""
    if folder.resolve() != folder.absolute():
        raise RuntimeError("Use a local submission directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    if any(p.name != ".gitkeep" for p in folder.iterdir()):
        raise FileExistsError("Existing submission output or attempt. Review it without inference.")
    folder.chmod(0o700)
    attempt = folder / ".blind-attempt"
    attempt.mkdir(mode=0o700)
    return attempt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-once", action="store_true",
                        help="Run a separately authorized blind pass on a checkout with no prior attempt")
    if not parser.parse_args().authorized_once:
        parser.error("Lead authorization is required")
    os.umask(0o077)
    config, record = checked_a4(require_artifact=True)
    attempt = reserve(SUBMISSION)
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex
    record.update(id=run_id, started=now.isoformat(), owner="lead", split="official-blind",
                  command=sys.argv, config=config, expected_rows=COUNT,
                  purpose="One local submission from the Phase 2 selected method",
                  worker_invocations=0)
    save(attempt / "plan.json", record)
    start = time.monotonic()
    try:
        root = verify(".")
        record["snapshot_sha256"] = DIGESTS["."]
        official_ids = ch.pseudo_ids("test")
        ids, payload, record["inputs_sha256"] = pack(load_maps(root / "pseudo/test", official_ids))
        t = time.monotonic()
        record["worker_invocations"] = 1
        rows = predict("a4", config, payload)
        record["prediction_seconds"] = time.monotonic() - t
        if validate(rows, ids) != BASE:
            raise ValueError("Unexpected uncertainty columns")
        candidate = attempt / CSV_NAME
        write_csv(candidate, rows, ids)
        validate_csv(candidate, rows, ids, official_ids)
        if revision() != record["revision"] or configuration(SPEC) != config:
            raise RuntimeError("Frozen inputs changed during inference")
        record.update(csv=CSV_NAME, csv_sha256=sha(candidate), rows=len(rows), columns=HEADER)
        # Publish locally only after validation. Never replace an existing output.
        os.link(candidate, SUBMISSION / CSV_NAME)
        candidate.unlink()
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise RuntimeError(f"Blind attempt failed ({type(exc).__name__}). Retain the attempt.") from None
    finally:
        record["seconds"] = time.monotonic() - start
        record["coordinator_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        record["worker_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        save(attempt / "record.json", record)
    print(f"Validated {record['rows']} rows in {SUBMISSION / CSV_NAME}")
    print("SHA-256", record["csv_sha256"])


if __name__ == "__main__":
    main()
