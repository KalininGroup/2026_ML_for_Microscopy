"""Reproduce only the locked A4 artifact from synthetic training."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import resource
import sys
import time
import uuid

from approaches.a4.features import load_vocabulary
from approaches.a4.models import fit_classifier, fit_temperature, save_artifact
from approaches.a4.train import stream_partition
from evaluation.check import sha
from evaluation.run import revision, save
from scripts.frozen_a4 import ARTIFACT, checked_a4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true",
                        help="Place the verified artifact only at a previously absent path")
    args = parser.parse_args()
    os.umask(0o077)
    if args.install and (ARTIFACT.exists() or ARTIFACT.is_symlink()):
        parser.error("The destination already exists")
    config, record = checked_a4(require_artifact=False)
    now = datetime.now(timezone.utc)
    run_id = now.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex
    out = Path("scratch") / "a4-rebuild" / run_id
    if out.absolute() != out.resolve():
        raise RuntimeError("Use a local scratch directory")
    out.mkdir(parents=True, mode=0o700)
    record.update(id=run_id, started=now.isoformat(), owner="lead",
                  purpose="Reproduce the frozen model digest from synthetic training",
                  command=sys.argv, config=config, split="training",
                  train=[0, 4128], calibration=[24000, 24240])
    save(out / "plan.json", record)
    print(out, flush=True)
    start = time.monotonic()
    try:
        vocab, _ = load_vocabulary()
        train = stream_partition(*record["train"], vocab, with_pert=False)
        calibration = stream_partition(*record["calibration"], vocab, with_pert=False)
        model = fit_classifier(train["X_orig"], train["y_cls"], vocab, seed=config["seed"])
        fit_temperature(model, calibration["X_orig"], calibration["y_cls"])
        product = out / ARTIFACT.name
        save_artifact(product, model)
        record["rebuilt_sha256"] = sha(product)
        if record["rebuilt_sha256"] != record["artifact_sha256"]:
            raise RuntimeError("Regeneration did not match the frozen artifact SHA-256")
        if revision() != record["revision"]:
            raise RuntimeError("Repository changed during reproduction")
        if args.install:
            if ARTIFACT.parent.resolve() != ARTIFACT.parent.absolute():
                raise RuntimeError("Use a local artifact directory")
            ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
            # Exclusive creation. The verified scratch output remains separate.
            with ARTIFACT.open("xb") as f:
                f.write(product.read_bytes())
            if sha(ARTIFACT) != record["rebuilt_sha256"]:
                raise RuntimeError("Installed artifact checksum mismatch")
        record["status"] = "complete"
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        record["seconds"] = time.monotonic() - start
        record["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save(out / "record.json", record)
    print("Verified artifact SHA-256", record["rebuilt_sha256"])


if __name__ == "__main__":
    main()
