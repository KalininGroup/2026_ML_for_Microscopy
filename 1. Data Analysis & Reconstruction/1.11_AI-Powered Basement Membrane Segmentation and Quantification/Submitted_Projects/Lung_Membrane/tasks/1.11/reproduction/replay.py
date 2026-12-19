"""Recalculate the saved TEM means. No images, inference or training."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name, sha):
    path = ROOT / name
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if path.is_symlink() or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{name}: digest mismatch")
    return raw.decode("utf-8")


def main():
    raw = read("scores.csv", "1084796763cd5411731e381d1dc14e2cbe603ed0a7fe0d837eb663abfd87c341")
    rows = list(csv.DictReader(io.StringIO(raw)))
    if [r["case"] for r in rows] != [str(i) for i in range(1, 10)]:
        raise ValueError("expected nine paired cases")
    names = ("single_dice", "ensemble_dice", "ensemble_cldice")
    values = [[float(r[k]) for r in rows] for k in names]
    if not all(0 <= v <= 1 for col in values for v in col):
        raise ValueError("invalid score")
    metrics = [round(mean(v), 4) for v in values]
    wins = sum(ens > single for single, ens in zip(values[0], values[1]))
    ext = json.loads(read("external.json", "bba53a69ddb4c9c2ded263447f86bdf8e315c18e3bef348d2ed80336ac7c32a3"))
    if metrics != [0.6738, 0.6782, 0.8231] or wins != 6:
        raise ValueError(f"unexpected paired comparison {metrics}, wins={wins}")
    if round(ext["dice"], 4) != 0.0422 or round(ext["cldice"], 4) != 0.0449:
        raise ValueError("external summary changed")
    print(f"PASS 1.11 | saved TEM means, n=9 | {dict(zip(names, metrics))} | wins={wins}/9")
    print("Separate four-model SBF-SEM summary, recorded only: Dice 0.0422, clDice 0.0449.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as error:
        raise SystemExit(f"FAIL 1.11: {error}") from error
