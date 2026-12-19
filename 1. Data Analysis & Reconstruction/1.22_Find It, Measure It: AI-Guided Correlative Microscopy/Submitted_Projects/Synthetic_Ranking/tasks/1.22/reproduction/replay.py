"""Arithmetic on already published, rounded summaries only."""
import csv
from decimal import Decimal as D
import hashlib
import io
from pathlib import Path


def main():
    file = Path(__file__).with_name("summary.csv")
    raw = file.read_bytes().replace(b"\r\n", b"\n")
    if file.is_symlink() or hashlib.sha256(raw).hexdigest() != "67b9e7082576552c4df365842c983d6c2785e826b812fb7daf6b39f9daf0c96d":
        raise ValueError("summary digest mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    deltas = {(r["scope"], r["quantity"]): D(r["candidate"]) - D(r["control"]) for r in rows}
    expected = {
        ("synthetic_12", "mean_regret"): D("-0.000276"),
        ("synthetic_switch", "top40_regret"): D("-0.000878"),
    }
    if len(rows) != len(expected) or deltas != expected:
        raise ValueError("summary comparison changed")
    for (scope, metric), change in deltas.items():
        print(f"{scope}: {metric} delta {change:+f}")
    print("PASS 1.22 | rounded published arithmetic only. Synthetic comparisons only.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, ArithmeticError, OSError) as error:
        raise SystemExit(f"FAIL 1.22: {error}") from error
