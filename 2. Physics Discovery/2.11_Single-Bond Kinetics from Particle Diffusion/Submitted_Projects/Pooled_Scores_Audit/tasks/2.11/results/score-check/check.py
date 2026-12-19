"""Run with python3 check.py. Only the adjacent printed report is required."""
import hashlib
import json
import re
from decimal import Decimal as D
from pathlib import Path

REPORT = Path(__file__).with_name("reported.md")
SHA256 = "55d5a6f35d7cfd4bc662896019f7e8bc105d5b8266b7b0ef7ab625df8a55b233"
HALF = D("0.000005")


def parse(text):
    lines = [line.strip() for line in text.splitlines() if line.strip().startswith("|")]
    if len(lines) != 6 or any(not line.endswith("|") for line in lines):
        raise ValueError("Expected one header, separator and four rows")
    header, rule, *rows = [[v.strip() for v in line[1:-1].split("|")] for line in lines]
    if (len(header) != 7 or header[0] != "Method" or len(set(header)) != 7
            or header[4:] != ["Pooled exact", "Change", "Mean absolute error"]
            or len(rule) != 7 or any(not re.fullmatch(r":?-{3,}:?", v) for v in rule)):
        raise ValueError("Invalid table headings or separator")
    seen = set()
    for label, *cells in rows:
        if not label or label in seen or len(cells) != 6:
            raise ValueError("Missing or repeated row label, or wrong number of cells")
        seen.add(label)
        if any(not re.fullmatch(r"[+-]?[0-9]+\.[0-9]{5}", v) for v in cells):
            raise ValueError(f"{label}: expected five decimal places")
        yield label, tuple(map(D, cells))


def audit(text, digest):
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
        raise ValueError("Transcription differs from the reference copy")
    rows = list(parse(text))
    base, base_error = rows[0][1][3], rows[0][1][5]
    low, high = D(0), D(1)
    results = []
    for index, (label, values) in enumerate(rows):
        a, b, c, pooled, change, error = values
        if not all(0 <= v <= 1 for v in (a, b, c, pooled)) or error < 0:
            raise ValueError(f"{label}: invalid fraction or negative absolute error")

        # A nonnegative weighted average lies between the extreme components.
        # Intersect the possible pool with that range, allowing nearest rounding.
        left = max(D(0), pooled - HALF, min(a,b,c) - HALF)
        right = min(D(1), pooled + HALF, max(a,b,c) + HALF)
        if left > right:
            raise ValueError(f"{label}: pool outside component range after rounding")
        if index == 0:
            if change != 0:
                raise ValueError("A baseline cannot change relative to itself")
            low, high = left, right
        else:
            # One underlying baseline must fit every pool minus its change.
            low = max(low, left - change - HALF)
            high = min(high, right - change + HALF)
            if low > high:
                raise ValueError(f"{label}: no shared baseline fits the rounded changes")

        total = a + b + c
        mean_possible = (max(0, a-HALF) + max(0, b-HALF) + max(0, c-HALF)
                         <= 3 * right and
                         min(1, a+HALF) + min(1, b+HALF) + min(1, c+HALF)
                         >= 3 * left)
        results.append({
            "row": label, "reported_pool": str(pooled),
            "reported_change": f"{change:+.5f}", "printed_difference": f"{pooled-base:+.5f}",
            "change_pp": f"{(pooled-base)*100:+.3f}",
            "change_check": "exact" if change == pooled-base else "rounding compatible",
            "equal_mean": f"{total/3:.8f}", "pool_minus_equal_mean": f"{pooled-total/3:+.8f}",
            "equal_mean_possible_after_rounding": mean_possible,
            "reported_mae": str(error), "printed_mae_difference": f"{error-base_error:+.5f}",
        })
    return {
        "reference_sha256": digest, "rows": results,
        "baseline_interval": [str(low), str(high)],
        "limits": [
            "All changes use the first row. pp means percentage points. MAE means mean absolute error.",
            "Nearest rounding to five places allows half a last digit on either side. "
            "Closed endpoints allow ties because the tie rule is unknown.",
            "Pool range checks allow different nonnegative weights in each row. "
            "Equal means are diagnostics only. Common weights are untested.",
            "Without counts, weights or underlying errors, pooled exact matches and MAE "
            "cannot be independently recomputed. The digest verifies only the supplied copy.",
        ],
    }


def accepts(text, digest):
    try:
        audit(text, digest)
    except ValueError:
        return False
    return True


def check_report():
    return audit(REPORT.read_bytes().decode("utf-8"), SHA256)


if __name__ == "__main__":
    try:
        print(json.dumps(check_report(), indent=2))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Report check failed: {exc}")
