"""Check the supplied aggregate table, using only the Python standard library."""
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

TABLE = Path(__file__).with_name("reported.md")
DIGEST = "257df77c45e4a0934aad4cd2f56b8d1f98c6e5583e630ac76db0e7cacd943879"
SCALE = 100000


def cell(x, signed=False):
    """Rounding interval in half-units. Only even results include ties."""
    floor = -SCALE if signed else 0
    return max(2 * floor, 2 * x - 1), min(2 * SCALE, 2 * x + 1), x % 2 == 0


def combine(cells, factor):
    # Both endpoints of the sum are attainable iff all inputs include ties.
    lows, highs, closed = zip(*cells)
    return sum(lows) * factor, sum(highs) * factor, all(closed)


def consistent(control, forest, change, classes):
    """Can one exact mean explain all entries? Inputs in units of 0.00001."""
    if len(classes) != 4 or abs(change) > SCALE:
        return False
    if any(not 0 <= x <= SCALE for x in (control, forest, *classes)):
        return False

    # In eighth-units, the mean of four half-unit cells is their sum.
    # Forest must also equal Control + Change, using that very same mean.
    intervals = [
        combine([cell(x) for x in classes], 1),
        combine([cell(forest)], 4),
        combine([cell(control), cell(change, signed=True)], 4),
    ]
    low = max(a for a, _, _ in intervals)
    high = min(b for _, b, _ in intervals)
    if low != high:
        return low < high
    return all(closed or a < low < b for a, b, closed in intervals)


def audit(data):
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("reported.md differs from the supplied aggregate table")
    rows = []
    for line in data.decode("utf-8").splitlines()[4:]:
        name, count, control, forest, change, *scores = [
            x.strip() for x in line.strip("|").split("|")
        ]
        c, f, d, *xs = [int(Decimal(v) * SCALE) for v in (control, forest, change, *scores)]
        rows.append({
            "row": name, "segments": int(count),
            "metric": "simulation F1" if name == "Simulation → simulation" else "label agreement",
            "control": control, "forest": forest, "change": change,
            "mean_of_printed_classes": format(Decimal(sum(xs)) / (4 * SCALE), ".7f"),
            "difference_of_printed_scores": format(Decimal(f - c) / SCALE, "+.5f"),
            "jointly_consistent": consistent(c, f, d, xs),
        })
    return rows


def main():
    try:
        rows = audit(TABLE.read_bytes())
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
    print(json.dumps(rows, indent=2, ensure_ascii=False))
    return 0 if len(rows) == 3 and all(r["jointly_consistent"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
