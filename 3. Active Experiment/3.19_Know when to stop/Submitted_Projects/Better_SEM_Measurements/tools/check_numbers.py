"""Check numeric claims marked with HTML comments in the README and summary.

Each marker lists the source fields for the numbers on its line, in order.
A CSV field is followed by its policy and optional cap, separated by slashes.
Dates, identifiers, and unmarked method settings are outside the result checks.
"""

import csv
import json
import re
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("README.md", "docs/summary_draft.md")
MARKER = re.compile(r"<!-- csv ([^<>]+) -->\s*$")
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?!\w|\.\d)")


def read_macro_rows(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["specimen"] == "macro_3"]


def main():
    summary = {
        (row["policy"], Decimal(row["upgrade_fraction_cap"])): row
        for row in read_macro_rows("metric_summary.csv")
    }
    seeds = read_macro_rows("per_seed_metrics.csv")
    config = json.loads((ROOT / "config_frozen.json").read_text(encoding="utf-8"))

    def expected(source):
        if source == "tolerance_pp":
            return Decimal(str(config[source]))
        field, policy, *cap = source.split("/")
        tier = Decimal(cap[0]) if cap else Decimal(0)
        row = summary[policy, tier]
        if field == "cost_million":
            return Decimal(row["cost_proxy_total"]) / 1_000_000
        if field == "cost_pct_of_fusion":
            fusion = summary["rf_high_pair", Decimal(0)]
            return 100 * Decimal(row["cost_proxy_total"]) / Decimal(fusion["cost_proxy_total"])
        if field == "random_beats_sequential":
            sequential = Decimal(summary["rf_sequential", tier]["mae_all_pp"])
            runs = [seed for seed in seeds if seed["policy"] == policy
                    and Decimal(seed["upgrade_fraction_cap"]) == tier]
            if len(runs) != int(row["n_runs"]):
                raise ValueError(f"Expected {row['n_runs']} seed rows, found {len(runs)}")
            return Decimal(sum(Decimal(seed["mae_all_pp"]) < sequential for seed in runs))
        if field.endswith("_pct"):
            return 100 * Decimal(row[field.removesuffix("_pct")])
        return Decimal(row[field])

    total = different = config_checks = 0
    for document in DOCUMENTS:
        document_checks = 0
        for line_number, line in enumerate(
            (ROOT / document).read_text(encoding="utf-8").splitlines(), start=1
        ):
            if "<!-- csv" not in line:
                continue
            marker = MARKER.search(line)
            if marker is None:
                raise SystemExit(f"{document}:{line_number}: malformed numeric check marker")
            sources = marker[1].split()
            actual = NUMBER.findall(line[:marker.start()])
            if len(actual) != len(sources):
                raise SystemExit(
                    f"{document}:{line_number}: found {len(actual)} values for {len(sources)} sources"
                )
            for value, source in zip(actual, sources, strict=True):
                shown = Decimal(value)
                reference = expected(source).quantize(Decimal(1).scaleb(shown.as_tuple().exponent))
                document_checks += 1
                config_checks += source == "tolerance_pp"
                if shown != reference:
                    different += 1
                    print(f"{document}:{line_number}: {source}: found {value}, expected {reference}")
        if not document_checks:
            raise SystemExit(f"{document}: no numeric checks")
        total += document_checks
        print(f"{document}: {document_checks} values")

    print(f"Checked {total} values ({total - config_checks} CSV, {config_checks} frozen config). "
          f"Mismatches: {different}.")
    return int(different != 0)


if __name__ == "__main__":
    raise SystemExit(main())
