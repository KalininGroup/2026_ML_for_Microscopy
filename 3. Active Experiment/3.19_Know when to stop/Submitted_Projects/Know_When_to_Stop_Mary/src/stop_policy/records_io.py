"""Reading and writing record CSVs (no torch needed)."""

import csv

FIELDS = ["kind", "held_out", "trained_on", "specimen", "roi", "view", "modality",
          "true", "pred", "err", "spread", "amb"]
NUMERIC = ("true", "pred", "err", "spread", "amb")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_records(path):
    """Read a records CSV back, converting the numeric columns to float."""
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k in NUMERIC:
                row[k] = float(row[k])
            rows.append(row)
    return rows
