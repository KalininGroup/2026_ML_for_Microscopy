"""Recreate inspection.csv from three independently supplied, hash-verified aggregate tables."""
import argparse
import csv
import hashlib
import itertools
from pathlib import Path

DIGEST = {
    "study": "e52217bf879581272a5b2dbb6ea4e20c09537dca1b44ec369fe3e40036b9ef1a",
    "emseek": "862e8237b308de2367f13225112ab5218bdaa7151f32f6c60e537e6d6b7bad7a",
    "shifted": "4e722d75627f28ab8c5e6c523d3f7f848f76e0c7d0cb91eccf4da339b3a48f03",
}
RULES = ("continuous", "top40", "top150")
ARMS = ("direct", "completed")
VIEWS = ("native", "noisy", "pooled")


def select(sources, destination):
    output = {}
    for panel, path in sources.items():
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST[panel]:
            raise ValueError(f"Incompatible {panel} aggregate")
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["rule"] not in RULES:
                    continue
                # The shifted panel used only the 20% support.
                if panel != "shifted" and float(row["fraction"]) != 20.:
                    continue
                if panel == "study" and row["band"] != "all":
                    continue
                if panel == "shifted" and (row["law"] != "B" or row["group"] != "all"
                                          or row["arm"] not in ("physical","completed")):
                    continue
                arm = "direct" if row["arm"] == "physical" else row["arm"]
                variant = row[{"study":"condition", "emseek":"stress", "shifted":"view"}[panel]]
                view = {"clean":"native", "read_noise":"noisy"}.get(variant, variant)
                fields = row.get("parents",row.get("fields"))
                record = dict(panel=panel, rule=row["rule"], arm=arm, view=view, fields=fields,
                             **{k:row[k] for k in ("views","truth","calls","hits","miss","false_calls",
                                                   "precision","recall","f1")})
                key=(panel,row["rule"],arm,view)
                if key in output:
                    raise ValueError("Duplicate aggregate row")
                output[key]=record
    keys=list(itertools.product(DIGEST, RULES, ARMS, VIEWS))
    if set(output) != set(keys):
        raise ValueError("Missing or extra aggregate rows")
    with destination.open("x", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(output[keys[0]]))
        w.writeheader()
        for key in keys:
            w.writerow(output[key])
    print("Selected 54 aggregate rows from three supplied sources.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in (*DIGEST, "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a=p.parse_args()
    select({k:getattr(a,k) for k in DIGEST}, a.out)
