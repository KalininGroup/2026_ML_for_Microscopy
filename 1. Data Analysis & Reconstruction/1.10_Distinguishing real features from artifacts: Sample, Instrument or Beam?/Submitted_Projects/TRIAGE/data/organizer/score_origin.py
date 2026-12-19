"""Score a Challenge 5 submission.

    python score_origin.py predictions.csv TRUTH.csv

predictions.csv has the columns: case, origin (sample, instrument or beam).
The score is 100 x macro-F1 over the test cases. "Contested" counts only graphene and apoferritin, which occur in
all three classes, so the specimen alone cannot decide them. The final score is the mean of the two.
"""
import csv
import sys

ORIGINS = ("sample", "instrument", "beam")
CONTESTED = ("gr", "bio")


def macro_f1(pairs):
    f = []
    for o in ORIGINS:
        tp = sum(t == o and p == o for t, p in pairs)
        fp = sum(t != o and p == o for t, p in pairs)
        fn = sum(t == o and p != o for t, p in pairs)
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100 * sum(f) / len(f)


def score(pred, truth):
    rows = [r for r in truth if r["split"] == "test"]
    pairs = [(r["origin"], pred.get(r["case"], "")) for r in rows]
    hard = [(r["origin"], pred.get(r["case"], "")) for r in rows if r["specimen"] in CONTESTED]
    a, b = macro_f1(pairs), macro_f1(hard)
    return {"all": round(a, 1), "contested": round(b, 1), "final": round((a + b) / 2, 1), "cases": len(pairs)}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        pred = {r["case"]: r["origin"] for r in csv.DictReader(f)}
    with open(sys.argv[2]) as f:
        print(score(pred, list(csv.DictReader(f))))
