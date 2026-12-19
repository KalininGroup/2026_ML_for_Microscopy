"""How many frames after a fault starts does the program need to name it, and to be sure? And before the fault
starts, does it say "real sample"? Uses the validation (120): synthetic seeds 21-24, never used for tuning, whose
labels give the start frame of every instrument fault, cut to their first 3, 4 and 5 frames. (The test (30) labels
give only the cause, not the start frame. With 2 frames the program cannot run: it needs 3.)
The answers are the submitted ensemble's (config/cv; a majority vote, as these recordings were in no fold).

    uv run python -m scripts.experiments.onset_study        writes reports/onset_study.json
"""
import json
from collections import Counter

from scripts.experiments.common import RESULTS, SUBMITTED, VALIDATION, datasets


def main():
    report = {}
    for n in (3, 4, 5):
        data = datasets(n)[VALIDATION]
        for e in data.evidence:
            k = e["case"]
            truth = data.labels[k]
            if truth["origin"] == "instrument":
                start = int(truth["onset"]) + 1          # frame number, counted from 1
                group = f"instrument, starts at frame {start}"
                bad_frames = max(0, n - start + 1)       # frames that show the fault
                expected = "instrument" if bad_frames else "sample"
            else:
                group, bad_frames, expected = truth["origin"], None, truth["origin"]
            d = SUBMITTED.decide(e, data.cases[k])
            key = ("correct" if d["origin"] == expected else f"said {d['origin']}") + f", {d['sure']}"
            report.setdefault(group, {}).setdefault(f"{n} frames", Counter())[key] += 1
            if bad_frames is not None:
                report[group][f"{n} frames"]["frames showing the fault"] = bad_frames
    order = ["sample", "beam"] + [f"instrument, starts at frame {s}" for s in (2, 3, 4, 5)]
    report = {"set": f"{VALIDATION}, submitted ensemble (majority vote)"} | \
             {g: {n: dict(c) for n, c in report[g].items()} for g in order if g in report}
    (RESULTS / "onset_study.json").write_text(json.dumps(report, indent=1) + "\n")
    for g, rows in report.items():
        print(g)
        if isinstance(rows, dict):
            for n, c in rows.items():
                print("   ", n, c)


if __name__ == "__main__":
    main()
