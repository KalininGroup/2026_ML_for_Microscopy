"""A simulated conductive AFM that an AI agent operates with one command per action. The agent sees only what is printed.

    python scripts/agent_microscope.py SCAN start
    python scripts/agent_microscope.py SCAN measure "20,35 21,35"
    python scripts/agent_microscope.py SCAN map
    python scripts/agent_microscope.py SCAN label "12=artifact 15=novelty 30=weak"
    python scripts/agent_microscope.py SCAN finish "weak_from=31"          # or "weak_from=none"

docs/agent-instructions.md is the text the agents got; docs/agent.md has the result. Every scan is saved in results/agent/ after each
action. The faults follow from the scan number, so a saved scan can be played back exactly. Scans 1-36 are finished: use 37 and up.
"""
import argparse
import json
import re
import sys
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import threshold_sweep
from novelty import ARTIFACT_KINDS, ArtifactTwin, check_shape, corrupt
from regions_and_new_kinds import NEW_KINDS, corrupt_new
from sampling import GPModel, default_features
from transfer import TipReplay
from twin import ArrayTwin

FOLDER = ROOT / "results" / "agent"
KINDS, RATE = ARTIFACT_KINDS + NEW_KINDS, 0.10  # the four kinds our shape check was written for, and the five others
TOTAL, SEEDS, PER_CALL = 50, 10, 5
LABELS = ("normal", "artifact", "novelty", "weak")
ACTIONS = ("start", "measure", "map", "label", "finish")
Scene = namedtuple("Scene", "seed onset twin masks prop")


class AnyKindTwin(ArtifactTwin):
    """ArtifactTwin with all nine kinds of artifact."""

    def __init__(self, twin, rate=RATE, kinds=KINDS, seed=0):
        super().__init__(twin, rate, kinds, seed)

    def measure(self, row, col):
        curve = self.twin.measure(row, col)
        kind = self.kinds[self.rng.integers(len(self.kinds))] if self.rng.random() < self.rate else None
        self.log.append((int(row), int(col), kind))
        if kind is None:
            return curve
        return (corrupt if kind in ARTIFACT_KINDS else corrupt_new)(curve, kind, self.rng)


def scene(scan):
    """The microscope of one scan, the same for the agent and for our fixed rules.

    In exactly one of every two scans the tip loses 90% of its signal, from a random reading between 11 and 36 on.
    """
    seed = 500 + scan
    weak = scan % 2 == np.random.default_rng([scan // 2, 99]).integers(2)
    onset = int(np.random.default_rng([seed, 83]).integers(11, 37)) if weak else None
    image, curves, voltage, masks = threshold_sweep.sample()
    tip = TipReplay(ArrayTwin(image, curves, voltage), onset or TOTAL + 1, 0.1 if weak else 1.0, seed, jitter=0.05)
    band = (voltage >= 1.0) & (voltage <= 1.25)
    return Scene(seed, onset, AnyKindTwin(tip, seed=seed), masks, lambda curve: float(np.log10(max(curve[band].mean(), 1e-13))))


class Scan:
    """One scan: the saved sites are measured again, which gives the same curves, and then it goes on from there."""

    def __init__(self, scan, folder=FOLDER):
        self.file = Path(folder) / f"scan_{scan:03d}.json"
        self.state = {"sites": [], "labels": {}, "calls": [], "weak_from": None, "done": False}
        if self.file.exists():
            self.state = json.loads(self.file.read_text())
        self.seed, self.onset, self.twin, self.masks, self.prop = scene(scan)
        self.features, self.coords = default_features(self.twin.overview(), 11)
        self.index = {(int(r), int(c)): i for i, (r, c) in enumerate(self.coords)}
        self.curves = [self.twin.measure(r, c) for r, c in self.state["sites"]]
        self.values = [self.prop(curve) for curve in self.curves]

    def save(self):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.state), newline="\n")

    def label(self, k):
        return self.state["labels"].get(str(k + 1), "normal")

    def kept(self):
        return [k for k in range(len(self.values)) if self.label(k) in ("normal", "novelty")]

    def predict(self):
        """The model's map and its uncertainty from the readings that are kept, or None without any."""
        keep = self.kept()
        if not keep:
            return None
        model = GPModel()
        model.fit(self.features[[self.index[tuple(self.state["sites"][k])] for k in keep]], np.array([self.values[k] for k in keep]))
        return model.predict(self.features)

    def take(self, sites):
        """Measure the sites and print what the agent may see. The expectation is from before this call."""
        guess = self.predict() if self.values else None
        for r, c in sites:
            curve = self.twin.measure(r, c)
            value, top = self.prop(curve), np.abs(curve).max()
            self.state["sites"].append([r, c]); self.curves.append(curve); self.values.append(value)
            text = f"#{len(self.values)} ({r},{c}) log10(current)={value:.2f}"
            if guess is not None:
                mean, std = (x[self.index[r, c]] for x in guess)
                text += f" | model expected {mean:.2f} +- {std:.2f} (off by {(value - mean) / std:+.1f} std)"
            print(f"{text} | shape check: {check_shape(curve) or 'ok'}")
            print(f"   curve, {curve.size} points, 1000 = {top:.2e} A: " + " ".join(str(int(round(x / top * 1000))) for x in curve))

    def show_map(self):
        guess = self.predict()
        if guess is None:
            sys.exit("No reading is kept, so there is no map.")
        shown = range(6, 45, 4)
        print("predicted log10(current), then (std); columns " + " ".join(map(str, shown)))
        for r in shown:
            print(f"row {r:2d}: " + " ".join("{:.1f}({:.1f})".format(*(x[self.index[r, c]] for x in guess)) for c in shown))


def main(argv=None, folder=FOLDER):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", type=int); parser.add_argument("action", choices=ACTIONS); parser.add_argument("text", nargs="*")
    args = parser.parse_args(argv)
    text, scan = " ".join(args.text), Scan(args.scan, folder)
    if scan.state["done"]:
        sys.exit("This scan is finished.")
    if args.action == "start" and scan.values:
        sys.exit("Already started.")
    if args.action != "start" and not scan.values:
        sys.exit("Start the scan first.")

    if args.action == "start":
        print(f"Map: rows and columns 5 to 44. {TOTAL} measurements in all; the first {SEEDS} are random sites, done now.\n")
        first = np.random.default_rng([scan.seed, 0]).choice(len(scan.coords), SEEDS, replace=False)
        scan.take([tuple(int(x) for x in scan.coords[i]) for i in first])
    elif args.action == "measure":
        sites = [(int(r), int(c)) for r, c in re.findall(r"(\d+)\s*,\s*(\d+)", text)]
        if not sites or any(site not in scan.index for site in sites):
            sys.exit('Give sites as "r,c r,c" with rows and columns from 5 to 44.')
        left = TOTAL - len(scan.values)
        if len(sites) > min(left, PER_CALL):
            sys.exit(f"At most {PER_CALL} sites per call; {left} measurements left.")
        scan.take(sites)
    elif args.action == "map":
        scan.show_map()
    else:
        for k, label in re.findall(r"(\d+)\s*=\s*([a-z]+)", text):
            if label not in LABELS or not 1 <= int(k) <= len(scan.values):
                sys.exit(f"Use NUMBER=LABEL with the number of a reading and a label from {LABELS}.")
            scan.state["labels"][k] = label
        if args.action == "finish":
            said = re.search(r"weak_from\s*=\s*(\d+|none)", text)
            if not said:
                sys.exit("Say weak_from=NUMBER or weak_from=none.")
            scan.state["weak_from"], scan.state["done"] = None if said[1] == "none" else int(said[1]), True
            print("Finished.")
        print("labels:", {k: label for k, label in scan.state["labels"].items() if label != "normal"})
    scan.state["calls"].append([args.action, text])
    scan.save()
    print(f"[{TOTAL - len(scan.values)} measurements left]")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")  # the agent should read the microscope, not the model's warnings
    main()
