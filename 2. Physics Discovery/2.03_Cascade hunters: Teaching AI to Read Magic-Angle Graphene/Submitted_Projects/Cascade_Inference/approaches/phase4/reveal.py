"""Join frozen estimates with references. No predictor, signal loader or optimization."""
import os
from pathlib import Path

from .ledger import RUNS, job, load, plain, save, sha
from .seal import verified

PANELS = {("wong2020", "fig1c_low_res"): "Wong low",
          ("wong2020", "fig1c_high_res"): "Wong high",
          ("oh2021", "fig1c"): "Oh",
          ("choi2021natphys", "fig4a"): "Choi"}


def contrast(one, two, gaps):
    def losses(r):
        return {tuple(t["point"]): r["rho"] - t["rho"] for t in r["material"]}
    x, y = losses(one), losses(two)
    if set(x) != set(y):
        raise ValueError("Unmatched grid")
    return dict(delta=[b - a for a, b in zip(one["point"], two["point"], strict=True)],
                loss_one_at_two=x[tuple(two["point"])], loss_two_at_one=y[tuple(one["point"])],
                overlap=[sum(x[k] <= gap and y[k] <= gap for k in x) for gap in gaps])


def disclosed(seal):
    folder = RUNS / seal["id"]
    key = load(RUNS / seal["prepared"] / "association.json")
    profiles = load(folder / "profiles.json")
    frozen = load(folder / "canonical.json")
    output, metadata = {}, {}
    for i, ref in enumerate(key):
        source, panel = ref["source"], ref["panel"]
        label = PANELS[source, panel]
        root = Path(os.environ["CASCADE_HUNTERS_DATA"]) / "experiment" / source
        if sha(plain(root / (panel + ".npz"))) != ref["original_sha256"]:
            raise ValueError("Changed source")
        if label in output:
            raise ValueError("Duplicate disclosure")
        meta = load(root / "meta.json")["panels"][panel]
        metadata[source] = sha(root / "meta.json")
        calibration = meta["gate_to_filling"]
        angle = meta["twist_angle_deg"]
        result = profiles[str(i)]
        primary = result["matching"]["primary"]
        output[label] = dict(**result, frozen=frozen[str(i)], reported=angle,
                             residual=primary["point"][0] - angle, site=meta["site"],
                             temperature=meta["temperature_K"], b=calibration["V_g_cnp"],
                             a=calibration["V_per_nu"])
    if set(output) != set(PANELS.values()):
        raise ValueError("Missing panel")
    return {name: output[name] for name in PANELS.values()}, metadata


def main():
    with job("reveal", "Post-freeze comparison only, no training or prediction.",
             seeds="none") as (folder, record):
        sealed = verified()
        record["previous"] = sealed["id"]
        measurements, record["metadata_digests"] = disclosed(sealed)
        scores = {k: r["matching"]["primary"] for k, r in measurements.items()}
        gaps = load(RUNS / sealed["id"] / "record.json")["config"]["gaps"]
        comparisons = {f"{a} / {b}": contrast(scores[a], scores[b], gaps)
                       for a, b in (("Wong low", "Wong high"), ("Wong low", "Oh"), ("Wong high", "Oh"))}
        record["n"] = len(scores)
        save(folder / "comparison.json", dict(panels=measurements, comparisons=comparisons))
        for name, r in measurements.items():
            p = scores[name]
            print(name, r["reported"], r["site"], p["point"], p["eta"],
                  "rho", round(p["rho"], 5), "dynamic", round(p["dynamic"], 5),
                  "competitive", p["competitive"])
            print(r["frozen"])
        print(comparisons)


if __name__ == "__main__":
    main()
