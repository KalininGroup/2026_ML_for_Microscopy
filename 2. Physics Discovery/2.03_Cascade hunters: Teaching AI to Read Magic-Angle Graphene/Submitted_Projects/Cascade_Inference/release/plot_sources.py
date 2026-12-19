"""Custodian check of the public plotting subset against existing Phase 4 records."""
from pathlib import Path

from approaches.phase4.evidence import CONFIG, PANEL_ORDER, SIDES, shared_losses
from approaches.phase4.ledger import checked, load, sha
from release.figures import PLOTS
from release.submissions import check_files, frozen_panels


def plot_data():
    check_files(load(Path("release/manifest.json"))["tracked_sha256"])
    panels = frozen_panels()
    spec, = [r for r in load(CONFIG)["records"] if r["stage"] == "qmc" and r["status"] == "complete"]
    folder, _ = checked(spec["id"], "qmc")
    if sha(folder / "record.json") != spec["sha256"]:
        raise ValueError("Changed QMC record")
    reference = load(folder / "qmc.json")["2"]
    screening = {s: {"eps_profile": reference[s]["total"]["eps_profile"]}
                 for s in ("standard", "wide")}
    for side in SIDES:
        metrics = reference["standard"]["total"][side]["metrics"]
        fractions = {k: {field: metrics[k][field] for field in ("lo", "hi", "best", "qmc")}
                     for k in ("fraction_3", "fraction_4", "fraction_5")}
        screening["standard"][side] = {"metrics": fractions}

    summaries = {}
    axes = set()
    for name in PANEL_ORDER:
        matching = panels[name]["matching"]
        pair = matching["physical"]["primary"]
        ridges = {}
        for source in ("observed", "model"):
            ridges[source] = {}
            for side in SIDES:
                if side in pair[source]:
                    row = pair[source][side]
                    axes.add(tuple(row["t"]))
                    ridges[source][side] = row["ridge"]
        primary = matching["primary"]
        summaries[name] = dict(rho=primary["rho"], dynamic=primary["dynamic"], ridges=ridges)

    low, high = (panels[n]["matching"]["primary"] for n in PANEL_ORDER[:2])
    scores = [{tuple(t["point"]): t["rho"] for t in scan["material"]} for scan in (low, high)]
    scatter = [[s[key] for s in scores] for key, gaps in shared_losses(low, high).items()
               if max(gaps) <= .03]
    axis, = axes
    return dict(filling=list(axis), panels=summaries, wong_scatter=scatter, screening=screening)


if __name__ == "__main__":
    if plot_data() != load(PLOTS):
        raise ValueError("Plotting subset differs from the reviewed sources")
    print("Phase 4 plotting data matched the verified reveal and theory summaries")
