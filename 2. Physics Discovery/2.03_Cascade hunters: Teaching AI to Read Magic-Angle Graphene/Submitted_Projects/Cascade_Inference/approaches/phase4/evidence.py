"""Read the sealed analysis, check custody and expose aggregates without calling any predictor."""
from pathlib import Path
import math
import re

from .ledger import HERE, RUNS, checked, load, plain, sha
from .reveal import PANELS, contrast, disclosed
from .seal import verified

PANEL_ORDER = tuple(PANELS.values())
SIDES = ("holes", "electrons")
SETTINGS = ("standard", "broad", "wide")
CONFIG = Path("configs/phase4/review.json")


def losses(primary):
    result = {tuple(r["point"]): primary["rho"] - r["rho"] for r in primary["material"]}
    if (len(result) != len(primary["material"]) or not result or min(result.values()) != 0.
            or result[tuple(primary["point"])] != 0.):
        raise ValueError("Inconsistent profile")
    return result


def shared_losses(left, right):
    x, y = losses(left), losses(right)
    if x.keys() != y.keys():
        raise ValueError("Not the same grid")
    return {k: (x[k], y[k]) for k in sorted(x)}


def gate_location(nu, record):
    """Unit conversion after disclosure, without changing the fitted law or the landmark."""
    m = record["matching"]
    b, a, c = m["primary"]["eta"]
    voltage = (b + nu * (a + c * nu)) / m["factor"]
    return voltage, (voltage - record["b"]) / record["a"]


def check_panel(row, gaps):
    m = row["matching"]
    p = m["primary"]
    gaps_to_best = losses(p)
    if len(gaps_to_best) != 86 or p["competitive"] != [
            sum(v <= gap for v in gaps_to_best.values()) for gap in gaps]:
        raise ValueError("Incomplete competitive set")
    for fit in (p, *m["variants"].values()):
        for entry in (fit, fit["second"]):
            if not math.isclose(sum(entry["bands"]), entry["rho"], rel_tol=0, abs_tol=1.e-10):
                raise ValueError("Band accounting")
        if fit["second"]["rho"] > fit["rho"]:
            raise ValueError("Unsorted rankings")
    for v in m["physical"].values():
        for side in SIDES:
            obs = v["observed"].get(side)
            model = v["model"].get(side)
            if obs is None and model is None:
                continue
            if obs is None or model is None or obs["t"] != model["t"]:
                raise ValueError("Unmatched spectral support")
            for side_row in (obs, model):
                n = side_row["n"]
                if n != len(side_row["t"]) or n != len(side_row["ridge"]):
                    raise ValueError("Incomplete ridge")
                for tol, summary in side_row["pin"].items():
                    count = sum(abs(e) <= float(tol) for e in side_row["ridge"])
                    if not math.isclose(count / n, summary["fraction"], abs_tol=1.e-12):
                        raise ValueError("Inconsistent pin count")


def records(config):
    summaries, complete = [], {}
    for spec in config["records"]:
        uid, stage = spec["id"], spec["stage"]
        if not re.fullmatch("p4-[0-9a-f]{32}", uid):
            raise ValueError("Unexpected run ID")
        path = plain(RUNS / uid / "record.json")
        if sha(path) != spec["sha256"]:
            raise ValueError("Changed run record")
        record = load(path)
        if any(record[k] != spec[k] for k in ("stage", "id", "status")):
            raise ValueError("Record mismatch")
        if spec["status"] == "complete":
            if stage in complete:
                raise ValueError("Ambiguous completed job")
            checked(uid, stage)
            complete[stage] = record
        elif spec["status"] != "failed":
            raise ValueError("Open job")
        fields = ("id", "stage", "status", "start", "revision", "command", "seconds",
                  "resources", "previous", "n", "seeds", "bytes", "error")
        # No private field names, keyed results, individual input hashes or labels.
        summaries.append(dict(record_sha256=spec["sha256"],
                              **{k: record[k] for k in fields if k in record}))
    return summaries, complete


def read_evidence(config):
    sealed = verified()
    audit, stages = records(config)
    if (sealed["id"] != stages["fit"]["id"] or sealed["prepared"] != stages["prepare"]["id"]
            or sealed["id"] != stages["reveal"]["previous"]
            or stages["paired"]["previous"] != stages["qmc"]["id"]
            or stages["paired"]["qmc_sha256"] != stages["qmc"]["outputs"]["qmc.json"]
            or stages["controls"]["revision"] != sealed["revision"]):
        raise ValueError("Wrong lineage")
    if any(sha(plain(Path(k))) != h for k, h in sealed["plans"].items()):
        raise ValueError("Changed plan")
    for path, digest in sealed["artifact"].items():
        if Path(path).name != path or sha(plain(Path("artifacts/a4") / path)) != digest:
            raise ValueError("Changed classifier")

    def product(stage, filename):
        return load(RUNS / stages[stage]["id"] / filename)

    controls = product("controls", "controls.json")
    qmc = product("qmc", "qmc.json")
    paired = product("paired", "paired.json")
    comparison = product("reveal", "comparison.json")
    panels, metadata = disclosed(sealed)
    if panels != comparison["panels"] or metadata != stages["reveal"]["metadata_digests"]:
        raise ValueError("Frozen join differs")
    gaps = stages["fit"]["config"]["gaps"]
    for panel in panels.values():
        check_panel(panel, gaps)
    for names, prior in comparison["comparisons"].items():
        p, q = [panels[n]["matching"]["primary"] for n in names.split(" / ")]
        if contrast(p, q, gaps) != prior:
            raise ValueError("Repeat mismatch")
    if (set(qmc) != {"1", "1b", "2", "3", "5", "6"} or controls["overall"]["n"] != 60
            or stages["qmc"]["excluded"] or any(set(q) != {"info", *SETTINGS} for q in qmc.values())):
        raise ValueError("Incomplete study")
    provenance = dict(runs=audit, dataset=sealed["dataset"], lock=sealed["lock"],
                      paired_sha256=sealed["paired_sha256"], freeze_sha256=sha(HERE / "freeze.json"),
                      controls=controls, quantiles=["minimum", "5%", "50%", "95%", "maximum"],
                      qmc2_geometry_comparison=paired,
                      interpretation="See notes/phase4/report.md and results/curated/phase4/tables.md")
    return comparison, controls, qmc, paired, provenance
