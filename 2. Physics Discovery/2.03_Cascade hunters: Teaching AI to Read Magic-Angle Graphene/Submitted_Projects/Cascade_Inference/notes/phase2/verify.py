"""Read-only reconciliation of historical and lead tuning evidence. No case reconstruction."""
from pathlib import Path

from notes.phase2.provenance import CONTROL, FINAL, INPUTS, LEVELS, LOCK, ORDER, git, read, sha

ROOT = Path("results/curated")


def historical():
    by_spec = {}
    for a, variants in ORDER.items():
        folder = ROOT / a
        for spec in [CONTROL] + [f"{a}/{v}" for v in variants.split()]:
            if a == "a1":
                manifest = read(folder / "tuning.json")
                row = manifest["rows"][spec.split("/")[1]]
                m = row["metrics"]
                for lvl in LEVELS:
                    del m[lvl]["near_n"], m[lvl]["exact_n"]
                r = dict(manifest["provenance"], id=row["id"])
                output = dict(metrics=m, sha256=row["prediction_sha256"], seconds=row["seconds"])
            else:
                r, = [r for p in folder.rglob("20*.json") if (r := read(p))["target"] == spec]
                output = r["outputs"][spec]
                assert r["configs"] == {spec: read(Path("configs", spec + ".json"))}
            assert r["inputs_sha256"] == INPUTS and r["lock_sha256"] == LOCK
            info = dict(agent=a, run=r["id"], revision=r["revision"], prediction_s=output["seconds"])
            entry = by_spec.setdefault(spec, dict(originals=[], sha256=output["sha256"], metrics=output["metrics"]))
            assert entry["sha256"] == output["sha256"] and entry["metrics"] == output["metrics"]
            entry["originals"].append(info)
    return by_spec


def record(folder):
    r = read(folder / "record.json")
    plan = read(folder / "plan.json")
    assert r["id"] == folder.name and r["status"] == "complete"
    assert all(r[k] == v for k, v in plan.items() if k != "outputs")
    assert r["lock_sha256"] == LOCK and r["protocol"] == "cascade-v1"
    assert r["dataset"] == "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
    assert r["outputs"].keys() == r["configs"].keys()
    for spec, out in r["outputs"].items():
        assert out["csv"] == spec.replace("/", ".") + ".csv" and sha(folder / out["csv"]) == out["sha256"]
        assert read(Path("configs", spec + ".json")) == r["configs"][spec]
        for lvl in LEVELS:
            assert out["metrics"][lvl]["n"] == (80 if r["split"] == "holdout" else 20)
            assert out["metrics"][lvl]["missing"] == 0
    return r


def verify_tune(folder, spec, original):
    r = record(folder)
    assert r["split"] == "tune" and r["target"] == spec and r["inputs_sha256"] == INPUTS
    for field in ("sha256", "metrics"):
        assert r["outputs"][spec][field] == original[field], (spec, field, "mismatch")
    return r


def dev_baselines():
    refs = []
    for p in sorted((ROOT / "baseline").glob("20*.json")):
        r = record(Path("runs") / p.stem)
        export = read(p)
        assert all(r[k] == export[k] for k in r if k not in ("interpretation", "limitations"))
        assert r["split"] == "dev" and r["target"] == CONTROL
        assert not git("diff", "--name-only", r["revision"], "HEAD", "--", "evaluation/*.py", "src", "configs/baseline", "uv.lock")
        refs.append(r)
    a, b = refs
    assert a["inputs_sha256"] == b["inputs_sha256"]
    for k in ("sha256", "metrics"):
        assert a["outputs"][CONTROL][k] == b["outputs"][CONTROL][k]
    return refs


def reconcile():
    archived = historical()
    tune, dev = [], []
    for folder in sorted(Path("runs").glob("20*")):
        plan = read(folder / "plan.json")
        if plan["split"] == "tune":
            spec = plan["target"]
            tune.append(verify_tune(folder, spec, archived[spec]))
        elif plan["split"] == "dev" and plan["target"] != CONTROL:
            dev.append(record(folder))
    assert [r["target"] for r in tune] == list(archived)
    assert [r["target"] for r in dev] == FINAL
    base = dev_baselines()
    assert all(r["inputs_sha256"] == base[0]["inputs_sha256"] for r in dev)
    return archived, tune, base, dev
