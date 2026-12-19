"""Reproduce the single aggregate decision from the locked, ordered tuning records."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

LOCK = Path("notes/a1/lock.json")
LV = ("easy", "medium", "hard")
BASE = "01f29085bd6303f2576d3a0df5baf0d7483baf83"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(lock, diagnostic, ids):
    assert len(ids) == len(lock["order"]) <= 7
    assert len(set(ids)) == len(ids)
    reference, previous = None, ""
    out = {}
    for target, uid in zip(lock["order"], ids):
        path = Path("runs") / uid
        plan = read(path / "plan.json")
        record = read(path / "record.json")
        assert record["status"] == "complete" and record["id"] == uid
        assert record["target"] == target and record["split"] == "tune"
        assert previous < record["started"]
        previous = record["started"]
        for key in ("configs", "dataset", "lock_sha256", "protocol", "python",
                    "revision", "target", "split", "started", "id"):
            assert record[key] == plan[key]
        keys = {k: record[k] for k in ("dataset", "protocol", "lock_sha256", "split",
                                       "inputs_sha256", "revision", "python")}
        if reference is None:
            reference = keys
            assert keys["dataset"] == os.environ["CASCADE_REVISION"]
            assert keys["protocol"] == "cascade-v1" and keys["inputs_sha256"]
            assert keys["lock_sha256"] == sha(Path("uv.lock"))
            subprocess.run(["git", "diff", "--exit-code", BASE, keys["revision"], "--",
                            "evaluation", "src", "configs/baseline", "uv.lock",
                            "pyproject.toml"], check=True)
        assert keys == reference
        cfg = read(Path("configs") / (target + ".json"))
        assert record["configs"] == {target: cfg}
        assert list(record["outputs"]) == [target]
        product = record["outputs"][target]
        metrics = product["metrics"]
        for level in LV:
            r = metrics[level]
            assert r["n"] == 20 and r["missing"] == 0
            for metric in ("near", "exact"):
                r[metric + "_n"] = round(20 * r[metric])
                assert r[metric + "_n"] / 20 == r[metric]
        n = sum(metrics[l]["near_n"] for l in LV)
        exact = sum(metrics[l]["exact_n"] for l in LV)
        w = metrics["overall"]
        assert abs(w - sum(i*metrics[l]["near_n"] for i, l in enumerate(LV, 1))/120) < 1e-14
        spec = target.split("/")[-1]
        source = lock["aliases"].get(spec, spec)
        screen = diagnostic["rows"][source].get("screen")
        out[spec] = dict(id=uid, target=target, metrics=metrics, near=n, exact=exact,
                         source=source, free=len(cfg["params"].get("free", [])),
                         screen=screen, seed=cfg["seed"], seconds=product["seconds"],
                         wall=record["seconds"], prediction_sha256=product["sha256"],
                         record_sha256=sha(path / "record.json"), plan_sha256=sha(path / "plan.json"))
    return reference, out


def decide(rows):
    def w(name):
        return rows[name]["metrics"]["overall"]

    def order(name):
        row = rows[name]
        return (-w(name), -row["exact"], row["free"], row["seconds"], name)

    for arm, row in rows.items():
        row["delta_official_pp"] = 100 * (w(arm) - w("official"))
        row["delta_nominal_pp"] = 100 * (w(arm) - w("nominal"))
        row["eligible"] = bool(arm not in ("official", "nominal")
                               and row["screen"]["passed"]
                               and w(arm) > max(w("official"), w("nominal")))
    return sorted((a for a, row in rows.items() if row["eligible"]), key=order)


def main():
    lock = read(LOCK)
    diagnostic = read(Path(sys.argv[1]))
    assert diagnostic["phase"] == "diagnostic" and diagnostic["n"] == 48
    reference, rows = audit(lock, diagnostic, sys.argv[2:])
    ranked = decide(rows)
    result = dict(provenance=reference, rows=rows, eligible_ranked=ranked,
                  decision=ranked[0] if ranked else None, order=lock["order"])
    with (Path(os.environ["A1_OUTPUT"]) / "tuning.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    for name, r in rows.items():
        print(name, r["metrics"]["overall"], r["exact"], r["delta_official_pp"],
              r["delta_nominal_pp"], r["eligible"])
    print("Recommendation", result["decision"])


if __name__ == "__main__":
    main()
