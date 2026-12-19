"""Verify the 19S source contract and selected example columns without importing a model."""
import argparse
import ast
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
STOPS = (0, 5, 15, 35, 65, 110, 180, 280)


def need(value, message):
    if not value:
        raise ValueError(message)


def tree(path):
    obj = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    compile(obj, path.name, "exec")
    return obj


def literal(obj, name):
    match = [v.value for v in obj.body if isinstance(v, ast.Assign)
             and getattr(v.targets[0], "id", "") == name]
    need(len(match) == 1, "Unexpected " + name)
    return ast.literal_eval(match[0])


def check(base, modules):
    src = tree(HERE / "channels.py")
    host = tree(base / "observed.py")
    support = {x.name for x in host.body if isinstance(x, ast.FunctionDef)}
    need({"_heater", "_approval", "withheld"} <= support, "Missing shared input checks")
    sub = tree(modules / "subset19.py")
    lag = tree(modules / "lag18.py")
    fn = {v.name: v for v in sub.body if isinstance(v, ast.FunctionDef)}
    need([p.arg for p in fn["predict"].args.args] ==
         ["g","physical","indices","observations","cold","error_K"], "Predictor signature changed")
    need([p.arg for p in fn["predict"].args.kwonlyargs] == ["last"], "Missing prefix endpoint")
    need((0, *literal(lag, "_AGE")) == literal(src, "AGES") == STOPS, "Changed reporting times")
    need(literal(src, "PICKS") == {"NE":(3,), "SE+NE":(1,3)}, "Wrong reporting columns")
    for name in ("physics","rescan15","kernel18","reset_bound","robust_bound"):
        tree(modules/(name+".py"))
    calls = [v for v in ast.walk(src) if isinstance(v, ast.Call)]
    need(sum(ast.unparse(v.func) == "sub.predict" for v in calls) == 1, "Wrong sparse route")
    need(sum(ast.unparse(v.func) == "kernel.command" for v in calls) == 1, "Missing heater rule")
    demo = literal(src, "DEMO")
    # Inspect only published example strings. No estimation, study, trial or draws.
    with (base/"observed-example"/"corners_A.csv").open(encoding="utf-8", newline="") as f:
        picks = {int(r["time_s"])-256: (r["SE_K"],r["NE_K"]) for r in csv.DictReader(f)
                 if int(r["time_s"])-256 in STOPS}
    for key, checksum in demo.items():
        raw = (HERE/"channel-example"/(key+".json")).read_bytes()
        need(hashlib.sha256(raw).hexdigest() == checksum, "Example checksum changed")
        data = json.loads(raw, parse_float=Decimal)
        names = {name+"_K" for name in key.split("+")}
        need(data["policy"] == key and data["as_of_wait_s"] == 280, "Unexpected example")
        need(data["heater_end_s"] == 256 and data["cold"]["time_s"] == 0, "Wrong origin")
        need(set(data["cold"]) == names|{"time_s"}, "Unrequested cold probes")
        need(tuple(row["wait_s"] for row in data["reports"]) == STOPS, "Wrong example ages")
        for row in data["reports"]:
            need(set(row) == names|{"wait_s"}, "An omitted channel was included")
            for name in names:
                idx = 0 if name=="SE_K" else 1
                original = Decimal(picks[row["wait_s"]][idx])
                need(row[name]-data["cold"][name] == original, "Changed recorded temperature")
    print("PASS   7 module interfaces, both fixed schedules and all selected sample strings")
    print("Static checks only. No model execution or release validation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--modules", type=Path, default=HERE.parent/"channels")
    args = parser.parse_args()
    check(args.base, args.modules)
