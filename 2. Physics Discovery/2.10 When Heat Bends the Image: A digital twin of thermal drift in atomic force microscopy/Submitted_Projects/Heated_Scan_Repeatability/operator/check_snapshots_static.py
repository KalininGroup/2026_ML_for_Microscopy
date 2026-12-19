"""Read source syntax and public example text only. No numerical modules are imported."""
import argparse
import ast
import csv
import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent


def need(value, what):
    if not value:
        raise ValueError(what)


def tree(path):
    parsed = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    compile(parsed, path.name, "exec")
    return parsed


def check(base, source, full):
    script = tree(HERE/"snapshots.py")
    signatures = {n.name:n for n in tree(source/"snapshot20.py").body
                  if isinstance(n, ast.FunctionDef)}
    predict = signatures["predict"].args
    need([a.arg for a in predict.args][:6] ==
         ["g","knots","indices","reports","baseline","error_K"], "Changed input signature")
    need({"plan","last","channels"} <= {a.arg for a in predict.args+predict.kwonlyargs},
         "Changed plan or channel arguments")
    calls = {ast.unparse(n.func):n for n in ast.walk(script) if isinstance(n, ast.Call)}
    need(ast.unparse(calls["simple19.prepare"]) == "simple19.prepare(rescan15.setup())",
         "Expected the public setup")
    need(ast.literal_eval(calls["snapshot20.epochs"].args[1]) == "anchor", "Expected anchor schedule")
    kwargs = {a.arg:ast.unparse(a.value) for a in calls["snapshot20.predict"].keywords}
    need(kwargs == {"plan":"'anchor'", "channels":"(1, 3)", "last":"horizon"},
         "Expected SE and NE only")
    for filename in ("simple19","rescan15","kernel18","physics","reset_bound","robust_bound"):
        tree(source/(filename+".py"))
    helper = {f.name for f in tree(base/"observed.py").body if isinstance(f, ast.FunctionDef)}
    need({"_approval","_tick","_heater","withheld"} <= helper, "Missing shared input guards")
    selected = (0,2,4,8,12,20,24,32,48,80,112,148,184,220,256,260,266,276,
                291,306,326,351,376,406,436,476,516,576)
    constants = {v.targets[0].id:ast.literal_eval(v.value) for v in script.body
                 if isinstance(v,ast.Assign) and isinstance(v.targets[0],ast.Name)
                 and v.targets[0].id in ("HEATER_SHA","SAMPLE_SHA")}
    fixture = HERE/"snapshot-example"/"east_A.csv"
    heater = base/"observed-example"/"heater_A.csv"
    need(hashlib.sha256(heater.read_bytes()).hexdigest()==constants["HEATER_SHA"],
         "Changed public A heater")
    need(hashlib.sha256(fixture.read_bytes()).hexdigest()==constants["SAMPLE_SHA"],
         "Changed selected example")
    with full.open(encoding="utf-8",newline="") as f:
        expected = [(r["time_s"],r["SE_K"],r["NE_K"]) for r in csv.DictReader(f)
                    if int(r["time_s"]) in selected]
    with fixture.open(encoding="utf-8",newline="") as f:
        rows = list(csv.reader(f))
    need(rows[0]==["time_s","SE_K","NE_K"], "Incorrect channel order")
    need([tuple(r) for r in rows[1:]]==expected and
         tuple(int(r[0]) for r in expected)==selected, "Example timestamps or strings differ")
    print("PASS   28 selected rows and 56 reported temperature strings including cold")
    print("Static source checks only. No numerical policy or study executed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=HERE)
    parser.add_argument("--source",type=Path,default=HERE.parent/"snapshots")
    parser.add_argument("--full",type=Path,default=HERE/"full-history-example"/"corners_A.csv")
    args = parser.parse_args()
    check(args.base,args.source,args.full)
