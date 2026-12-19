"""Rename our submission to the official c2db_stem files, with targets taken from the official benchmark.
usage: make_official.py <leaderboard checkout> <our submission folder> <contribution name>"""
import csv, io, json, os, sys, zipfile
repo, src, name = sys.argv[1:]
def read(p):
    z = zipfile.ZipFile(p); return z.read(z.namelist()[0]).decode()
out = os.path.join(repo, "jarvis_leaderboard", "contributions", name); os.makedirs(out, exist_ok=True)
for k in ["", "_a", "_b", "_c", "_alpha", "_beta", "_gamma"]:
    m = "rmse" if not k else "mae"
    truth = json.loads(read(f"{repo}/jarvis_leaderboard/benchmarks/AI/AtomGen/c2db_stem{k}.json.zip"))["test"]
    rows = list(csv.DictReader(io.StringIO(read(f"{src}/AI-AtomGen-structure{k}-c2db_stem-test-{m}.csv.zip"))))
    assert {r["id"] for r in rows} == set(truth)
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(["id", "target", "prediction"])
    w.writerows((r["id"], truth[r["id"]], r["prediction"]) for r in rows)
    fn = f"AI-AtomGen-stem{k}-c2db-test-{m}.csv"
    with zipfile.ZipFile(f"{out}/{fn}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(fn, buf.getvalue())
