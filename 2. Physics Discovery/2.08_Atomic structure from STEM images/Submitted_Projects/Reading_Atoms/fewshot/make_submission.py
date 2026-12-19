"""Turn few-shot predictions into JARVIS-Leaderboard AtomGen contribution files.

Layout copied from existing AtomGen contributions (e.g. contributions/atomgpt_invatoms):
  AI-AtomGen-<prop>-<dataset>-test-rmse.csv.zip      id,target,prediction  (POSCAR strings, newlines as literal \\n)
  AI-AtomGen-<prop>_<x>-<dataset>-test-mae.csv.zip   id,target,prediction  for x in a,b,c,alpha,beta,gamma
  metadata.json, run.sh
The 2.8 benchmark is not in the leaderboard repo yet, so <prop>-<dataset> is provisional
(default structure / c2db_stem); rename the files if the organizers give another name.

Usage: python make_submission.py PRED.jsonl [FALLBACK.jsonl ...] --name claude_opus_fewshot_k36
A test id whose prediction cannot be parsed takes the first fallback file that has a parsable one.
"""
import argparse, csv, io, json, os, re, zipfile
from datasets import load_dataset
from pymatgen.core import Lattice, Structure

p = argparse.ArgumentParser()
p.add_argument("preds", nargs="+")
p.add_argument("--name", required=True)
p.add_argument("--prop", default="structure")
p.add_argument("--dataset", default="c2db_stem")
p.add_argument("--outdir", default="submission")
a = p.parse_args()

NUM3 = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*$")
ATOM = re.compile(r"^\s*([A-Z][a-z]?)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)")

def parse(txt):
    txt = txt.replace("`", "").split("The miller")[0]
    lines = [l.strip() for l in txt.splitlines()]
    s = next(i for i in range(len(lines) - 1) if NUM3.match(lines[i]) and NUM3.match(lines[i + 1]))
    abc = [float(x) for x in NUM3.match(lines[s]).groups()]
    ang = [float(x) for x in NUM3.match(lines[s + 1]).groups()]
    sp, xyz = [], []
    for l in lines[s + 2:]:
        m = ATOM.match(l)
        if not m:
            if sp: break
            continue
        sp.append(m.group(1)); xyz.append([float(v) for v in m.groups()[1:]])
    if not sp:
        raise ValueError("no atoms")
    Structure(Lattice.from_parameters(*abc, *ang), sp, xyz)  # validity check
    return abc, ang, sp, xyz

def poscar(abc, ang, sp, xyz):
    """JARVIS-style POSCAR string (same layout as jarvis-tools Poscar.to_string), newlines escaped."""
    m = Lattice.from_parameters(*abc, *ang).matrix
    els = list(dict.fromkeys(sp))                       # element order of first appearance
    order = sorted(range(len(sp)), key=lambda i: els.index(sp[i]))
    out = ["System", "1.0"] + [" ".join(f"{v:.6f}" for v in row) for row in m]
    out += [" ".join(els) + " ", " ".join(str(sp.count(e)) for e in els) + " ", "direct"]
    out += [f"{xyz[i][0]:.6f} {xyz[i][1]:.6f} {xyz[i][2]:.6f} {sp[i]}" for i in order]
    return "\\n".join(out) + "\\n"

te = load_dataset("knc6/microscopygpt-c2db-stem")["test"]
ids, truth = te["id"], dict(zip(te["id"], te["answer"]))
sources = [{json.loads(l)["id"]: json.loads(l)["pred"] for l in open(f)} for f in a.preds]

rows, used = [], {f: 0 for f in a.preds}
for i in ids:
    t = parse(truth[i])
    for f, src in zip(a.preds, sources):
        try:
            pr = parse(src[i]); used[f] += 1; break
        except Exception:
            continue
    else:
        raise SystemExit(f"no parsable prediction for {i}")
    rows.append((i, t, pr))

d = os.path.join(a.outdir, a.name); os.makedirs(d, exist_ok=True)
def write_zip(fname, header, data):
    buf = io.StringIO(); w = csv.writer(buf, lineterminator="\n"); w.writerow(header); w.writerows(data)
    with zipfile.ZipFile(os.path.join(d, fname + ".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(fname, buf.getvalue())

base = f"AI-AtomGen-{a.prop}-{a.dataset}-test-rmse.csv"
write_zip(base, ["id", "target", "prediction"], [(i, poscar(*t), poscar(*pr)) for i, t, pr in rows])
for k, (src, j) in {"a": ("abc", 0), "b": ("abc", 1), "c": ("abc", 2),
                    "alpha": ("ang", 0), "beta": ("ang", 1), "gamma": ("ang", 2)}.items():
    pos = 0 if src == "abc" else 1
    write_zip(f"AI-AtomGen-{a.prop}_{k}-{a.dataset}-test-mae.csv", ["id", "target", "prediction"],
              [(i, t[pos][j], pr[pos][j]) for i, t, pr in rows])
print("rows", len(rows), "| predictions taken from:", used)
print("wrote", sorted(os.listdir(d)))
