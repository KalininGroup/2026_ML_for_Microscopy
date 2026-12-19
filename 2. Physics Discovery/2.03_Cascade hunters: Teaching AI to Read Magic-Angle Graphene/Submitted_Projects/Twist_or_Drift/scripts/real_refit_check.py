"""Check that refits of the real scans from the current code reproduce the sealed table, row by row.

`scripts/real_fit.py --panels ... --out DIR` writes DIR/blind_fit.json. This script formats the primary estimate and
its sigma exactly as the sealed CSV does (four decimals) and compares the text of every row. It never writes the
sealed table and it needs no measured angle.

    python scripts/real_fit.py --panels 0,1 --out work/repro01 --csv work/repro01/real_predictions.csv
    python scripts/real_fit.py --panels 2,3 --out work/repro23 --csv work/repro23/real_predictions.csv
    python scripts/real_refit_check.py work/repro01 work/repro23
"""
import csv, hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sealed_file = ROOT / "real_predictions.csv"
sealed = {(r["dataset"], r["panel"]): [r[k] for k in ("theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma")]
          for r in csv.DictReader(sealed_file.open())}
utc = lambda p: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(Path(p).stat().st_mtime))
rows, ok = [], True
for d in sys.argv[1:]:
    f = Path(d) / "blind_fit.json"
    B = json.loads(f.read_text())
    flat = {}
    for key, e in B["panels"].items():                     # keyed "dataset/panel" or nested by dataset
        if "primary" in e:
            flat[tuple(key.split("/", 1))] = e
        else:
            flat.update({(key, pn): v for pn, v in e.items()})
    for (ds, pn), e in flat.items():
        new = [f"{v:.4f}" for v in list(e["primary"]["mean"]) + list(e["sigma"]["total"])]
        same = new == sealed[(ds, pn)]
        ok &= same
        rows.append(dict(dataset=ds, panel=pn, refit=new, sealed=sealed[(ds, pn)], identical_text=same,
                         refit_file=str(f), refit_written_utc=utc(f), backend=B.get("backend")))
out = dict(sealed_file="real_predictions.csv", sealed_sha256=hashlib.sha256(sealed_file.read_bytes()).hexdigest(),
           n_rows_checked=len(rows), all_rows_identical=bool(ok and len(rows) == len(sealed)), rows=rows,
           code_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                        for p in ("src/chreal/engine.py", "src/chreal/realfit.py", "src/chreal/library.py", "scripts/real_fit.py")},
           checked_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
(ROOT / "results/real/postseal_refit_check.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(r["dataset"], r["panel"], "identical" if r["identical_text"] else "DIFFERENT", r["refit"], r["refit_written_utc"])
print("all rows identical:", out["all_rows_identical"], "| rows", len(rows), "of", len(sealed))
sys.exit(0 if out["all_rows_identical"] else 1)
