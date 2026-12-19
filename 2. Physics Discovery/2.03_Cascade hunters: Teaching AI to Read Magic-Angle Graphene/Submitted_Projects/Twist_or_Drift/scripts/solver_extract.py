"""Pack the converged points of a tbg-ipt sweep into nu, w, Af, Ac and keep the full convergence table.

Adapted from the operator-supplied extract.py (organiser convention: Af = f-projected, Ac = c-projected local
spectral function from Gloc; energies in meV). Non-converged fillings are excluded from the spectra and listed.

    python scripts/solver_extract.py work/solver_runs/ipt_105_60_08 results/real/offgrid/ipt_105_60_08
"""
import csv, json, sys
from pathlib import Path
import numpy as np

run, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(run.glob("nu_*.npz"), key=lambda f: float(f.stem[3:]))
rows, spectra, w, T = [], [], None, None
for f in files:
    with np.load(f, allow_pickle=False) as d:
        nu = round(float(f.stem[3:]), 3)
        ok = bool(d["converged"])
        rows.append((nu, ok, int(d["attempt"]) + 1, float(d["nu"]), float(d["mu"]), float(d["nf"])))
        if ok:
            if w is None:
                w, T = d["w"], float(d["T"])
            assert np.allclose(d["w"], w) and np.isclose(float(d["T"]), T)
            G = d["Gloc"]
            spectra.append((nu, -G[:, 8:].imag.sum(1) / np.pi, -G[:, :8].imag.sum(1) / np.pi))
out.parent.mkdir(parents=True, exist_ok=True)
with open(f"{out}_convergence.csv", "w", newline="") as dst:
    wr = csv.writer(dst)
    wr.writerow(["nu", "converged", "attempts", "actual_nu", "mu_meV", "nf"])
    wr.writerows(rows)
nu, Af, Ac = map(np.asarray, zip(*spectra))
assert np.isfinite(Af).all() and np.isfinite(Ac).all()
np.savez_compressed(f"{out}.npz", nu=nu, w=w, Af=Af.astype(np.float32), Ac=Ac.astype(np.float32))
params = json.loads((run / "params.json").read_text()) if (run / "params.json").exists() else {}
summary = dict(point=params.get("point"), T_K=T, n_files=len(files), n_converged=len(spectra),
               excluded=[r[0] for r in rows if not r[1]], max_gap=float(np.max(np.diff(nu))))
Path(f"{out}_summary.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary))
