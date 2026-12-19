"""Export the top candidate of each case as 3-D structures (.sdf + .xyz), RDKit ETKDG embed + MMFF/UFF relax.

  python scripts/export_structures.py                       # test run + any meteorite runs
  python scripts/export_structures.py --runs results/eval/<run>/predictions.jsonl ...

-> results/final/structures/<run>/<case_id>.sdf, .xyz and results/final/structures/index.csv
(one row per case, status ok / failed with the reason). Offline: no API calls, no simulation.
The geometry is a force-field guess for viewing and re-simulation, not an adsorption geometry.
"""
from __future__ import annotations

import argparse, csv, json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ["results/eval/night_A2_test/predictions.jsonl", "results/eval/*meteor*/predictions.jsonl"]


def embed(smiles: str, seed: int = 0xF00D):
    """SMILES -> RDKit Mol with explicit H and one 3-D conformer. Raises ValueError with a reason."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError("RDKit cannot parse the SMILES")
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=seed) != 0:
        p = AllChem.ETKDGv3(); p.randomSeed = seed; p.useRandomCoords = True
        if AllChem.EmbedMolecule(m, p) != 0:
            raise ValueError("3-D embedding failed")
    try:
        if AllChem.MMFFHasAllMoleculeParams(m):
            AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        else:
            AllChem.UFFOptimizeMolecule(m, maxIters=2000)
    except Exception:
        pass                                   # keep the unrelaxed embedding
    return m


def write_xyz(m, path: Path, comment: str = "") -> None:
    conf = m.GetConformer()
    lines = [str(m.GetNumAtoms()), comment.replace("\n", " ")]
    for a in m.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        lines.append(f"{a.GetSymbol():2s} {p.x:12.6f} {p.y:12.6f} {p.z:12.6f}")
    path.write_text("\n".join(lines) + "\n")


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]", "_", name)


def export(pred_files: list[Path], outdir: Path) -> list[dict]:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    rows = []
    for f in pred_files:
        run = f.parent.name
        (outdir / run).mkdir(parents=True, exist_ok=True)
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            cands = d.get("candidates") or []
            row = {"run": run, "case_id": d["case_id"], "smiles": cands[0]["smiles"] if cands else "",
                   "p": cands[0].get("p") if cands else None, "status": "", "formula": "", "sdf": "", "xyz": ""}
            if not cands:
                row["status"] = "failed: no candidate"
                rows.append(row); continue
            try:
                m = embed(row["smiles"])
            except ValueError as e:
                row["status"] = f"failed: {e}"
                rows.append(row); continue
            row["formula"] = CalcMolFormula(m)
            base = outdir / run / safe(d["case_id"])
            m.SetProp("_Name", d["case_id"])
            for k in ("run", "smiles", "p"):
                m.SetProp(k, str(row[k]))
            with Chem.SDWriter(str(base.with_suffix(".sdf"))) as w:
                w.write(m)
            write_xyz(m, base.with_suffix(".xyz"), f"{d['case_id']} {row['smiles']} p={row['p']}")
            row.update(status="ok", sdf=str(base.with_suffix(".sdf").relative_to(outdir)),
                       xyz=str(base.with_suffix(".xyz").relative_to(outdir)))
            rows.append(row)
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["run", "case_id", "status"])
        w.writeheader(); w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS, help="predictions.jsonl files (globs relative to repo)")
    ap.add_argument("--out", default="results/final/structures")
    a = ap.parse_args()
    files = sorted({p for g in a.runs for p in ROOT.glob(g)} if a.runs else set())
    if not files:
        raise SystemExit("no predictions files found")
    rows = export(files, ROOT / a.out)
    ok = sum(r["status"] == "ok" for r in rows)
    print(f"{ok}/{len(rows)} structures exported from {len(files)} run(s) -> {a.out}/")
    for r in rows:
        if r["status"] != "ok":
            print(f"  {r['run']}/{r['case_id']}: {r['status']}")


if __name__ == "__main__":
    main()
