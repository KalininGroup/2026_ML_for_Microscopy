"""Offline table of meteorite predictions (no API calls).

python scripts/meteorite_report.py --run results/eval/night_B1_meteorite_np --out docs/meteorite_results.md
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula


def describe(smiles):
    """(formula, heavy atoms) for a SMILES, ('?', None) if RDKit can't parse it."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return "?", None
    return CalcMolFormula(m), m.GetNumHeavyAtoms()


def evidence_label(ev):
    ev = ev or {}
    sides = [s.get("status", "?") for s in ev.get("side_groups") or []]
    side = ",".join(sorted(set(sides))) if sides else "-"
    return f"core {ev.get('core', '?')}; side {side}; hetero {ev.get('heteroatoms', '?')}"


def make_rows(preds, targets):
    """One row per prediction, in target order. targets: list of meteorite_targets.csv dicts."""
    folder = {Path(t["png"]).stem: t["folder"] for t in targets}
    order = {Path(t["png"]).stem: i for i, t in enumerate(targets)}
    rows = []
    for p in sorted(preds, key=lambda p: order.get(p["case_id"], 1e9)):
        cid = p["case_id"]
        top = (p.get("candidates") or [{}])[0]
        smi = top.get("smiles", "")
        formula, heavy = describe(smi)
        extent = next((c.get("extent_A") for c in p.get("pool") or [] if c.get("smiles") == smi), None)
        scan = re.search(r"-(\d+)-Xp", cid)
        conf = p.get("confidence") or {}
        rows.append({
            "folder": folder.get(cid, "?"), "scan": scan.group(1) if scan else cid,
            "smiles": smi or "-", "formula": formula, "heavy": heavy, "extent_A": extent,
            "p_top": top.get("p"), "conf_whole": conf.get("whole"),
            "evidence": evidence_label(p.get("evidence")) if smi else "no structured output from agent",
            "abstain": "no output" if not smi else ("yes" if p.get("abstain") else "no"),
        })
    return rows


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def to_markdown(rows, run):
    n = len(rows)
    ab = sum(r["abstain"] == "yes" for r in rows)
    none = sum(r["abstain"] == "no output" for r in rows)
    conf = [r["conf_whole"] for r in rows if r["conf_whole"] is not None]
    out = [f"# Meteorite results ({Path(run).name})", "",
           f"Generated offline by `scripts/meteorite_report.py` from `{Path(run).as_posix()}/predictions.jsonl`. "
           "No ground truth exists for these scans: rows are model hypotheses, not identifications.", "",
           "| folder | scan | top candidate SMILES | formula | heavy atoms | extent (A) | p(top) | confidence (whole) "
           "| evidence | abstain |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['folder']} | {r['scan']} | `{r['smiles']}` | {r['formula']} | {fmt(r['heavy'])} | "
                   f"{fmt(r['extent_A'], 1)} | {fmt(r['p_top'])} | {fmt(r['conf_whole'])} | {r['evidence']} | "
                   f"{r['abstain']} |")
    out += ["", "## Summary", "",
            f"{n} scans: the agent abstained on {ab}/{n}, gave no structured answer on {none}/{n}; median whole-structure confidence "
            f"{fmt(sorted(conf)[len(conf) // 2]) if conf else '-'} (max {fmt(max(conf)) if conf else '-'}).  ",
            "Top candidates are physics-ranked hypotheses from the v22/v23 generator (non-planar allowed); "
            "they are not identifications and none should be reported as a solved structure.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/eval/night_B1_meteorite_np")
    ap.add_argument("--targets", default="references/meteorite_targets.csv")
    ap.add_argument("--out", default="docs/meteorite_results.md")
    a = ap.parse_args(argv)
    preds = [json.loads(l) for l in Path(a.run, "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    targets = list(csv.DictReader(open(a.targets, encoding="utf-8")))
    md = to_markdown(make_rows(preds, targets), a.run)
    Path(a.out).write_text(md, encoding="utf-8")
    print(f"{len(preds)} rows -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
