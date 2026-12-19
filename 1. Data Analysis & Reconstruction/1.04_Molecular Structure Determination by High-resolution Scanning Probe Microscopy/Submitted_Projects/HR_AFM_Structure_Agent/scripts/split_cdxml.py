"""NOTE (P. Zahl, 15 Dec 2026): these are EXPERT REFERENCE structures, not ground truth. They are best guesses
of the carbon core; side groups are CH3 placeholders or left out. Score cores only; treat extra R groups found
by our agent as possible new side groups, not errors.

Split Zahl's combined ChemDraw figures (CDXML) into one structure per scan label.

Each CDXML page holds many drawn structures plus text labels such as "CPT-TS308" or "PP-TI108.2".
We take every top-level fragment, convert it with RDKit, and attach the nearest label
(labels are normally just below their structure). Output:
  references/pitch_structures.csv   one row per drawn structure (label, fraction, scan, SMILES, counts, flags)
  results/cdxml_check/<file>.png    structures with their assigned labels, to check by eye
Usage:
  python scripts/split_cdxml.py data/raw/CPTsample/CDXMLs
"""
import argparse, csv, re, sys, xml.etree.ElementTree as ET
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdMolDescriptors as D

RDLogger.DisableLog("rdApp.*")
LABEL = re.compile(r"\b(CPT|CTP|PP)\s*-?\s*(TS|TI)\s*-?\s*(\d+)((?:\.\d+)|(?:-[a-z]))?", re.I)
FRACTION = {"CPT": "CTP", "CTP": "CTP", "PP": "PP"}


def _xy(el):
    p = el.get("p")
    if p:
        x, y = p.split()[:2]
        return float(x), float(y)
    bb = el.get("BoundingBox")
    if bb:
        a = [float(v) for v in bb.split()]
        return (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    return None


def _text(el):
    return "".join(s.text or "" for s in el.iter("s")) or (el.text or "")


def parse_page(page):
    """Top-level fragments (with bbox) and free text labels on one page."""
    frags, labels, marks = [], [], []

    def add_text_label(el):
        txt, pos = _text(el).strip(), _xy(el)
        if pos is None:
            return
        ms = list(LABEL.finditer(txt))
        if ms:
            labels.append({"text": " / ".join(x.group(0).replace(" ", "") for x in ms), "pos": pos, "m": ms[0],
                           "units": [(x.group(4) or "").lstrip(".-") for x in ms]})
        elif "?" in txt:
            marks.append(pos)

    def items(el):                      # ChemDraw often wraps objects in <group>; look inside
        for c in el:
            if c.tag == "group":
                yield from items(c)
            else:
                yield c

    for child in items(page):
        if child.tag == "fragment":
            # Some ChemDraw labels are stored inside a fragment (often on its
            # text node) rather than as page-level <t> elements. Collect them
            # independently so the nearest molecular drawing can receive them.
            for text in child.iter("t"):
                add_text_label(text)
            pts = [_xy(n) for n in child.iter("n") if _xy(n)]
            if not pts:
                continue
            xs, ys = zip(*pts)
            frags.append({"el": child, "bbox": (min(xs), min(ys), max(xs), max(ys))})
        elif child.tag == "t":
            add_text_label(child)
    return frags, labels, marks


def bbox_dist(b, p):
    dx = max(b[0] - p[0], 0, p[0] - b[2])
    dy = max(b[1] - p[1], 0, p[1] - b[3])
    return (dx * dx + dy * dy) ** 0.5


def frag_to_mol(frag_el):
    doc = ET.Element("CDXML"); page = ET.SubElement(doc, "page"); page.append(frag_el)
    block = '<?xml version="1.0" encoding="UTF-8" ?>\n' + ET.tostring(doc, encoding="unicode")
    try:
        mols = [m for m in Chem.MolsFromCDXML(block, sanitize=False) if m is not None]
    except Exception:
        return None
    if not mols:
        return None
    m = mols[0]
    for extra in mols[1:]:
        m = Chem.CombineMols(m, extra)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return m


def core_of(m):
    """Zahl: CDXMLs are best guesses of the CARBON CORE; side groups are CH3 placeholders or left out (H).
    So we compare cores only: drop terminal CH3 (and longer acyclic chains) and R/dummy atoms."""
    rw = Chem.RWMol(m)
    Chem.FastFindRings(rw)
    drop = True
    while drop:
        drop = [a.GetIdx() for a in rw.GetAtoms()
                if (a.GetAtomicNum() == 0) or
                   (a.GetAtomicNum() == 6 and not a.IsInRing() and a.GetDegree() <= 1)]
        for i in sorted(drop, reverse=True):
            rw.RemoveAtom(i)
        Chem.FastFindRings(rw)
    core = rw.GetMol()
    try:
        Chem.SanitizeMol(core)
    except Exception:
        pass
    return core


def describe(m):
    try:
        m.UpdatePropertyCache(strict=False)
        smi = Chem.MolToSmiles(m)
        n_r = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 0)
        Chem.FastFindRings(m)
        rings = [len(r) for r in m.GetRingInfo().AtomRings()]
        core = core_of(m)
        core.UpdatePropertyCache(strict=False)
        return dict(smiles=smi, formula=D.CalcMolFormula(m),
                    core_smiles=Chem.MolToSmiles(core), core_C=sum(a.GetAtomicNum() == 6 for a in core.GetAtoms()),
                    n_C=sum(a.GetAtomicNum() == 6 for a in m.GetAtoms()),
                    n_S=sum(a.GetAtomicNum() == 16 for a in m.GetAtoms()),
                    n_R=n_r, n_CH3=len(m.GetSubstructMatches(Chem.MolFromSmarts("[CH3]"))),
                    rings=len(rings), five_rings=rings.count(5))
    except Exception as e:
        return dict(smiles="", formula=f"error: {e}")


def run(folder, out_csv, check_dir, max_label_dist):
    rows = []
    files = sorted(Path(folder).glob("*-structures.cdxml")) or sorted(Path(folder).glob("*.cdxml"))
    if not files:
        sys.exit(f"no .cdxml files in {folder}")
    fix_path = Path(__file__).resolve().parents[1] / "references" / "label_fixes.csv"
    fixes = {}
    if fix_path.exists():
        with fix_path.open(encoding="utf-8-sig", newline="") as fh:
            for fix in csv.DictReader(fh):
                try:
                    fixes[(fix["file"].strip(), int(fix["grid_position"]))] = fix["correct_label"].strip()
                except (KeyError, TypeError, ValueError):
                    continue
    check_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        raw = f.read_bytes().decode("utf-8", errors="replace").lstrip("\ufeff \t\r\n")
        try:
            root = ET.fromstring(raw.encode("utf-8"))
        except ET.ParseError as e:
            print(f"SKIP {f.name}: not readable XML ({e})")
            continue
        # Parse the WHOLE file with RDKit once (it understands fonts, nicknames, abbreviations) and
        # index molecules by their ChemDraw fragment id; fall back to per-fragment parsing.
        by_id, by_order, n_fail = {}, [], 0
        try:
            by_order = [mm for mm in Chem.MolsFromCDXML(raw, sanitize=False, removeHs=False) if mm is not None]
            for mm in by_order:
                key = next((k for k in mm.GetPropNames() if "FRAG" in k.upper()), None)  # name differs by RDKit version
                if key:
                    by_id[str(mm.GetProp(key))] = mm
        except Exception as e:
            print(f"  RDKit whole-file parse failed ({e}); trying fragment by fragment")
        mols, legends = [], []
        all_frags = []
        for page in root.iter("page"):
            all_frags += parse_page(page)[0]
        # older RDKit has no fragment-id property: match by document order when the counts agree
        if not by_id and by_order and len(by_order) == len(all_frags):
            by_id = {f["el"].get("id"): mm for f, mm in zip(all_frags, by_order)}
            print(f"  matched {len(by_order)} molecules to drawings by order")
        elif not by_id and by_order:
            print(f"  WARNING: RDKit found {len(by_order)} molecules but {len(all_frags)} drawings; cannot match safely")
        for pi, page in enumerate(root.iter("page")):
            frags, labels, marks = parse_page(page)
            print(f"{f.name} page {pi}: {len(frags)} structures, {len(labels)} labels")
            for fr in frags:
                best = min(labels, key=lambda L: bbox_dist(fr["bbox"], L["pos"]), default=None)
                dist = bbox_dist(fr["bbox"], best["pos"]) if best else float("inf")
                m = by_id.get(fr["el"].get("id")) or frag_to_mol(fr["el"])
                if m is None or m.GetNumAtoms() < 3:
                    n_fail += 1
                    continue
                try:
                    Chem.SanitizeMol(m)
                except Exception:
                    pass
                info = describe(m)
                lab = best["text"] if best and dist <= max_label_dist else ""
                g = best["m"] if lab else None
                units = best["units"] if lab and best else []
                grid_position = len(mols) + 1
                manual_label = fixes.get((f.name, grid_position))
                if manual_label:
                    fixed_match = LABEL.search(manual_label)
                    if fixed_match:
                        lab, g = manual_label, fixed_match
                        units = [(fixed_match.group(4) or "").lstrip(".-")]
                        fixed_norm = re.sub(r"[\s-]", "", manual_label).casefold()
                        fixed_distances = [
                            bbox_dist(fr["bbox"], L["pos"])
                            for L in labels
                            if any(re.sub(r"[\s-]", "", match.group(0)).casefold() == fixed_norm
                                   for match in LABEL.finditer(L["text"]))
                        ]
                        if fixed_distances:
                            dist = min(fixed_distances)
                n_q = sum(bbox_dist(fr["bbox"], q) < 15 for q in marks)
                rows.append(dict(source=f.name, label=lab,
                                 fraction=(FRACTION[g.group(1).upper()] + "-" + g.group(2).upper()) if g else "",
                                 scan=int(g.group(3)) if g else "", unit=",".join(u for u in units if u) if g else "",
                                 label_dist=round(dist, 1), uncertain_marks=n_q,
                                 needs_check=int(not lab or n_q > 0 or info["formula"].startswith("error")), **info))
                mols.append(m); legends.append(lab or "?? no label")
        if n_fail:
            print(f"  {n_fail} drawn objects could not be read as molecules (RDKit found {len(by_id)} molecules in the file)")
        if mols:
            img = Draw.MolsToGridImage(mols[:120], molsPerRow=8, subImgSize=(260, 220), legends=legends[:120])
            img.save(check_dir / (f.stem + ".png"))
    keys = ["source", "label", "fraction", "scan", "unit", "smiles", "formula", "core_smiles", "core_C", "n_C", "n_S", "n_R", "n_CH3",
            "rings", "five_rings", "uncertain_marks", "label_dist", "needs_check"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    labelled = sum(1 for r in rows if r["label"])
    scans = {(r["fraction"], r["scan"]) for r in rows if r["label"]}
    small = sum(1 for r in rows if str(r.get("n_C", "")).isdigit() and int(r["n_C"]) < 10)
    print(f"\n{len(scans)} different scans covered; {small} small pieces (<10 C, often parts of multi-unit groups)")
    print(f"{len(rows)} structures, {labelled} with a label, {sum(r['needs_check'] for r in rows)} to check by eye")
    print(f"-> {out_csv}\n-> {check_dir}/*.png  (open these and compare with the SI figures)")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", default="references/pitch_structures.csv")
    ap.add_argument("--check-dir", default="results/cdxml_check")
    ap.add_argument("--max-label-dist", type=float, default=60.0, help="points; a label farther away is not trusted")
    a = ap.parse_args()
    run(a.folder, Path(a.out), Path(a.check_dir), a.max_label_dist)
