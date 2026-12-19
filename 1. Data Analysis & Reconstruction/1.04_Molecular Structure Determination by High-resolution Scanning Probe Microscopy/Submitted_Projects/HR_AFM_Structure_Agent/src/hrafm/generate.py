"""Candidate generator (v22): Claude proposes cores, chemistry expands them, a cheap size filter prunes,
and only the survivors go to the expensive ppafm ranking.

  pool = build_pool(cores, allowed, image_extent_A, exclude=...)   # 50-200 cheap candidates, ranked by fit
  pool[:8] -> rank()  (physics)

Sources, all deduplicated by canonical SMILES:
  claude    the cores Claude proposed (as given)
  variant   RDKit variants of each core: side groups on symmetry-unique aromatic CH sites (single, and the
            same or mixed groups over a whole symmetry class), ring C/CH -> N, and Cl/Br only if allowed
  library   known molecules + Zahl's expert structures (references/*.csv), excluding the scan under test
  bridged   (v1.1, off by default: BRIDGED / bridged=True) heteroatom-bridged versions of each core:
            bay-region O / NH / C=O bridges, and for triphenylene- or triangulene-like cores the N-centred
            hetero-triangulene family (O / NH / C=O bridges, e.g. TOAT)
"""
from __future__ import annotations

import csv
import itertools
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors as D

RDLogger.DisableLog("rdApp.*")
GROUPS = {"CH3": ("C", "C"), "OH": ("O", "O"), "NH2": ("N", "N"), "CHO": ("C=O", "C,O"),
          "COOH": ("C(=O)O", "C,O"), "Cl": ("Cl", "Cl"), "Br": ("Br", "Br")}


def canon(smi_or_mol) -> str | None:
    m = Chem.MolFromSmiles(smi_or_mol) if isinstance(smi_or_mol, str) else smi_or_mol
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m)
    except Exception:
        return None


def elements_ok(smi: str, allowed: set[str]) -> bool:
    m = Chem.MolFromSmiles(smi)
    return m is not None and all(a.GetSymbol() in allowed | {"H"} for a in m.GetAtoms())


def is_planar(smi: str) -> bool:
    """No sp3 carbon inside a ring (sp3 allowed only in acyclic side groups such as CH3). A ring sp3 carbon
    (e.g. a CH2 or CH bridge) puckers the ring out of the flat geometry the HR-AFM crop shows.
    Note: this also rejects fluorene-type CH2 pentagons."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    return not any(a.GetSymbol() == "C" and a.IsInRing() and a.GetHybridization() == Chem.HybridizationType.SP3
                   for a in m.GetAtoms())


def extent_angstrom(smi: str) -> float | None:
    """Largest in-plane size of the molecule (heavy atoms + 1 A for the H/vdW rim), from 2-D coordinates
    rescaled to 1.40 A bonds. Cheap: no 3-D embedding, no simulation."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() < 2:
        return None
    AllChem.Compute2DCoords(m)
    pos = np.array(m.GetConformer().GetPositions())[:, :2]
    bl = np.mean([np.linalg.norm(pos[b.GetBeginAtomIdx()] - pos[b.GetEndAtomIdx()]) for b in m.GetBonds()])
    pos = pos * (1.40 / max(bl, 1e-6))
    c = pos - pos.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    p = c @ vt.T
    return float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 2.0)


def _sites(m: Chem.Mol) -> list[list[int]]:
    """Symmetry classes of aromatic C-H atoms (attachment sites for side groups)."""
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    cls: dict[int, list[int]] = {}
    for a in m.GetAtoms():
        if a.GetSymbol() == "C" and a.GetIsAromatic() and a.GetTotalNumHs() == 1:
            cls.setdefault(ranks[a.GetIdx()], []).append(a.GetIdx())
    return list(cls.values())


def _attach(m: Chem.Mol, assignments: dict[int, str]) -> str | None:
    """assignments: atom index -> group SMILES. Returns canonical SMILES or None."""
    rw = Chem.RWMol(Chem.AddHs(m))
    for idx, gsmi in sorted(assignments.items(), reverse=True):
        a = rw.GetAtomWithIdx(idx)
        hs = [n.GetIdx() for n in a.GetNeighbors() if n.GetAtomicNum() == 1]
        if not hs:
            return None
        rw.RemoveAtom(hs[0])
    m2 = Chem.RemoveHs(rw.GetMol(), sanitize=False)
    try:
        Chem.SanitizeMol(m2)
    except Exception:
        return None
    # indices of heavy atoms are unchanged by AddHs/RemoveHs on the original heavy atoms
    combo = Chem.RWMol(m2)
    for idx, gsmi in assignments.items():
        g = Chem.MolFromSmiles(gsmi)
        off = combo.GetNumAtoms()
        combo.InsertMol(g)
        combo.AddBond(idx, off, Chem.BondType.SINGLE)
    return canon(combo.GetMol())


def variants(core: str, allowed: set[str], max_class_combo: int = 4) -> list[dict]:
    """Variants of a core: [{'smiles', 'n_sub', 'groups'}] (n_sub = number of side groups added)."""
    m = Chem.MolFromSmiles(core)
    if m is None:
        return []
    groups = {k: s for k, (s, els) in GROUPS.items() if set(els.split(",")) <= allowed}
    name = {v: k for k, v in groups.items()}
    out: list[dict] = []
    sites = _sites(m)
    for cls in sites:                                  # one group at one site of each class
        for g in groups.values():
            s = _attach(m, {cls[0]: g})
            if s:
                out.append({"smiles": s, "n_sub": 1, "groups": {name[g]}})
    small = [g for k, g in groups.items() if k in ("CH3", "Cl", "Br", "OH")]
    for cls in sites:                                  # the whole symmetry class: same or mixed groups
        if 2 <= len(cls) <= max_class_combo:
            for combo in itertools.product(small + ["H"], repeat=len(cls)):
                used = [g for g in combo if g != "H"]
                if not used:
                    continue
                s = _attach(m, {i: g for i, g in zip(cls, combo) if g != "H"})
                if s:
                    out.append({"smiles": s, "n_sub": len(used), "groups": {name[g] for g in used}})
    if "N" in allowed:                                 # aromatic CH -> N (pyridinic), one per class
        for cls in sites:
            rw = Chem.RWMol(m)
            rw.GetAtomWithIdx(cls[0]).SetAtomicNum(7)
            rw.GetAtomWithIdx(cls[0]).SetNoImplicit(False)
            s = canon(rw.GetMol())
            if s:
                out.append({"smiles": s, "n_sub": 0, "groups": {"aza"}})
    seen, res, c0 = set(), [], canon(core)
    for d in out:
        if d["smiles"] and d["smiles"] != c0 and d["smiles"] not in seen:
            seen.add(d["smiles"]); res.append(d)
    return res


def library(exclude_label: str = "") -> list[tuple[str, str]]:
    """(smiles, source) from known molecules and Zahl's expert structures; the scan under test is excluded."""
    lib: list[tuple[str, str]] = []
    k = Path("references/known_molecules.csv")
    if k.exists():
        for r in csv.DictReader(open(k)):
            if r.get("smiles") and r["folder"] != exclude_label:
                lib.append((r["smiles"], f"known:{r['folder']}"))
    p = Path("references/pitch_structures.csv")
    if p.exists():
        for r in csv.DictReader(open(p)):
            lab = f"{r.get('fraction', '')}-{int(float(r['scan']))}" if r.get("scan") else ""
            if r.get("smiles") and r.get("label") and lab != exclude_label:
                lib.append((r["smiles"], f"expert:{r['label']}"))
    return lib


# ---------- v1.1: heteroatom-bridged variants ----------
BRIDGED = False          # module default for build_pool(bridged=None); run_eval --bridged sets it
BRIDGES = {"O": ("O", ""), "NH": ("N", ""), "CO": ("C", "(=O)")}       # bridge atom, branch
HETERO_TRIANGULENE = "{a1}1{b1}c2cccc3c2N2c4c1cccc4{a2}{b2}c1cccc({a3}3{b3})c12"   # N centre, 3 bridges
_TRIPHENYLENE = Chem.MolFromSmarts("c1ccc2c(c1)c1ccccc1c1ccccc21")


def triangulene_like(smi: str) -> bool:
    """Triphenylene substructure, or an atom shared by three rings (triangulene-type centre)."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    ri = m.GetRingInfo()
    return m.HasSubstructMatch(_TRIPHENYLENE) or any(ri.NumAtomRings(a.GetIdx()) >= 3 for a in m.GetAtoms())


def hetero_triangulenes() -> list[tuple[str, str]]:
    """N-centred triangulene skeletons with every combination of O / NH / C=O bridges (TOAT = 3 x C=O)."""
    out = {}
    for combo in itertools.product(BRIDGES, repeat=3):
        kw = {}
        for i, b in enumerate(combo, 1):
            kw[f"a{i}"], kw[f"b{i}"] = BRIDGES[b]
        c = canon(HETERO_TRIANGULENE.format(**kw))
        if c and c not in out:
            out[c] = "N-centre, bridges " + "/".join(sorted(combo))
    return [(s, lab) for s, lab in out.items()]


def bay_bridges(core: str) -> list[tuple[str, str]]:
    """One-atom O / NH / C=O bridge across each symmetry-unique bay region of the core: two aromatic CH carbons
    in different rings, three bonds apart, closing a new five-membered ring."""
    m = Chem.MolFromSmiles(core)
    if m is None:
        return []
    ri = m.GetRingInfo()
    dist = Chem.GetDistanceMatrix(m)
    rank = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    ch = [a.GetIdx() for a in m.GetAtoms() if a.GetIsAromatic() and a.GetSymbol() == "C" and a.GetTotalNumHs() == 1]
    seen, out = set(), []
    for i, j in itertools.combinations(ch, 2):
        if dist[i][j] != 3 or any(i in r and j in r for r in ri.AtomRings()):
            continue
        cls = tuple(sorted((rank[i], rank[j])))
        if cls in seen:
            continue
        seen.add(cls)
        for name, (atom, branch) in BRIDGES.items():
            rw = Chem.RWMol(m)
            x = rw.AddAtom(Chem.Atom(Chem.Atom(atom).GetAtomicNum()))
            rw.AddBond(i, x, Chem.BondType.SINGLE); rw.AddBond(j, x, Chem.BondType.SINGLE)
            if branch:
                o = rw.AddAtom(Chem.Atom(8)); rw.AddBond(x, o, Chem.BondType.DOUBLE)
            for k in (i, j):
                rw.GetAtomWithIdx(k).SetNumExplicitHs(0); rw.GetAtomWithIdx(k).SetNoImplicit(False)
            c = canon(rw.GetMol())
            if c:
                out.append((c, f"bay bridge {name}"))
    return out


def bridged_variants(core: str) -> list[tuple[str, str]]:
    out = bay_bridges(core)
    if triangulene_like(core):
        out += hetero_triangulenes()
    return list(dict.fromkeys(out))


def build_pool(cores: list[str], allowed: set[str], image_extent: float | None = None,
               exclude_label: str = "", use_library: bool = True, limit: int = 200,
               edge_count: int | None = None, edge_groups: list[str] | None = None,
               max_size_err: float | None = 0.4, min_keep: int = 3, planar_only: bool = True,
               bridged: bool | None = None) -> list[dict]:
    """All candidates with a cheap fit score, best first. The score combines size agreement with the imaged
    molecule and, when Claude reports them, the number of edge protrusions (edge_count) and the groups it
    considers plausible there (edge_groups, e.g. ['Cl', 'Br'] or ['CH3', 'OH']).
    Candidates whose relative size error exceeds max_size_err are dropped unless fewer than min_keep would
    remain (then nothing is dropped). max_size_err=None keeps the v22 behaviour (no size cut).
    planar_only: reject candidates with an sp3 carbon in a ring (False = v22 behaviour).
    bridged: add heteroatom-bridged variants of the cores (v1.1; default BRIDGED = False reproduces v1.0)."""
    items: dict[str, dict] = {}

    def add(smi, source, n_sub=None, groups=None):
        c = canon(smi)
        if c and c not in items and elements_ok(c, allowed) and "." not in c and (not planar_only or is_planar(c)):
            items[c] = {"smiles": c, "source": source, "n_sub": n_sub, "groups": sorted(groups or [])}

    for c in cores:
        add(c, "claude", 0, [])
    for c in cores:
        for v in variants(c, allowed):
            add(v["smiles"], f"variant:{canon(c)}", v["n_sub"], v["groups"])
    if BRIDGED if bridged is None else bridged:
        for c in cores:
            for v, lab in bridged_variants(c):
                add(v, f"bridged:{canon(c)}", 0, [])
    if use_library:
        for s, src in library(exclude_label):
            add(s, src)
    for it in items.values():
        e = extent_angstrom(it["smiles"])
        it["extent_A"] = round(e, 1) if e else None
        it["size_err"] = abs(e - image_extent) / image_extent if (e and image_extent) else 0.5
        it["prior"] = 0.0 if it["source"] == "claude" else (0.05 if it["source"].startswith(("variant", "bridged")) else 0.15)
        it["fit"] = it["size_err"] + it["prior"]
        if edge_count is not None and it["n_sub"] is not None:      # Claude counted edge protrusions
            it["fit"] += 0.25 * abs(it["n_sub"] - edge_count)
        if edge_groups and it["groups"]:
            wanted = set(edge_groups)
            it["fit"] += 0.2 * len(set(it["groups"]) - wanted - {"aza"})
    pool = sorted(items.values(), key=lambda d: d["fit"])
    if image_extent and max_size_err is not None:    # drop clearly wrong sizes, but never below min_keep
        keep = [d for d in pool if d["size_err"] <= max_size_err]
        if len(keep) >= min_keep:
            pool = keep
    # the limit must not cut Claude's cores / their best variant (they get reserved ranking slots)
    protect = {d["smiles"] for d in pool if d["source"] == "claude"}
    protect |= {next(d["smiles"] for d in pool if d["source"] == f"variant:{c}")
                for c in protect if any(d["source"] == f"variant:{c}" for d in pool)}
    return pool[:limit] + [d for d in pool[limit:] if d["smiles"] in protect]


def select_for_ranking(pool: list[dict], n: int = 8, reserved: int = 3) -> list[dict]:
    """The n pool entries sent to the (expensive) ppafm ranking. Up to `reserved` slots go to Claude's own
    cores first, then the best-fitting variant of each core, in pool (fit) order, so a Claude core can never be
    pushed out by the fit score. The remaining slots are filled by fit. Output keeps pool order."""
    cores = [d for d in pool if d["source"] == "claude"]
    best_var = []
    for c in cores:
        v = next((d for d in pool if d["source"] == f"variant:{c['smiles']}"), None)
        if v:
            best_var.append(v)
    keep = {d["smiles"] for d in (cores + best_var)[:reserved]}
    for d in pool:
        if len(keep) >= n:
            break
        keep.add(d["smiles"])
    return [d for d in pool if d["smiles"] in keep]


SIZE_GUIDE = ("Typical in-plane sizes (heavy atoms + ~1 A H rim per side, the same measure the generator uses): "
              "a benzene ring is ~2.4 A across (C-C bond 1.40 A), so each fused ring adds ~2.4 A; "
              "benzene ~5 A, naphthalene ~7 A, pyrene ~9 A, coronene ~9-10 A, phthalocyanine ~14 A.")


def size_hint(img: np.ndarray, dx: float | None) -> str:
    """Prompt text giving the crop's physical size and the estimated molecule size, so proposed cores have
    the right number of rings. Empty if the pixel size is unknown."""
    if not dx:
        return ""
    h, w = np.asarray(img).shape[:2]
    est = image_extent_angstrom(img, dx)
    txt = f"Scale: this crop is {w * dx:.1f} A wide x {h * dx:.1f} A high ({dx:.3f} A/px)"
    if est:
        txt += f"; the bright molecule spans roughly {est:.1f} A"
    return txt + ". " + SIZE_GUIDE + " Propose cores whose size matches the image."


def image_extent_angstrom(img: np.ndarray, dx: float | None) -> float | None:
    """Rough size of the imaged molecule: bounding box of the brightest third of the (filtered) crop."""
    if not dx:
        return None
    a = np.asarray(img, dtype=np.float64)
    a = np.abs(a - np.median(a))
    mask = a > np.percentile(a, 70)
    if mask.sum() < 10:
        return None
    rows, cols = np.where(mask)
    lo_r, hi_r = np.percentile(rows, [3, 97]); lo_c, hi_c = np.percentile(cols, [3, 97])
    return float(max(hi_r - lo_r, hi_c - lo_c) * dx)
