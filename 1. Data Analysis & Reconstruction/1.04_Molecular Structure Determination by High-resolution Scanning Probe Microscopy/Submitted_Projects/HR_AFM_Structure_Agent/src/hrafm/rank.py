"""Rank candidate structures against an experimental image and give confidence estimates.

For each candidate SMILES we simulate at several tip heights (side groups that stick out of the
plane change contrast quickly with height, which is how they become distinguishable), take the best
SSIM per candidate, and turn scores into probabilities with a softmax. The temperature `T` is a
calibration knob: fit it on the known references (PTCDA, H2Pc, TOAT) so that probabilities match
how often the top candidate is actually right.

Also enforces chemistry: RDKit must parse/sanitise the SMILES and all elements must be allowed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import similarity
from . import simulate

DEFAULT_ELEMENTS = {"C", "H", "N", "O", "S"}
DEFAULT_HEIGHTS = (6.9, 7.2, 7.6)


def check_chemistry(smiles: str, allowed: set[str] = DEFAULT_ELEMENTS) -> tuple[bool, str]:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "RDKit cannot parse/sanitise this SMILES (valence or ring error)"
    if len(Chem.GetMolFrags(mol)) > 1:
        return False, "more than one fragment ('.'): give one connected molecule"
    bad = {a.GetSymbol() for a in mol.GetAtoms()} - allowed
    if bad:
        return False, f"elements not allowed for this sample: {sorted(bad)}"
    return True, CalcMolFormula(mol)


def score_candidate(exp: np.ndarray, smiles: str, workdir: Path,
                    heights=DEFAULT_HEIGHTS, exp_dx: float | None = None, sim_filter=None) -> dict:
    """One ppafm run over all heights; each height compared at matched scale, best rotation/mirror."""
    from .analysis import match_score
    sims = simulate.simulate_smiles(smiles, workdir, heights=tuple(heights))
    per = {h: match_score(exp, img, exp_dx, sim_filter=sim_filter) for h, img in sims.items()}
    per_h = {h: r["score"] for h, r in per.items()}
    best_h = max(per_h, key=per_h.get)
    wins = sum(1 for v in per_h.values() if v >= per_h[best_h] - 0.02)
    return {"smiles": smiles, "ssim": per_h[best_h], "best_height": best_h, "ssim_by_height": per_h,
            "angle": per[best_h]["angle"], "mirror": per[best_h]["mirror"], "method": per[best_h]["method"],
            "heights_near_best": f"{wins}/{len(per_h)}"}


def rank(exp: np.ndarray, candidates: list[str], workdir: Path, T: float = 0.02,
         allowed: set[str] = DEFAULT_ELEMENTS, heights=DEFAULT_HEIGHTS, exp_dx: float | None = None,
         sim_filter=None) -> list[dict]:
    """Return candidates sorted by probability. Invalid ones are kept with p = 0 and a reason."""
    results = []
    for i, smi in enumerate(dict.fromkeys(candidates)):  # dedupe, keep order
        ok, info = check_chemistry(smi, allowed)
        if not ok:
            results.append({"smiles": smi, "valid": False, "reason": info, "p": 0.0})
            continue
        try:
            r = score_candidate(exp, smi, workdir / f"cand{i}", heights, exp_dx=exp_dx, sim_filter=sim_filter)
            r.update(valid=True, formula=info)
        except Exception as e:
            r = {"smiles": smi, "valid": False, "reason": f"simulation failed: {e}"}
        results.append(r)
    valid = [r for r in results if r.get("valid")]
    if valid:
        s = np.array([r["ssim"] for r in valid])
        p = np.exp((s - s.max()) / T)
        p /= p.sum()
        for r, pi in zip(valid, p):
            r["p"] = float(pi)
    for r in results:
        r.setdefault("p", 0.0)
    results.sort(key=lambda r: r["p"], reverse=True)
    if len(valid) >= 2:
        results[0]["margin_to_next"] = float(results[0]["ssim"] - results[1].get("ssim", 0))
    return results


# --- R-group enumeration (PSJ 2026 Fig. 10: R = -H, -CH3, -OH, -NH2, ...) -------------------
R_GROUPS = {"H": "[H]", "CH3": "C", "OH": "O", "NH2": "N", "COOH": "C(=O)O", "CHO": "C=O"}  # first atom bonds


def enumerate_r_groups(core: str, options: dict[str, str] | None = None,
                       max_candidates: int = 12) -> list[tuple[str, str]]:
    """core: SMILES with dummy atoms [*:1], [*:2], ... marking the R positions.
    Returns [(label, smiles)] for all combinations (capped), e.g. ("R1=OH,R2=CH3", "...")."""
    import itertools
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    options = options or R_GROUPS
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        raise ValueError("core SMILES does not parse")
    sites = sorted({a.GetAtomMapNum() for a in mol.GetAtoms() if a.GetSymbol() == "*"})
    out = []
    for combo in itertools.product(options.items(), repeat=len(sites)):
        m = Chem.Mol(mol)
        try:
            for site, (_, frag) in zip(sites, combo):
                # fragment written so its FIRST atom bonds to the core, e.g. [*:1]C(=O)O
                f = Chem.MolFromSmiles(f"[*:{site}]{frag}")
                m = Chem.molzip(m, f)
            Chem.SanitizeMol(m)
        except Exception:
            continue
        label = ",".join(f"R{s}={name}" for s, (name, _) in zip(sites, combo))
        out.append((label, Chem.MolToSmiles(Chem.RemoveHs(m))))
        if len(out) >= max_candidates:
            break
    return out


def ms_check(smiles: str) -> dict:
    """Formula, carbon number and DBE, to compare with the 21T FT-ICR MS formula space
    (PSJ 2026: C10-C70, O<=20, N<=4, S<=4, plus Na/Mg/Fe adducts; acetone extract follows the PAH line)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    count = lambda el: sum(1 for a in m.GetAtoms() if a.GetSymbol() == el)
    C, H, N = count("C"), count("H"), count("N")
    hal = sum(count(x) for x in ("F", "Cl", "Br", "I"))
    dbe = C + 1 - (H + hal - N) / 2
    ok = 10 <= C <= 70 and count("O") <= 20 and N <= 4 and count("S") <= 4
    return {"formula": CalcMolFormula(m), "C": C, "DBE": dbe, "in_ms_range": ok}
