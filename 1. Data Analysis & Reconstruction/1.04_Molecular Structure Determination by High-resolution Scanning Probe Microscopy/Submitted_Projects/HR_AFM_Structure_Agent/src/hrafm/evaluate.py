"""Evaluation metrics for Challenge 1.4.

Two kinds of reference:
  exact  - known molecules (PTCDA, H2Pc, TOAT, TOAT-Cl-2Br): full structure is known.
  expert - Zahl's pitch assignments: best guesses of the CARBON CORE only (side groups are CH3
           placeholders or missing), so we score cores, never side groups.
Confidence quality is scored with the Brier score and expected calibration error (ECE).
"""
from __future__ import annotations

import math
import random

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors as D

RDLogger.DisableLog("rdApp.*")


def mol(smi: str | None):
    if not smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        m = Chem.MolFromSmiles(smi, sanitize=False)
        if m is not None:
            try:
                m.UpdatePropertyCache(strict=False); Chem.FastFindRings(m)
            except Exception:
                return None
    return m


def core(m):
    """Drop dummy/R atoms and acyclic carbon chains (CH3 placeholders, alkyls) -> aromatic/ring core."""
    if m is None:
        return None
    rw = Chem.RWMol(m)
    while True:
        Chem.FastFindRings(rw)
        drop = [a.GetIdx() for a in rw.GetAtoms()
                if a.GetAtomicNum() == 0 or (a.GetAtomicNum() == 6 and not a.IsInRing() and a.GetDegree() <= 1)]
        if not drop:
            break
        for i in sorted(drop, reverse=True):
            rw.RemoveAtom(i)
    c = rw.GetMol()
    try:
        Chem.SanitizeMol(c)
    except Exception:
        c.UpdatePropertyCache(strict=False); Chem.FastFindRings(c)
    return c


def key(m) -> str:
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m) or Chem.MolToSmiles(m)
    except Exception:
        return Chem.MolToSmiles(m)


def tanimoto(a, b) -> float:
    if a is None or b is None:
        return 0.0
    try:
        fa = AllChem.GetMorganFingerprintAsBitVect(a, 2, 2048)
        fb = AllChem.GetMorganFingerprintAsBitVect(b, 2, 2048)
        return float(DataStructs.TanimotoSimilarity(fa, fb))
    except Exception:
        return 0.0


def props(m) -> dict:
    if m is None:
        return {}
    rings = [len(r) for r in Chem.GetSymmSSSR(m)]     # smallest rings (FastFindRings can miss the 5-ring)
    return {"C": sum(a.GetAtomicNum() == 6 for a in m.GetAtoms()), "rings": len(rings),
            "five": rings.count(5), "S": sum(a.GetAtomicNum() == 16 for a in m.GetAtoms())}


def compare(pred_smi: str, ref_smi: str, kind: str) -> dict:
    """Score one predicted structure against one reference."""
    p, r = mol(pred_smi), mol(ref_smi)
    pc, rc = core(p), core(r)
    pp, rp = props(pc), props(rc)
    out = {"valid": p is not None,
           "core_exact": bool(pc is not None and rc is not None and key(pc) == key(rc)),
           "core_tanimoto": round(tanimoto(pc, rc), 3),
           "dC_core": (pp.get("C", 0) - rp.get("C", 0)) if pp and rp else None,
           "d_rings": (pp.get("rings", 0) - rp.get("rings", 0)) if pp and rp else None,
           "five_ring_ok": (pp.get("five") == rp.get("five")) if pp and rp else False}
    if kind == "exact":
        out["exact"] = bool(p is not None and r is not None and key(p) == key(r))
        out["tanimoto"] = round(tanimoto(p, r), 3)
        try:
            out["formula_ok"] = D.CalcMolFormula(p) == D.CalcMolFormula(r)
        except Exception:
            out["formula_ok"] = False
    return out


def correct(score: dict, kind: str) -> bool:
    """Definition of a 'correct' answer used for accuracy and calibration."""
    return bool(score.get("exact")) if kind == "exact" else bool(score.get("core_exact"))


def best_against(pred_smi: str, refs: list[str], kind: str) -> dict:
    """A scan can hold several reference molecules (multi-unit groups): use the best-matching one."""
    scores = [dict(compare(pred_smi, r, kind), ref=r) for r in refs if r]
    if not scores:
        return {}
    return max(scores, key=lambda s: (correct(s, kind), s.get("core_tanimoto", 0)))


# ---------- statistics ----------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h), 3), round(min(1, c + h), 3))


def bootstrap_mean(x: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not x:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(x) for _ in x) / len(x) for _ in range(n))
    return (round(sum(x) / len(x), 3), round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3))


def brier(conf: list[float], hit: list[bool]) -> float:
    return round(float(np.mean([(c - float(h)) ** 2 for c, h in zip(conf, hit)])), 4) if conf else float("nan")


def ece(conf: list[float], hit: list[bool], bins: int = 5) -> tuple[float, list[dict]]:
    """Expected calibration error: does '70 % confident' mean right 70 % of the time?"""
    if not conf:
        return float("nan"), []
    edges = np.linspace(0, 1, bins + 1)
    rows, total = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (hi == 1 and c == 1)]
        if not idx:
            continue
        mc = float(np.mean([conf[i] for i in idx])); acc = float(np.mean([hit[i] for i in idx]))
        total += len(idx) / len(conf) * abs(mc - acc)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "mean_conf": round(mc, 3), "accuracy": round(acc, 3)})
    return round(total, 4), rows


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial CI (conservative; right for small n and for k = 0 or k = n)."""
    from scipy.stats import beta
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (round(lo, 3), round(hi, 3))


def _logit(p, eps: float = 1e-4):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def platt_fit(conf: list[float], hit: list[bool], C: float = 1.0) -> tuple[float, float]:
    """Platt scaling: p_cal = sigmoid(a * logit(conf) + b), L2-regularised logistic regression (C = 1/lambda).
    Regularisation matters here: the calibration set is tiny (12 points) and nearly separable."""
    from sklearn.linear_model import LogisticRegression
    y = np.asarray(hit, dtype=int)
    if len(set(y)) < 2:
        raise ValueError("Platt scaling needs both right and wrong cases")
    m = LogisticRegression(C=C).fit(_logit(conf).reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def platt_apply(conf: list[float], a: float, b: float) -> list[float]:
    return [float(v) for v in 1 / (1 + np.exp(-(a * _logit(conf) + b)))]


def chance_top1(refs: list[str]) -> float:
    """Expected top-1 of the shuffle predictor (each case gets another case's reference, uniformly):
    mean over cases of (#other cases with the same reference) / (n - 1)."""
    from collections import Counter
    n, cnt = len(refs), Counter(refs)
    return float(np.mean([(cnt[r] - 1) / (n - 1) for r in refs])) if n > 1 else float("nan")


def load_target_cases(path) -> tuple[list[dict], dict[str, float]]:
    """Unlabelled target list (e.g. references/meteorite_targets.csv, columns png_path, nc_path, dx_A_per_px)
    -> (cases in run_eval's format with no reference, {png file name: dx})."""
    import csv
    from pathlib import Path
    cases, dx = [], {}
    for r in csv.DictReader(open(path)):
        png, nc = (r.get("png_path") or "").strip(), (r.get("nc_path") or "").strip()
        if not (png or nc):
            continue
        p = Path(png or nc)
        cases.append({"case_id": p.stem, "folder": p.parent.name, "scan": "", "ref_kind": "target",
                      "split": "target", "image": png, "df": nc, "ref_smiles": ""})
        if png and (r.get("dx_A_per_px") or "").strip():
            dx[Path(png).name] = float(r["dx_A_per_px"])
    return cases, dx
