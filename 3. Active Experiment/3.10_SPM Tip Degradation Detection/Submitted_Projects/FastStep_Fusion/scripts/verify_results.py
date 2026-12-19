#!/usr/bin/env python3
"""Verify the headline FastStep-Fusion results from the shipped report JSONs.

This script is a self-contained integrity check for the public repository.  It does NOT
re-run the detector on the challenge data (that data is not redistributed here); instead it
asserts that the numbers quoted in README.md and figures/ match the official result files
shipped in reports/, that the threshold embedded in the detector equals the calibrated
threshold, that the causality audit passed on all 80 holdout scans, and that inference
code imports only NumPy / SciPy / the Python standard library.

Requirements: Python 3.10+ with NumPy and SciPy (used by the detector import check in a
subprocess; the script itself uses only the standard library).
Usage (from the repository root):
    python scripts/verify_results.py
Exit status: 0 if every check passes, non-zero otherwise.

Optional: if a file named predictions_v7.csv (the 50-scan blind-test predictions file) is
placed next to this script or in the repository root, its MD5 / SHA-256, 50-row count and
12-column header are verified as well.  The file is intentionally NOT shipped in this
repository.
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SUB = ROOT / "submission_v7"

# Official pooled-40 clean calibration of the runtime predictions (score.py calibrate).
TAU = 0.19943460553660383
TAU_STR = "0.19943460553660383"

BLIND_MD5 = "d5a3a59b77d5597b788c0336ee33e13e"
BLIND_SHA256 = "3db5b3dccb7873ee46e9dbbc17263f140d2fa58ecfb671d82f6bd1f588733774"
BLIND_COLUMNS = ["scan_id", "file", "sha256", "degraded", "predicted_class", "onset_line",
                 "p_deg_max", "p_class_0", "p_class_1", "p_class_2", "p_class_3", "p_class_4"]

FORBIDDEN_RUNTIME_MODULES = {"torch", "sklearn", "joblib", "pandas", "tensorflow", "keras",
                             "lightgbm", "xgboost", "catboost", "onnxruntime", "requests",
                             "urllib3", "httpx", "aiohttp"}

_results: list[tuple[str, str, str]] = []   # (status, name, detail)


def check(name: str, ok: bool, detail: str = "") -> bool:
    ok = bool(ok)
    _results.append(("PASS" if ok else "FAIL", name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


def skip(name: str, detail: str = "") -> None:
    _results.append(("SKIP", name, detail))
    print(f"[SKIP] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol: float = 1e-9) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return False


def load_json(path: Path, label: str):
    if not path.exists():
        check(f"report file present: {label}", False, f"missing {path.relative_to(ROOT)}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        check(f"report file parses: {label}", False, repr(exc))
        return None


# --------------------------------------------------------------------------- 1. files
def check_files() -> dict:
    names = ["v7_2_official_results.json", "official_score_val_v7_2.json",
             "official_score_train_v7_2.json", "official_score_holdout_v7_2.json",
             "official_calibrate_v7_2.json", "certification_checks.json",
             "causality_audit.json", "blind_validation.json", "runtime_guard_v7_2.txt"]
    docs = {}
    ok = True
    for n in names:
        p = REPORTS / n
        good = p.exists() and p.stat().st_size > 0
        ok = ok and good
        if not good:
            check(f"report file present: reports/{n}", False)
        if p.suffix == ".json" and good:
            docs[n] = load_json(p, f"reports/{n}")
    check("all report JSONs present (reports/)", ok, f"{len(names)} files")
    check("detector source present: submission_v7/detector_v7.py", (SUB / "detector_v7.py").exists())
    return docs


# --------------------------------------------------------------------------- 2. val
def check_val(docs: dict) -> None:
    res = docs.get("v7_2_official_results.json")
    val = docs.get("official_score_val_v7_2.json")
    if res is None or val is None:
        return
    v, rv = val, res["val"]
    check("val: n_scans = 50", v.get("n_scans") == 50, str(v.get("n_scans")))
    check("val: tau equals calibrated TAU", v.get("tau") == TAU, repr(v.get("tau")))
    out = v.get("trigger_outcomes_degraded", {})
    check("val: valid/premature/missed = 31/3/6",
          (out.get("valid"), out.get("premature"), out.get("missed")) == (31, 3, 6),
          f"{out.get('valid')}/{out.get('premature')}/{out.get('missed')}")
    check("val: latency mean = 106.725 lines", close(v["latency_lines"]["mean"], 106.725, 1e-9),
          f"{v['latency_lines']['mean']:.6f}")
    check("val: latency median = 1.0 line", close(v["latency_lines"]["median"], 1.0, 1e-12),
          f"{v['latency_lines']['median']}")
    check("val: macro-F1 = 0.6394", close(v["macro_f1"], 0.6394, 5e-5), f"{v['macro_f1']:.6f}")
    f1 = v.get("f1_by_class", [])
    check("val: per-class F1 = [0.667, 0.737, 0.667, 0.421, 0.706]",
          len(f1) == 5 and all(close(a, b, 5e-4) for a, b in
                               zip(f1, [0.6667, 0.7368, 0.6667, 0.4211, 0.7059])),
          "[" + ", ".join(f"{x:.3f}" for x in f1) + "]")
    check("val: clean FAR = 2/10 = 0.20",
          close(v.get("false_alarm_rate_clean"), 0.20, 1e-12) and len(rv.get("clean_fa", [])) == 2,
          f"{rv.get('false_alarm_rate_clean')} ({len(rv.get('clean_fa', []))} clean scans: "
          + ", ".join(x["scan_id"] for x in rv.get("clean_fa", [])) + ")")
    check("val: false alarms at lines 168 (val_001) and 273 (val_024)",
          [(x["scan_id"], x["trigger"]) for x in rv.get("clean_fa", [])] ==
          [("scan_val_001", 168), ("scan_val_024", 273)])

    # per-class latency table c1..c4 (valid/premature/missed, median latency, F1)
    exp = {1: (7, 1, 2, 128.0), 2: (9, 0, 1, 0.0), 3: (7, 0, 3, 4.0), 4: (8, 2, 0, 0.5)}
    pc = {int(p["cls"]): p for p in rv.get("per_class", [])}
    ok = all(c in pc and (pc[c]["valid"], pc[c]["premature"], pc[c]["missed"], pc[c]["median"]) == e
             for c, e in exp.items())
    check("val: per-class valid/premature/missed and median latency (c1..c4)",
          ok, " ".join(f"c{c}: {pc[c]['valid']}/{pc[c]['premature']}/{pc[c]['missed']} med {pc[c]['median']}"
                       for c in sorted(pc)))
    check("val: radius RMSE = 5.663 nm (n=20, classes 1-2)",
          close(rv["radius"]["mean"], 5.663, 5e-4) and rv["radius"]["n"] == 20,
          f"{rv['radius']['mean']:.4f} nm, n={rv['radius']['n']}")
    check("val: surface RMSE = 3.230 nm (n=34, analytic degraded)",
          close(rv["surface"]["mean"], 3.230, 5e-4) and rv["surface"]["n"] == 34,
          f"{rv['surface']['mean']:.4f} nm, n={rv['surface']['n']}")

    # cross-file agreement: official score JSON vs consolidated results JSON
    check("val: official score JSON and consolidated results JSON agree",
          (rv["valid"], rv["premature"], rv["missed"]) ==
          (out["valid"], out["premature"], out["missed"])
          and close(rv["latency_mean"], v["latency_lines"]["mean"], 1e-9)
          and close(rv["latency_median"], v["latency_lines"]["median"], 1e-12)
          and close(rv["macro_f1"], v["macro_f1"], 1e-12))


# --------------------------------------------------------------------------- 3. train
def check_train(docs: dict) -> None:
    res = docs.get("v7_2_official_results.json")
    val = docs.get("official_score_train_v7_2.json")
    if res is None or val is None:
        return
    v, rv = val, res["train"]
    out = v.get("trigger_outcomes_degraded", {})
    check("train: n_scans = 150", v.get("n_scans") == 150)
    check("train: valid/premature/missed = 97/6/17",
          (out.get("valid"), out.get("premature"), out.get("missed")) == (97, 6, 17),
          f"{out.get('valid')}/{out.get('premature')}/{out.get('missed')} (in-sample for the full models)")
    check("train: latency mean = 113.09 lines", close(v["latency_lines"]["mean"], 113.0917, 1e-3),
          f"{v['latency_lines']['mean']:.4f}")
    check("train: latency median = 5.0 lines", close(v["latency_lines"]["median"], 5.0, 1e-12))
    check("train: clean FA = 0/30",
          close(v.get("false_alarm_rate_clean"), 0.0, 1e-12) and len(rv.get("clean_fa", [])) == 0)
    check("train: macro-F1 = 0.8486 (in-sample)", close(v["macro_f1"], 0.8486, 5e-5),
          f"{v['macro_f1']:.6f}")
    check("train: results JSON agrees with official score JSON",
          (rv["valid"], rv["premature"], rv["missed"]) ==
          (out["valid"], out["premature"], out["missed"])
          and close(rv["macro_f1"], v["macro_f1"], 1e-12))


# --------------------------------------------------------------------------- 4. holdout
def check_holdout(docs: dict) -> None:
    res = docs.get("v7_2_official_results.json")
    val = docs.get("official_score_holdout_v7_2.json")
    if res is None or val is None:
        return
    v, rv = val, res["holdout"]
    out = v.get("trigger_outcomes_degraded", {})
    check("holdout: n_scans = 80 (fresh-seed synthetic)", v.get("n_scans") == 80)
    check("holdout: valid/premature/missed = 59/0/5",
          (out.get("valid"), out.get("premature"), out.get("missed")) == (59, 0, 5),
          f"{out.get('valid')}/{out.get('premature')}/{out.get('missed')}")
    check("holdout: latency mean = 70.625 lines", close(v["latency_lines"]["mean"], 70.625, 1e-9),
          f"{v['latency_lines']['mean']:.6f}")
    check("holdout: latency median = 1.0 line", close(v["latency_lines"]["median"], 1.0, 1e-12))
    check("holdout: clean FA = 4/16 = 0.25",
          close(v.get("false_alarm_rate_clean"), 0.25, 1e-12) and len(rv.get("clean_fa", [])) == 4,
          ", ".join(x["scan_id"] for x in rv.get("clean_fa", [])))
    check("holdout: macro-F1 = 0.6753", close(v["macro_f1"], 0.6753, 5e-5),
          f"{v['macro_f1']:.6f}")
    check("holdout: radius RMSE = 4.857 nm (n=32, classes 1-2)",
          close(v["radius_rmse_nm_classes_1_2"]["mean"], 4.857, 5e-4)
          and v["radius_rmse_nm_classes_1_2"]["n"] == 32
          and close(rv["radius"]["mean"], v["radius_rmse_nm_classes_1_2"]["mean"], 1e-9),
          f"{v['radius_rmse_nm_classes_1_2']['mean']:.4f} nm, n={v['radius_rmse_nm_classes_1_2']['n']}")
    check("holdout: surface RMSE = 3.667 nm (n=64, analytic degraded)",
          close(v["surface_rmse_nm_degraded"]["mean"], 3.667, 5e-4)
          and v["surface_rmse_nm_degraded"]["n"] == 64
          and close(rv["surface"]["mean"], v["surface_rmse_nm_degraded"]["mean"], 1e-9),
          f"{v['surface_rmse_nm_degraded']['mean']:.4f} nm, n={v['surface_rmse_nm_degraded']['n']}")


# --------------------------------------------------------------------------- 5. tau
def check_tau(docs: dict) -> None:
    cal = docs.get("official_calibrate_v7_2.json")
    cert = docs.get("certification_checks.json")
    res = docs.get("v7_2_official_results.json")
    if cal is not None:
        check("calibrate: tau = 0.19943460553660383", cal.get("tau") == TAU, repr(cal.get("tau")))
        check("calibrate: pooled clean n = 40 (train 30 + val 10)",
              cal.get("n_clean_scans") == 40 and cal.get("n_clean_by_manifest") == [30, 10])
        check("calibrate: pooled clean FAR = 2/40 = 0.05",
              close(cal.get("false_alarm_rate_clean"), 0.05, 1e-12) and cal.get("target_far") == 0.05)
    if res is not None:
        c = res.get("calibration", {})
        check("results: tau_official == tau_embedded == TAU",
              c.get("tau_official") == TAU and c.get("tau_embedded") == TAU and c.get("equal_to_embedded") is True,
              f"n_clean={c.get('n_clean')}")
    if cert is not None:
        c = cert.get("calibration", {})
        check("certification: recomputed calibrate tau round-trips to embedded TAU",
              c.get("tau_calibrate_recomputed") == TAU
              and c.get("roundtrip_tau_calibrate_matches_embedded") is True,
              f"diff to offline Fusion2 tau = {c.get('diff_task_minus_cal')}")
        te = cert.get("tau_equivalence", {})
        ok = all(te.get(s, {}).get("trigger_presence_diffs") == 0
                 and te.get(s, {}).get("anchor_or_trigger_diffs") == 0 for s in ("val", "train", "holdout"))
        check("certification: identical triggers at calibrated and offline tau on 280 scans",
              ok, "0 diffs on val 50 / train 150 / holdout 80")


# --------------------------------------------------------------------------- 6. TAU constant
def check_tau_constant() -> None:
    p = SUB / "detector_v7.py"
    if not p.exists():
        check("detector_v7.py: TAU constant equals calibrated value", False, "file missing")
        return
    src = p.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        check("detector_v7.py: parses", False, repr(exc))
        return
    found = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TAU" for t in node.targets):
            try:
                found = ast.literal_eval(node.value)
            except Exception:  # noqa: BLE001
                found = None
    check("detector_v7.py: TAU constant equals calibrated value", found == TAU,
          f"TAU={found!r}, expected {TAU_STR}")
    check("detector_v7.py: TAU literal has the exact 17-digit form",
          f"TAU = {TAU_STR}" in src, f"TAU = {TAU_STR}")


# --------------------------------------------------------------------------- 7. causality
def check_causality(docs: dict) -> None:
    a = docs.get("causality_audit.json")
    cert = docs.get("certification_checks.json")
    if a is not None:
        check("causality audit: status passed", a.get("causality_audit") == "passed",
              str(a.get("causality_audit")))
        check("causality audit: 80/80 scans replayed with a decoy cut",
              a.get("n_scans") == 80 and len(a.get("audit_cut_lines", {})) == 80
              and a.get("audit_cuts_per_scan") == 1,
              f"n_scans={a.get('n_scans')}, cuts={len(a.get('audit_cut_lines', {}))}")
        check("causality audit: 0 defaulted scans", a.get("scans_defaulted") == 0)
    if cert is not None:
        r = cert.get("runtime", {})
        h = r.get("holdout", {})
        check("certification: holdout causality_audit = passed, 1 decoy cut per scan, 0 defaulted",
              h.get("causality_audit") == "passed" and h.get("audit_cuts_per_scan") == 1
              and h.get("defaulted_any") is False)
        check("certification: all 50 val + 150 train scans committed 1024 rows",
              all(r.get(s, {}).get("committed_rows_min") == 1024
                  and r.get(s, {}).get("committed_rows_max") == 1024
                  and r.get(s, {}).get("defaulted_any") is False for s in ("val", "train")))
        rv = cert.get("runtime_vs_offline", {})
        check("certification: streaming runtime matches offline Fusion2 arrays",
              rv.get("val", {}).get("trigger_presence_mismatch") == 0
              and rv.get("val", {}).get("max_abs_p", 1.0) < 1e-5,
              f"val max |dp| = {rv.get('val', {}).get('max_abs_p')}")


# --------------------------------------------------------------------------- 8. imports
def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return (isinstance(t, ast.Compare) and isinstance(t.left, ast.Name) and t.left.id == "__name__"
            and len(t.comparators) == 1 and isinstance(t.comparators[0], ast.Constant)
            and t.comparators[0].value == "__main__")


def _iter_imports(node: ast.AST):
    """Yield (module, lineno) for imports outside `if __name__ == '__main__'` blocks."""
    if _is_main_guard(node):
        return
    if isinstance(node, ast.Import):
        for a in node.names:
            yield a.name.split(".")[0], node.lineno
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0 and node.module:
            yield node.module.split(".")[0], node.lineno
    for child in ast.iter_child_nodes(node):
        yield from _iter_imports(child)


def check_imports() -> None:
    py_files = sorted(SUB.rglob("*.py"))
    if not py_files:
        check("inference imports: NumPy/SciPy/stdlib only", False, "no .py files in submission_v7/")
        return
    local = {p.stem for p in py_files} | {p.name for p in SUB.rglob("*") if p.is_dir() and p.name != "__pycache__"}
    local |= {"models", "features", "model_numpy"}
    allowed = set(sys.stdlib_module_names) | {"numpy", "scipy"} | local
    bad: list[str] = []
    forbidden_hits: list[str] = []
    n_imports = 0
    for p in py_files:
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            bad.append(f"{p.relative_to(SUB)}: SyntaxError {exc}")
            continue
        for mod, lineno in _iter_imports(tree):
            n_imports += 1
            if mod in FORBIDDEN_RUNTIME_MODULES:
                forbidden_hits.append(f"{p.relative_to(SUB)}:{lineno} imports {mod}")
            elif mod not in allowed:
                bad.append(f"{p.relative_to(SUB)}:{lineno} imports {mod}")
    check("inference imports: no torch/sklearn/joblib/pandas etc. in submission_v7/",
          not forbidden_hits, "; ".join(forbidden_hits) if forbidden_hits else "none found")
    check("inference imports: only NumPy, SciPy, stdlib and local modules",
          not bad, "; ".join(bad) if bad else f"{n_imports} module-level imports across {len(py_files)} files")

    # Hard runtime guard: import the detector in a fresh interpreter that refuses
    # any attempt to import the forbidden packages.
    code = (
        "import sys\n"
        "BLOCKED = " + repr(sorted(FORBIDDEN_RUNTIME_MODULES)) + "\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] in BLOCKED:\n"
        "            raise ImportError('blocked module: ' + name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from detector_v7 import Detector, TAU\n"
        "assert TAU == " + repr(TAU) + ", TAU\n"
        "print('IMPORT_OK', TAU)\n"
    )
    env = {"PYTHONPATH": str(SUB), "PATH": __import__("os").environ.get("PATH", ""),
           "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    try:
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                              timeout=120, cwd=str(ROOT), env=env)
        ok = proc.returncode == 0 and "IMPORT_OK" in proc.stdout
        detail = (proc.stdout.strip().splitlines()[-1] if proc.stdout.strip()
                  else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "no output"))
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, repr(exc)
    check("runtime guard: detector_v7 imports and exposes TAU with blocked packages unavailable",
          ok, detail)


# --------------------------------------------------------------------------- 9. blind (optional)
def check_blind_optional() -> None:
    candidates = [Path(__file__).resolve().parent / "predictions_v7.csv", ROOT / "predictions_v7.csv"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        skip("blind predictions_v7.csv not present (intentionally not shipped; checksum recorded in README.md)",
             "MD5 " + BLIND_MD5)
        return
    raw = path.read_bytes()
    md5 = hashlib.md5(raw).hexdigest()   # noqa: S324 - integrity against the recorded value, not security
    sha = hashlib.sha256(raw).hexdigest()
    check("blind predictions_v7.csv: MD5 matches recorded value", md5 == BLIND_MD5, md5)
    check("blind predictions_v7.csv: SHA-256 matches recorded value", sha == BLIND_SHA256, sha)
    lines = raw.decode("utf-8-sig").splitlines()
    header = lines[0].split(",") if lines else []
    check("blind predictions_v7.csv: 12 columns in template order", header == BLIND_COLUMNS, str(len(header)))
    check("blind predictions_v7.csv: 50 data rows (50 scans + header)",
          len(lines) - 1 == 50 and len(lines) == 51, f"{len(lines) - 1} data rows")


# --------------------------------------------------------------------------- main
def main() -> int:
    print("FastStep-Fusion v7.2 - result verification")
    print(f"repository root: {ROOT}")
    print("-" * 78)
    docs = check_files()
    check_val(docs)
    check_train(docs)
    check_holdout(docs)
    check_tau(docs)
    check_tau_constant()
    check_causality(docs)
    check_imports()
    check_blind_optional()
    print("-" * 78)
    n_pass = sum(1 for s, _, _ in _results if s == "PASS")
    n_fail = sum(1 for s, _, _ in _results if s == "FAIL")
    n_skip = sum(1 for s, _, _ in _results if s == "SKIP")
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed, {n_skip} skipped")
    if n_fail:
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
