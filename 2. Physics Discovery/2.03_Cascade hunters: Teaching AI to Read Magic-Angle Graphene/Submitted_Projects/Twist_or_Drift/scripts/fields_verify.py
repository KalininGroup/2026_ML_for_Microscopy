"""SHAPE study: integrity and reproduction checks.

    python scripts/fields_verify.py [--clean DIR]

1. the stamped protocol and code are unchanged (sha256 in prereg_stamp.json);
2. the two blind runs were collected after the stamp;
3. with --clean DIR (the results/fields_shape folder of an independent rerun in a clean copy): every result file is
   numerically identical (time stamps and run times ignored) and the collected inputs have the same hashes;
4. the sealed prediction tables of the entry are recorded with their hashes (this study never opens them).
Writes results/fields_shape/verify.json; exit status 1 if a check fails.
"""
import argparse
import json
import subprocess
from pathlib import Path

from fields_common import OUT, ROOT, T_TEST, run_name, sha256

IGNORE = {"utc", "seconds", "collected_utc", "date_u", "confirm_utc", "inputs_sha256"}   # bookkeeping, not results
FILES = ["confirm.json", "selftest.json", "posthoc.json", "summary.json", "train_preview.json", "rows.json"]


def diff(a, b, path=""):
    """Largest absolute numeric difference between two JSON trees; structural differences are returned as text."""
    if isinstance(a, dict) and isinstance(b, dict):
        worst, bad = 0.0, []
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                bad.append(f"{path}/{k} missing")
                continue
            w, x = diff(a[k], b[k], f"{path}/{k}")
            worst, bad = max(worst, w), bad + x
        return worst, bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return 0.0, [f"{path} length"]
        worst, bad = 0.0, []
        for i, (x, y) in enumerate(zip(a, b)):
            w, z = diff(x, y, f"{path}[{i}]")
            worst, bad = max(worst, w), bad + z
        return worst, bad
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or a is None:
        return 0.0, ([] if a == b else [f"{path}: {a!r} != {b!r}"])
    return abs(float(a) - float(b)), []


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean", default="")
    a = p.parse_args()
    stamp = json.loads((OUT / "prereg_stamp.json").read_text())
    man = json.loads((OUT / "inputs.json").read_text())
    res = {"utc": subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip(),
           "stamp_utc": stamp["utc"], "checks": {}}
    changed = [f for f, h in stamp["sha256"].items() if not (ROOT / f).exists() or sha256(ROOT / f) != h]
    res["checks"]["stamped_files_unchanged"] = {"pass": not changed, "changed": changed}
    blind = {n: man[n]["collected_utc"] for n in (run_name("HF", T_TEST), run_name("HF2", T_TEST))}
    res["checks"]["blind_runs_collected_after_stamp"] = {"pass": all(t >= stamp["utc"] for t in blind.values()), **blind}
    res["checks"]["no_blind_run_in_stamp"] = {"pass": not any(n in stamp["inputs_at_stamp"] for n in blind)}
    if a.clean:
        clean = Path(a.clean)
        files = FILES + [f"sens/{f.name}" for f in sorted((OUT / "sens").glob("*.json"))]
        rep, ok = {}, True
        for f in files:
            if not (clean / f).exists():
                rep[f] = "missing in the clean rerun"
                ok = False
                continue
            w, bad = diff(json.loads((OUT / f).read_text()), json.loads((clean / f).read_text()))
            rep[f] = {"max_abs_difference": w, "structural": bad[:5]}
            ok &= (w == 0.0 and not bad)
        cman = json.loads((clean / "inputs.json").read_text())
        same = {n: man[n]["sha256"] == cman.get(n, {}).get("sha256") for n in man}
        res["checks"]["clean_rerun_identical"] = {"pass": bool(ok), "files": rep}
        res["checks"]["clean_rerun_same_inputs"] = {"pass": all(same.values()), "runs": same}
        body = lambda f: [l for l in f.read_text().splitlines() if not l.startswith("Protocol stamp")]
        res["checks"]["tables_identical"] = {"pass": (clean / "TABLE.md").exists()
                                             and body(OUT / "TABLE.md") == body(clean / "TABLE.md")}
    sealed = {f: sha256(ROOT / f) for f in ("real_predictions.csv", "results/predictions.csv") if (ROOT / f).exists()}
    res["sealed_tables_sha256"] = sealed
    res["all_pass"] = all(c["pass"] for c in res["checks"].values())
    (OUT / "verify.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    files = sorted(ROOT.glob("scripts/fields_*.py")) + [ROOT / "docs/SHAPE.md"] + sorted(
        f for f in OUT.rglob("*") if f.is_file() and f.name != "MANIFEST_SHAPE.json")
    manifest = {str(f.relative_to(ROOT)): {
        "sha256": sha256(f), "bytes": f.stat().st_size,
        "export": "no: raw solver output, rebuilt by the public solver scripts" if "/inputs/" in str(f) else "yes"}
        for f in files}
    (OUT / "MANIFEST_SHAPE.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for k, c in res["checks"].items():
        print("PASS" if c["pass"] else "FAIL", k)
    print("sealed tables:", {k: v[:12] for k, v in sealed.items()})
    raise SystemExit(0 if res["all_pass"] else 1)


if __name__ == "__main__":
    main()
