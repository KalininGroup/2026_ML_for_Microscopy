"""Apply the proposed fixes in a disposable git archive. Never edit the user's simulator."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PIN = "54f8bba11a448ea0872020695580ede2923d27b8"
PATCHES = sorted((ROOT / "patches").glob("*.patch"))


def replay(patched, patches=PATCHES):
    results = {}
    for patch in patches:
        script = ROOT / "findings" / patch.stem / "repro.py"
        run = subprocess.run(
            [sys.executable, str(script), "--check-fix"], capture_output=True, text=True
        )
        if patched:
            if run.returncode:
                raise RuntimeError(run.stderr)
            rows = json.loads(run.stdout)
            idx = patch.name[:2]
            if idx == "01":
                evidence = {"max_abs_excess_A2": max(abs(p["excess_A2"]) for p in rows)}
            elif idx == "02":
                evidence = {
                    "changing_arrays": sum(p.get("pair_changed", False) for p in rows)
                }
            elif idx == "03":
                evidence = {"labelled_source_widths": len(rows)}
            elif idx == "04":
                evidence = {
                    "averaged_rms_ratios": [p["averaged_rms_ratio"] for p in rows]
                }
            elif idx == "06":
                evidence = {"calibrated_focus_pairs": len(rows)}
            elif idx == "07":
                evidence = {
                    "ratios_1000mm": [
                        p["integrals"][0]["ratio"]
                        for p in rows
                        if p["camera_mm"] == 1000
                    ]
                }
            elif idx == "08":
                evidence = {
                    "matrix_ratios": [
                        rows[i + 3]["levels"][1]["matrix"]
                        / rows[i]["levels"][1]["matrix"]
                        for i in (0, 4)
                    ]
                }
            elif idx == "09":
                evidence = {"I200_rel_900K": rows[-1]["I200_rel"]}
            elif idx == "10":
                evidence = {"rel_discrepancy_100mrad": rows[-1]["rel_discrepancy"]}
            elif idx == "11":
                evidence = {"observed_vs_theory_high": [rows[-1]["observed_ratio"], rows[-1]["theory_ratio"]]}
            else:
                evidence = {
                    "max_state_error_mrad": max(
                        abs(p["state_mrad"] - p["requested_mrad"]) for p in rows
                    )
                }
            results[patch.stem] = {"after": "PASS", **evidence}
        else:
            if run.returncode == 0 or "AssertionError" not in run.stderr:
                raise RuntimeError(
                    f"Expected failed physical check for {patch.stem}: {run.stderr}"
                )
            check = next(
                line.strip()
                for line in run.stderr.splitlines()
                if line.strip().startswith("assert ")
            )
            expected = {
                "01": "fit[",
                "02": "not np.array_equal",
                "03": "probe_kind",
                "04": "not equal",
                "05": "reported ==",
                "06": "ronchigram_aperture_mrad",
                "07": "0.1 < relative",
                "08": "np.log(external",
                "09": "I200_rel",
                "10": "rel_discrepancy",
                "11": "observed_ratio",
            }
            assert expected[patch.name[:2]] in check, run.stderr
            results[patch.stem] = {"before": "FAIL", "failed_check": check}
        print(patch.stem, results[patch.stem], flush=True)
    return results


def controls(directory):
    from mic3.audit.hypothesis import Registry
    from mic3.audit.runner import SweepRunner
    from mic3.instrument.client import Instrument

    # Compare every archived pass in these specified screens, retaining original tolerances.
    controls = [
        "b0daa69e",
        "4d863e45",
        "640f304d",
        "7be8b253",
        "86dc2a69",
        "00b9e378",
        "2f1ff8f1",
        "a7dd62b7",
        "e44e630d",
        "3c1ad1b1",
    ]
    reg = Registry(directory / "audit")
    shutil.copytree(ROOT / "results/audit/hypotheses", reg.hdir)
    stats = {}
    with Instrument() as inst:
        for suffix in controls:
            path = next(
                (ROOT / "results/audit/sweeps").glob(f"H-*{suffix}/*-temview.json")
            )
            d = json.loads(path.read_text())
            indices = [p["index"] for p in d["points"] if p["passed"]]
            if suffix == "3c1ad1b1":
                indices.remove(3)  # 10 mrad at 200 kV is below the five-pixel cutoff.
            out = SweepRunner(inst, reg, raw_dir=None).run(
                d["hypothesis_id"], point_indices=indices
            )
            failed = [p.index for p in out.points if not p.passed]
            assert not failed and out.n_pass == len(indices), (suffix, failed)
            stats[suffix] = {"passed": out.n_pass, "indices": indices}
            print(suffix, out.n_pass, "preserved", flush=True)
    return stats


def verify(tmp):
    source = Path(
        os.environ.get("TEMVIEW_ROOT", ROOT / "data/vendor/TEM-view")
    ).resolve()
    export = tmp / "TEM-view"
    export.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            ["git", "-C", source, "archive", PIN], stdout=archive, check=True
        )
        archive.seek(0)
        subprocess.run(["tar", "-xf", "-", "-C", export], stdin=archive, check=True)
    os.environ["TEMVIEW_ROOT"] = str(export)
    before = replay(False)
    isolated = {}
    for patch in PATCHES:
        subprocess.run(["git", "apply", patch], cwd=export, check=True)
        try:
            isolated[patch.stem] = replay(True, [patch])[patch.stem]
        finally:
            subprocess.run(["git", "apply", "--reverse", patch], cwd=export, check=True)
    for patch in PATCHES:
        subprocess.run(["git", "apply", "--check", patch], cwd=export, check=True)
        subprocess.run(["git", "apply", patch], cwd=export, check=True)
    after = replay(True)
    rows = {
        p.stem: {
            **before[p.stem],
            **after[p.stem],
            "patch_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in PATCHES
    }
    report = {
        "pin": PIN,
        "checks": rows,
        "isolated": isolated,
        "preserved": controls(tmp),
    }
    (ROOT / "results/patch_validation.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        verify(Path(work))
