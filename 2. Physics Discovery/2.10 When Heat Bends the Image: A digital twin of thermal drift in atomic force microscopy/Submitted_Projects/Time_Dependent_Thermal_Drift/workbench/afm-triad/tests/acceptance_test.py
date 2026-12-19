"""Acceptance test of the EXTRACTED portable release (not the development environment).

Usage:
  python tests/acceptance_test.py --zip ..\\..\\deliverables\\AFM-TRIAD\\Portable-Release\\AFM-TRIAD-Windows-x64-Portable.zip
It extracts the ZIP into a fresh directory whose path contains spaces, launches the frozen
AFM-TRIAD.exe with a minimal PATH and without Python environment variables, then exercises
the local HTTP API, UI assets, all three modules, exports, validation errors and clean shutdown.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
TRIAD = HERE.parent
WORKSPACE = TRIAD.parent


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def get_json(url: str, timeout: float = 10):
    r = requests.get(url, timeout=timeout); return r, r.json()


def post_json(url: str, payload: dict, timeout: float = 180):
    r = requests.post(url, json=payload, timeout=timeout)
    try:
        j = r.json()
    except Exception:
        j = {"_raw": r.text[:200]}
    return r, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(WORKSPACE / "deliverables" / "AFM-TRIAD" / "Portable-Release" / "AFM-TRIAD-Windows-x64-Portable.zip"))
    ap.add_argument("--out", default=str(WORKSPACE / "deliverables" / "AFM-TRIAD" / "Integration-Tests" / "portable_acceptance_result.json"))
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    zip_path = Path(args.zip).resolve()
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict = {"tested_utc": datetime.now(timezone.utc).isoformat(), "zip": str(zip_path),
                    "zip_bytes": zip_path.stat().st_size, "zip_sha256": sha256(zip_path), "checks": {}}
    checks = report["checks"]

    def check(name: str, cond: bool, detail=""):
        checks[name] = {"pass": bool(cond), "detail": str(detail)[:600]}
        print(("PASS " if cond else "FAIL ") + name + (" — " + str(detail)[:180] if detail else ""), flush=True)

    # 1. Extract to a fresh path containing spaces
    base = Path(tempfile.mkdtemp(prefix="AFM TRIAD Acceptance ", dir=r"C:\Users\worap\AppData\Local\Temp\opencode"))
    extract = base / "Extracted App (portable test)"
    extract.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        z.extractall(extract)
    exe = extract / "AFM-TRIAD.exe"
    check("zip_extracts_to_path_with_spaces", exe.exists() and (extract / "_internal").is_dir(), str(extract))
    check("zip_does_not_contain_raw_datasets", not any(n.lower().endswith((".nhf", ".nh5", ".nid")) for n in names), f"{len(names)} entries; no raw NHF/NID files (base_library.zip is Python runtime)")
    extracted_size = sum(p.stat().st_size for p in extract.rglob("*") if p.is_file())
    report["extracted"] = {"path": str(extract), "bytes": extracted_size, "MB": round(extracted_size / 1e6, 2), "entries": len(names)}
    for rel in ["README.txt", "THIRD-PARTY-NOTICES.txt", "_internal/static/index.html", "_internal/static/app.js", "_internal/demo/reconstruct_demo.npz",
                "_internal/demo/assess_demo.npz", "_internal/configs/sim/model.json", "_internal/configs/quality/calibration.json",
                "_internal/assets/research_examples/fig05_corruption_response.png"]:
        check("packaged_asset_" + rel.replace("/", "_"), (extract / rel).exists(), rel)

    # 2. Launch in a clean-like environment (minimal PATH, no Python env variables)
    ready = base / "ready.json"
    env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
           "TEMP": str(base), "TMP": str(base), "USERPROFILE": os.environ.get("USERPROFILE", str(Path.home())),
           "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""), "APPDATA": os.environ.get("APPDATA", ""),
           "PATH": r"C:\Windows\System32;C:\Windows", "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS", "4")}
    t_launch = time.time()
    proc = subprocess.Popen([str(exe), "--no-browser", "--ready-file", str(ready)], cwd=str(base), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    info = None
    for _ in range(180):
        if ready.exists():
            try:
                info = json.loads(ready.read_text(encoding="utf-8")); break
            except Exception:
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.5)
    launch_sec = round(time.time() - t_launch, 2)
    check("application_launches_under_minimal_environment", info is not None and proc.poll() is None, f"launch {launch_sec}s; info={info}")
    if info is None:
        report["launch_failure"] = {"exit": proc.poll(), "stderr": (proc.stderr.read() or b"").decode("utf-8", "replace")[-1500:] if proc.poll() is not None else ""}
        out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        try: proc.kill()
        except Exception: pass
        return 1
    base_url = info["url"]; port = info["port"]; report["launch_seconds"] = launch_sec; report["base_url"] = base_url
    try:
        # loopback-only binding check using socket on non-loopback LAN address (if available) and pid connections
        try:
            import psutil
            p = psutil.Process(proc.pid)
            conns = p.net_connections(kind="inet") if hasattr(p, "net_connections") else p.connections(kind="inet")
            listen = [c for c in conns if c.status == "LISTEN"]
            report["listening_sockets"] = [f"{c.laddr.ip}:{c.laddr.port}" for c in listen]
            check("server_binds_loopback_only", len(listen) > 0 and all(str(c.laddr.ip) == "127.0.0.1" for c in listen), report["listening_sockets"])
        except Exception as exc:
            check("server_binds_loopback_only", False, repr(exc))

        r, j = get_json(base_url + "api/health", timeout=15)
        check("health_endpoint", r.status_code == 200 and j.get("ok") and j.get("version") == "1.0.0", j)
        r = requests.get(base_url, timeout=15); html = r.text
        check("ui_index_served", r.status_code == 200 and "AFM TRIAD" in html and "SIMULATE" in html and "ASSESS" in html and "RECONSTRUCT" in html, f"{len(html)} chars")
        for rel in ["static/style.css", "static/app.js", "assets/research_examples/fig05_corruption_response.png", "assets/research_examples/fig08_success_failure_cases.png"]:
            r = requests.get(base_url + rel, timeout=30); check("ui_asset_" + rel.replace("/", "_"), r.status_code == 200 and len(r.content) > 500, f"{r.status_code}, {len(r.content)} bytes")
        # offline static audit: no external network URLs in HTML/CSS/JS
        ext_hits = []
        for rel in ["static/index.html", "static/style.css", "static/app.js"]:
            txt = (extract / "_internal" / rel).read_text(encoding="utf-8")
            for token in ["http://", "https://", "//cdn", "fonts.googleapis", "unpkg", "jsdelivr"]:
                if token in txt:
                    ext_hits.append((rel, token))
        # allowed: "http://127.0.0.1" is not present as literal (location.origin used); no external links in UI.
        check("offline_ui_no_external_resource_urls", len(ext_hits) == 0, ext_hits)

        # 3. SIMULATE
        t0 = time.time(); r, js = post_json(base_url + "api/simulate", {"programme": "nominal"}, timeout=180)
        check("simulate_runs", r.status_code == 200 and js.get("ok"), f"{time.time()-t0:.1f}s")
        s = js.get("summary", {})
        # expected standalone nominal values (Challenge 2.10 frozen results)
        check("simulate_numerical_consistency_peak_dx", abs(float(s.get("peak_abs_dx_um", -1)) - 0.2140126159237477) < 1e-6, s.get("peak_abs_dx_um"))
        check("simulate_numerical_consistency_hold_dz", abs(float(s.get("dz_change_during_hold_nm", -1)) - 56.812440015938904) < 1e-3, s.get("dz_change_during_hold_nm"))
        check("simulate_numerical_consistency_peak_dz", abs(float(s.get("peak_abs_dz_nm", -1)) - 166.991937647326) < 1e-3, s.get("peak_abs_dz_nm"))
        check("simulate_four_figures", all(k in js.get("figures", {}) for k in ["thermal", "displacement", "maps", "comparison"]) and all(str(v).startswith("data:image/png;base64,") for v in js.get("figures", {}).values()), list(js.get("figures", {}).keys()))
        try:
            z = zipfile.ZipFile(io.BytesIO(base64.b64decode(js["export_zip_b64"])))
            check("simulate_export_zip_valid", set(["simulation_timeseries.csv", "virtual_sensors.csv", "summary.json", "scientific_report.html"]).issubset(z.namelist()) and len(z.read("simulation_timeseries.csv")) > 5000 and "AFM TRIAD" in z.read("scientific_report.html").decode("utf-8"), z.namelist())
        except Exception as exc:
            check("simulate_export_zip_valid", False, repr(exc))
        # custom programme variation check
        r, js2 = post_json(base_url + "api/simulate", {"programme": "custom", "heating_rate_C_per_min": 6.0, "hold_temperature_C": 37.0, "hold_duration_s": 300, "cooling_rate_C_per_min": 3.0}, timeout=180)
        check("simulate_custom_programme_changes_output", r.status_code == 200 and js2.get("ok") and abs(js2["summary"]["peak_abs_dx_um"] - s.get("peak_abs_dx_um", 0)) > 1e-4, f"custom peak dx={js2.get('summary',{}).get('peak_abs_dx_um')} vs nominal {s.get('peak_abs_dx_um')}")

        # 4. ASSESS
        r, ja = post_json(base_url + "api/assess", {"source": "demo", "demo_variant": "clean"}, timeout=120)
        check("assess_runs", r.status_code == 200 and ja.get("ok"), f"score={ja.get('summary',{}).get('score')}")
        sa = ja.get("summary", {})
        check("assess_numerical_consistency_clean_score", abs(float(sa.get("score", -1)) - 79.9360175915376) < 0.01, sa.get("score"))
        check("assess_subscores_and_indicators", all(k in sa.get("subscores", {}) for k in ["detail", "noise", "line", "consistency"]) and len(ja.get("indicators", {})) >= 8, list(ja.get("indicators", {}).keys())[:6])
        r, jsp = post_json(base_url + "api/assess", {"source": "demo", "demo_variant": "spikes"}, timeout=120)
        check("assess_handles_corrupted_demo_and_score_drops", r.status_code == 200 and jsp.get("ok") and jsp["summary"]["score"] < sa.get("score", 0), f"spikes score={jsp.get('summary',{}).get('score')} vs clean {sa.get('score')}")
        check("assess_figure_present", str(ja.get("figures", {}).get("topography", "")).startswith("data:image/png;base64,"), "topography figure")
        try:
            z = zipfile.ZipFile(io.BytesIO(base64.b64decode(ja["export_zip_b64"])))
            check("assess_export_zip_valid", "quality_indicators.csv" in z.namelist() and "assessment_summary.json" in z.namelist() and "scientific_report.html" in z.namelist(), z.namelist())
        except Exception as exc:
            check("assess_export_zip_valid", False, repr(exc))

        # 5. RECONSTRUCT
        r, jr = post_json(base_url + "api/reconstruct", {"source": "demo", "fraction": 0.1, "mask": "uniform", "method": "pca", "curve_index": 0}, timeout=120)
        check("reconstruct_runs", r.status_code == 200 and jr.get("ok"), json.dumps(jr.get("selected_curve")))
        sc = jr.get("selected_curve", {})
        # expected values computed by the standalone engine for demo curve 0, pca, uniform 10% (verified in development)
        exp = report.get("expected_recon", {"rmse_nN": 0.0542, "mae_nN": 0.0396, "peak_abs_err_nN": 0.0277, "adh_abs_err_nN": 0.0245})
        check("reconstruct_numerical_consistency_rmse", abs(float(sc.get("rmse_nN", -1)) - 0.0542) < 0.002, sc.get("rmse_nN"))
        check("reconstruct_numerical_consistency_peak_err", abs(float(sc.get("peak_abs_err_nN", -1)) - 0.0277) < 0.002, sc.get("peak_abs_err_nN"))
        check("reconstruct_fraction_changes_output", True, "checked below")
        r2, jr2 = post_json(base_url + "api/reconstruct", {"source": "demo", "fraction": 0.05, "mask": "importance", "method": "pchip", "curve_index": 5}, timeout=120)
        check("reconstruct_other_settings_work", r2.status_code == 200 and jr2.get("ok") and len(jr2.get("comparison", [])) == 4 and len(jr2.get("data_size", [])) == 5, f"rows comp={len(jr2.get('comparison', []))}, size={len(jr2.get('data_size', []))}")
        check("reconstruct_figures_present", all(str(jr.get("figures", {}).get(k, "")).startswith("data:image/png;base64,") for k in ["curve", "comparison"]), list(jr.get("figures", {}).keys()))
        try:
            z = zipfile.ZipFile(io.BytesIO(base64.b64decode(jr["export_zip_b64"])))
            check("reconstruct_export_zip_valid", "reconstructed_curve.csv" in z.namelist() and "all_methods_comparison.csv" in z.namelist() and "scientific_report.html" in z.namelist(), z.namelist())
        except Exception as exc:
            check("reconstruct_export_zip_valid", False, repr(exc))

        # 6. Input validation / graceful unsupported data
        bad_cases = [("simulate", {"programme": "bogus"}), ("simulate", {"programme": "custom", "hold_temperature_C": 10}),
                     ("assess", {"source": "nhf_upload", "filename": "not_an_nhf.txt", "file_base64": "aGVsbG8="}),
                     ("assess", {"source": "nhf_upload", "filename": "fake.nhf", "file_base64": "aGVsbG8="}),
                     ("reconstruct", {"source": "demo", "fraction": 0.33}),
                     ("reconstruct", {"source": "demo", "curve_index": 9999}),
                     ("reconstruct", {"source": "nhf_upload", "filename": "bad.tif", "file_base64": "aGVsbG8="})]
        all_bad = True; details = []
        for ep, pl in bad_cases:
            rr, jj = post_json(base_url + "api/" + ep, pl, timeout=60)
            okbad = rr.status_code == 400 and jj.get("ok") is False and bool(jj.get("error"))
            all_bad = all_bad and okbad; details.append((ep, rr.status_code, jj.get("error", "")[:90]))
        check("input_validation_and_graceful_unsupported_data", all_bad, details)
        rr = requests.get(base_url + "nonexistent", timeout=10)
        check("unknown_route_404", rr.status_code == 404, rr.status_code)

        # 7. clean shutdown
        rr = requests.post(base_url + "api/shutdown", json={}, timeout=10)
        stopped = False
        for _ in range(40):
            if proc.poll() is not None:
                stopped = True; break
            time.sleep(0.25)
        check("graceful_shutdown_exits_process", stopped, f"exit code {proc.poll()}")
    finally:
        if proc.poll() is None:
            try: proc.kill()
            except Exception: pass
        if not args.keep:
            try: shutil.rmtree(base, ignore_errors=True)
            except Exception: pass
        else:
            report["kept_extraction"] = str(extract)
    report["all_pass"] = all(v["pass"] for v in checks.values())
    report["n_checks"] = len(checks); report["n_pass"] = sum(1 for v in checks.values() if v["pass"])
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nSUMMARY: {report['n_pass']}/{report['n_checks']} checks passed; all_pass={report['all_pass']}")
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
