"""Environment A (development launcher) vs Environment B (portable frozen runtime) execution benchmark.

Runs all three modules with the corresponding authorized challenge inputs:
- SIMULATE: synthetic nominal programme (official synthetic input; Challenge 2.10)
- ASSESS: actual Challenge 1.12 NHF file Albert_A_1.nhf (22.6 MB, uploaded through local HTTP)
- RECONSTRUCT: actual Challenge 1.14 NHF file F01 (54.9 MB, uploaded through local HTTP)
Three sequential runs per module per environment where practical; records timings, CPU, peak RAM,
numeric outputs, export validation and saves exported artifacts + raw logs.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import psutil
import requests

HERE = Path(__file__).resolve().parent
TRIAD = HERE.parent
WORKSPACE = TRIAD.parent
DELIV = WORKSPACE / "deliverables"
LOGS = DELIV / "TRIAD-TEST-LOGS"; LOGS.mkdir(parents=True, exist_ok=True)
EXPORTS = DELIV / "TRIAD-EXPORTED-RESULTS"; EXPORTS.mkdir(parents=True, exist_ok=True)
ZIP_PATH = DELIV / "AFM-TRIAD" / "Portable-Release" / "AFM-TRIAD-Windows-x64-Portable.zip"
NHF_112 = WORKSPACE / "datasets" / "1.12" / "Albert_A_1.nhf"
NHF_114 = WORKSPACE / "datasets" / "1.14" / "2026-10-13_11-47-28_WMNMA_WM0.8PTD_SBS-PS_SP0.06.nhf"
PY = Path(sys.executable)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tree_stats(proc: subprocess.Popen):
    try:
        p = psutil.Process(proc.pid)
        children = p.children(recursive=True)
        procs = [p] + children
        cpu = 0.0; rss = 0
        for q in procs:
            try:
                ct = q.cpu_times(); cpu += ct.user + ct.system
                rss += q.memory_info().rss
            except Exception:
                pass
        return cpu, rss
    except Exception:
        return 0.0, 0


class Monitor(threading.Thread):
    def __init__(self, proc, interval=0.1):
        super().__init__(daemon=True); self.proc = proc; self.interval = interval
        self.stop_evt = threading.Event(); self.samples = []
    def run(self):
        while not self.stop_evt.is_set():
            self.samples.append(tree_stats(self.proc)); time.sleep(self.interval)
    def stop(self):
        self.stop_evt.set(); self.join(timeout=2)


def launch_env_a(ready_file: Path):
    env = dict(os.environ)
    cmd = [str(PY), str(TRIAD / "launcher.py"), "--no-browser", "--ready-file", str(ready_file)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(TRIAD), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return proc, t0, {"command": " ".join(cmd), "interpreter": str(PY), "env_mode": "normal environment (Python 3.11 venv)"}


def launch_env_b(extract_root: Path, ready_file: Path):
    if extract_root.exists():
        shutil.rmtree(extract_root, ignore_errors=True)
    extract_root.mkdir(parents=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(extract_root)
    exe = extract_root / "AFM-TRIAD.exe"
    env = {"SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"), "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
           "TEMP": str(ready_file.parent), "TMP": str(ready_file.parent),
           "USERPROFILE": os.environ.get("USERPROFILE", str(Path.home())),
           "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""), "APPDATA": os.environ.get("APPDATA", ""),
           "PATH": r"C:\Windows\System32;C:\Windows", "NUMBER_OF_PROCESSORS": os.environ.get("NUMBER_OF_PROCESSORS", "4")}
    cmd = [str(exe), "--no-browser", "--ready-file", str(ready_file)]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=str(ready_file.parent), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return proc, t0, {"command": " ".join(cmd), "interpreter": str(exe), "env_mode": "restricted PATH (System32;Windows), no Python env variables, extracted fresh to path with spaces"}


def wait_ready(proc, ready_file: Path, ready_timeout=120):
    for _ in range(int(ready_timeout / 0.25)):
        if ready_file.exists():
            try:
                info = json.loads(ready_file.read_text(encoding="utf-8"))
                # ensure health responds
                rr = requests.get(info["url"] + "api/health", timeout=5)
                if rr.status_code == 200:
                    return info
            except Exception:
                pass
        if proc.poll() is not None:
            err = ""
            try: err = (proc.stderr.read() or b"").decode("utf-8", "replace")[-1000:]
            except Exception: pass
            raise RuntimeError(f"process exited during startup: {err}")
        time.sleep(0.25)
    raise TimeoutError("application did not become ready in time")


def rss_loaded_modules(proc):
    try:
        p = psutil.Process(proc.pid)
        out = []
        for m in p.memory_maps(grouped=False):
            path = getattr(m, "path", "")
            if path:
                out.append(path)
        return sorted(set(out))
    except Exception as exc:
        return [f"memory_maps unavailable: {exc!r}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out-dir", default=str(DELIV))
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    # system info
    wv = platform.win32_ver()
    cpuinfo = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "")
    vm = psutil.virtual_memory()
    info = {"generated_utc": datetime.now(timezone.utc).isoformat(), "generated_ict": datetime.now(timezone.utc).astimezone().astimezone().isoformat(),
            "windows": {"platform": platform.platform(), "win32_ver": list(wv), "release": platform.release()},
            "hardware": {"processor": cpuinfo, "logical_cpus": os.cpu_count(), "ram_total_gb": round(vm.total / 1e9, 2)},
            "python_venv": {"path": str(PY), "version": sys.version}, "node_version": None,
            "app_version": "1.0.0", "portable_zip": {"path": str(ZIP_PATH), "bytes": ZIP_PATH.stat().st_size, "sha256": sha256_bytes(ZIP_PATH.read_bytes())}}
    try:
        info["node_version"] = subprocess.check_output(["node", "--version"], text=True, timeout=10).strip()
    except Exception:
        info["node_version"] = "not found / not required"
    (LOGS / "environment_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    b64_112 = base64.b64encode(NHF_112.read_bytes()).decode("ascii")
    b64_114 = base64.b64encode(NHF_114.read_bytes()).decode("ascii")
    modules = {
        "SIMULATE": {"path": "/api/simulate", "payload": {"programme": "nominal"},
                     "input": "Synthetic nominal temperature programme (official synthetic input; 160×160 preview scan)",
                     "dataset": "synthetic — no dataset file (Challenge 2.10 permits generated inputs)"},
        "ASSESS": {"path": "/api/assess", "payload": {"source": "nhf_upload", "filename": NHF_112.name, "file_base64": b64_112},
                   "input": f"{NHF_112.name} ({NHF_112.stat().st_size} bytes) uploaded as base64 JSON; Forward/Backward Topography",
                   "dataset": "Challenge 1.12 official Roughness silicon NHF (40-file dataset; 1 file loaded)"},
        "RECONSTRUCT": {"path": "/api/reconstruct", "payload": {"source": "nhf_upload", "filename": NHF_114.name, "file_base64": b64_114, "fraction": 0.1, "mask": "uniform", "method": "pca", "curve_index": 0},
                        "input": f"{NHF_114.name} ({NHF_114.stat().st_size} bytes) uploaded as base64 JSON; Forward scan, 10% uniform samples, PCA, held-out index 0",
                        "dataset": "Challenge 1.14 official Polymer WMNMA NHF (9-file dataset; 1 file loaded)"},
    }
    # independent dataset-load reference timings in this process (same libraries)
    load_ref = {}
    try:
        sys.path.insert(0, str(WORKSPACE / "shared-tools" / "afm_nhf_io"))
        from afm_nhf_io import load_image, open_nma
        t = time.time(); img = load_image(NHF_112); load_ref["ASSESS"] = {"seconds": round(time.time() - t, 3), "detail": f"load_image -> {img.shape} Forward/Backward in m"}
        t = time.time()
        with open_nma(NHF_114) as f:
            chunks = [f.block(int(i), int(i) + 128, "Forward")["force"] for i in range(0, 2048, 128)]
        load_ref["RECONSTRUCT"] = {"seconds": round(time.time() - t, 3), "detail": "open_nma + 2,048 Forward training curves in blocks"}
        load_ref["SIMULATE"] = {"seconds": 0.0, "detail": "no external dataset; synthetic inputs generated in memory"}
    except Exception as exc:
        load_ref["error"] = repr(exc)

    # standalone expected references (Challenge 1.12 engine directly on Albert_A_1)
    ref_assess = {}
    try:
        sys.path.insert(0, str(WORKSPACE / "challenge-1.12" / "src"))
        from afm_quality import assess_image, assess_pair
        t = time.time(); rr = assess_image(str(NHF_112), calibration=json.loads((WORKSPACE / "challenge-1.12" / "configs" / "calibration.json").read_text()), scoring_path=WORKSPACE / "challenge-1.12" / "configs" / "scoring.json")
        ref_assess = {"standalone_score": float(rr["score"]), "subscores": {k: float(v) for k, v in rr["subscores"].items()}, "runtime_sec": round(time.time() - t, 2)}
    except Exception as exc:
        ref_assess = {"error": repr(exc)}
    ref_sim = {"peak_abs_dx_um": 0.2140126159237477, "peak_abs_dz_nm": 166.991937647326, "dx_change_during_hold_um": 0.06739532034378645, "dz_change_during_hold_nm": 56.812440015938904}
    ref_note = {"SIMULATE": "Standalone Challenge 2.10 nominal results (frozen run_key_results/validation_summary): peak |dx| 0.2140126 µm, peak |dz| 166.9919 nm, hold Δz 56.8124 nm.",
                "ASSESS": f"Standalone afm_quality.assess_image({NHF_112.name}) score = {ref_assess.get('standalone_score')} (same calibration/scoring files copied into the bundle).",
                "RECONSTRUCT": "Interactive uploaded-NHF mode is a declared demonstration procedure (2,048 training curves sampled in 128-curve blocks from the Forward scan; test curves from a later region), not the full grouped study. Cross-environment A/B values must match; full-study baseline is 73,728 held-out curves per condition in challenge-1.14."}
    results = {"environment_info": info, "dataset_load_reference": load_ref, "standalone_references": {"assess": ref_assess, "simulate": ref_sim, "reconstruct": ref_note}, "environments": {}}
    csv_rows = []
    val_rows = []

    for env_name in ["A", "B"]:
        base = Path(tempfile.mkdtemp(prefix=f"TRIAD ENV {env_name} ", dir=r"C:\Users\worap\AppData\Local\Temp\opencode"))
        ready = base / "ready.json"
        extract_root = base / "Portable App Extracted (path with spaces)"
        if env_name == "B":
            proc, t0, launch_info = launch_env_b(extract_root, ready)
        else:
            proc, t0, launch_info = launch_env_a(ready)
        try:
            info_ready = wait_ready(proc, ready)
            launch_sec = round(time.time() - t0, 2)
            base_url = info_ready["url"]
            mods_loaded = rss_loaded_modules(proc)
            results["environments"][env_name] = {"launch": {**launch_info, "seconds": launch_sec, "ready_url": base_url, "pid": proc.pid,
                                                               "loaded_modules_sample": mods_loaded[:40], "loaded_module_count": len(mods_loaded)}, "modules": {}}
            for mod, cfg in modules.items():
                runs = []
                for rep in range(args.repeats):
                    mon = Monitor(proc, interval=0.1); mon.start()
                    t = time.time()
                    try:
                        r = requests.post(base_url + cfg["path"], json=cfg["payload"], timeout=300)
                        elapsed = round(time.time() - t, 3)
                        j = r.json()
                    except Exception as exc:
                        j = {"ok": False, "error": repr(exc)}; elapsed = round(time.time() - t, 3)
                    mon.stop()
                    samples = mon.samples
                    cpus = [s[0] for s in samples]; rsss = [s[1] for s in samples]
                    cpu_sec = (max(cpus) - min(cpus)) if cpus else 0.0
                    cpu_pct = round(100.0 * cpu_sec / max(elapsed * os.cpu_count(), 1e-9), 1)
                    peak_rss = round(max(rsss) / 1e6, 1) if rsss else 0.0
                    rec = {"environment": env_name, "module": mod, "run": rep + 1, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                           "http_status": getattr(r, "status_code", None), "ok": bool(j.get("ok")), "error": j.get("error"),
                           "end_to_end_api_sec": elapsed, "engine_reported_runtime_sec": (j.get("summary") or {}).get("runtime_sec") if isinstance(j.get("summary"), dict) else None,
                           "cpu_percent_of_all_logical_cores": cpu_pct, "peak_rss_tree_mb": peak_rss, "n_monitor_samples": len(samples)}
                    # export validation + save run1 artifacts
                    export_info = {}
                    if j.get("ok"):
                        report_html = j.get("report_html", "")
                        export_info["report_chars"] = len(report_html)
                        export_info["report_has_title"] = ("AFM TRIAD" in report_html)
                        try:
                            zb = zipfile.ZipFile(io.BytesIO(base64.b64decode(j["export_zip_b64"])))
                            names = zb.namelist()
                            export_info["zip_valid"] = True; export_info["zip_entries"] = names
                            t_ex = time.time()
                            if rep == 0:
                                outdir = EXPORTS / f"env{env_name}" / mod; outdir.mkdir(parents=True, exist_ok=True)
                                for n in names:
                                    (outdir / n).write_bytes(zb.read(n))
                                (outdir / (j.get("report_filename") or "scientific_report.html")).write_text(report_html, encoding="utf-8")
                                # save figures as PNG for evidence
                                for fk, fv in (j.get("figures") or {}).items():
                                    if isinstance(fv, str) and fv.startswith("data:image/png;base64,"):
                                        (outdir / f"{mod}_{fk}.png").write_bytes(base64.b64decode(fv.split(",", 1)[1]))
                            export_info["export_validation_sec"] = round(time.time() - t_ex, 4)
                        except Exception as exc:
                            export_info["zip_valid"] = False; export_info["zip_error"] = repr(exc)
                        # numeric summary
                        if mod == "SIMULATE": export_info["numbers"] = {k: j["summary"].get(k) for k in ["peak_abs_dx_um", "peak_abs_dy_um", "peak_abs_dz_nm", "dx_change_during_hold_um", "dz_change_during_hold_nm", "image_rmse_nm"]}
                        elif mod == "ASSESS": export_info["numbers"] = {"score": j["summary"].get("score"), "subscores": j["summary"].get("subscores"), "warnings": j["summary"].get("warnings")}
                        elif mod == "RECONSTRUCT": export_info["numbers"] = {**j.get("selected_curve", {}), "k_retained": (j.get("selected") or {}).get("k_retained"), "pca_rank": (j.get("selected") or {}).get("pca_rank"), "pca_ridge": (j.get("selected") or {}).get("pca_ridge")}
                    rec["export"] = export_info
                    runs.append(rec)
                    csv_rows.append({"timestamp_utc": rec["timestamp_utc"], "environment": f"Environment {env_name}", "module": mod, "run": rep + 1, "http_status": rec["http_status"], "ok": rec["ok"], "error": rec["error"] or "",
                                     "end_to_end_api_sec": rec["end_to_end_api_sec"], "engine_reported_runtime_sec": rec["engine_reported_runtime_sec"], "dataset_loading_reference_sec": load_ref.get(mod, {}).get("seconds"),
                                     "cpu_percent_of_all_logical_cores": rec["cpu_percent_of_all_logical_cores"], "peak_rss_tree_mb": rec["peak_rss_mb"] if "peak_rss_mb" in rec else rec["peak_rss_tree_mb"], "export_valid": export_info.get("zip_valid"), "report_chars": export_info.get("report_chars")})
                    print(f"ENV {env_name} {mod} run {rep+1}: ok={rec['ok']} api={elapsed}s engine={rec['engine_reported_runtime_sec']} cpu={cpu_pct}% peakRSS={peak_rss}MB", flush=True)
                results["environments"][env_name]["modules"][mod] = runs
            # shutdown cleanly
            try: requests.post(base_url + "api/shutdown", json={}, timeout=10)
            except Exception: pass
            for _ in range(60):
                if proc.poll() is not None: break
                time.sleep(0.25)
            results["environments"][env_name]["shutdown_exit_code"] = proc.poll()
        finally:
            if proc.poll() is None:
                try: proc.kill()
                except Exception: pass
            if env_name == "A":
                try: shutil.rmtree(base, ignore_errors=True)
                except Exception: pass
            else:
                results["environments"][env_name]["extracted_dir"] = str(extract_root)

    # ---------------- consistency verification A vs B ----------------
    def get_num(env, mod):
        return results["environments"][env]["modules"][mod][0]["export"].get("numbers", {})
    consistency = {}
    nA_sim, nB_sim = get_num("A", "SIMULATE"), get_num("B", "SIMULATE")
    consistency["SIMULATE"] = {"A_vs_B_equal": nA_sim == nB_sim, "A": nA_sim, "B": nB_sim,
                                "matches_standalone_peak_dx": abs(nA_sim.get("peak_abs_dx_um", -1) - ref_sim["peak_abs_dx_um"]) < 1e-9,
                                "matches_standalone_peak_dz": abs(nA_sim.get("peak_abs_dz_nm", -1) - ref_sim["peak_abs_dz_nm"]) < 1e-9,
                                "matches_standalone_hold_dz": abs(nA_sim.get("dz_change_during_hold_nm", -1) - ref_sim["dz_change_during_hold_nm"]) < 1e-9}
    nA_ass, nB_ass = get_num("A", "ASSESS"), get_num("B", "ASSESS")
    ref_score = ref_assess.get("standalone_score")
    consistency["ASSESS"] = {"A_vs_B_equal": nA_ass == nB_ass, "A": nA_ass, "B": nB_ass, "standalone_score": ref_score,
                             "A_matches_standalone_within_0.01": (abs(nA_ass.get("score", -999) - ref_score) < 0.011) if ref_score is not None else None,
                             "B_matches_standalone_within_0.01": (abs(nB_ass.get("score", -999) - ref_score) < 0.011) if ref_score is not None else None}
    nA_rec, nB_rec = get_num("A", "RECONSTRUCT"), get_num("B", "RECONSTRUCT")
    consistency["RECONSTRUCT"] = {"A_vs_B_equal": nA_rec == nB_rec, "A": nA_rec, "B": nB_rec,
                                   "note": ref_note["RECONSTRUCT"]}
    results["consistency"] = consistency

    # summary per environment/module using medians
    summary_rows = []
    for env_name in ["A", "B"]:
        for mod in modules:
            runs = results["environments"][env_name]["modules"][mod]
            ok_runs = [r for r in runs if r["ok"]]
            vals = lambda k: [r[k] for r in ok_runs if r.get(k) is not None]
            summary_rows.append({
                "environment": f"Environment {env_name}", "module": mod, "n_runs": len(runs), "n_ok": len(ok_runs),
                "launch_seconds": results["environments"][env_name]["launch"]["seconds"],
                "dataset_load_reference_seconds": load_ref.get(mod, {}).get("seconds"),
                "end_to_end_api_median_sec": statistics.median(vals("end_to_end_api_sec")) if vals("end_to_end_api_sec") else "",
                "engine_runtime_median_sec": statistics.median(vals("engine_reported_runtime_sec")) if vals("engine_reported_runtime_sec") else "",
                "cpu_percent_median": statistics.median(vals("cpu_percent_of_all_logical_cores")) if vals("cpu_percent_of_all_logical_cores") else "",
                "peak_rss_mb_median": statistics.median(vals("peak_rss_tree_mb")) if vals("peak_rss_tree_mb") else "",
                "export_valid_run1": runs[0]["export"].get("zip_valid"),
                "report_chars_run1": runs[0]["export"].get("report_chars"),
                "export_validation_sec_run1": runs[0]["export"].get("export_validation_sec"),
                "runtime_executable": results["environments"][env_name]["launch"]["interpreter"],
            })
    (out_dir / "environment_benchmark_raw.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    with open(out_dir / "TRIAD-ENVIRONMENT-COMPARISON-RAW.csv", "w", newline="", encoding="utf-8-sig") as f:
        if csv_rows:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys())); w.writeheader(); w.writerows(csv_rows)
    with open(out_dir / "TRIAD-ENVIRONMENT-SUMMARY.csv", "w", newline="", encoding="utf-8-sig") as f:
        if summary_rows:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys())); w.writeheader(); w.writerows(summary_rows)
    print("\nCONSISTENCY:", json.dumps(consistency, indent=1)[:1800])
    print("saved", out_dir / "environment_benchmark_raw.json")


if __name__ == "__main__":
    main()
