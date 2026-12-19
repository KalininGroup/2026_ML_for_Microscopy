"""Capture real screenshots of the running METRIX Workbench with headless Chrome/Edge.

Usage:
    C:\\Python314\\python.exe workbench\\scripts\\capture_screenshots.py [--base-url http://127.0.0.1:8765]

The server must already be running (workbench/serve.py).  Each screenshot drives the real
application through URL state (roi / replay steps / evaluation mode / tab); nothing is
mocked or post-edited.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORKBENCH_DIR = Path(__file__).resolve().parents[1]
SHOTS_DIR = WORKBENCH_DIR / "docs" / "screenshots"
BROWSER_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

# (filename, query, viewport width, viewport height, note)
SHOTS = [
    ("01_overview_accepted_AsCast_Detail_Vilella.png", "roi=AsCast_Detail_Vilella&replay=full&tab=workbench", 1720, 2300,
     "Accepted at Stage 1: BSE-low + SE-low, D_low=0.5136 <= 0.70, fused 45.53 %, reliability indicators, trace, export."),
    ("02_ready_before_replay_AsCast_Detail_Vilella.png", "roi=AsCast_Detail_Vilella&replay=ready&tab=workbench", 1720, 1080,
     "Ready state after Reset: nothing acquired; Step button starts with BSE-low."),
    ("03_request_bse_high_AsCast_Detail_Nital.png", "roi=AsCast_Detail_Nital&replay=1&tab=workbench", 1720, 1120,
     "After BSE-low + SE-low: D_low=0.9249 > T=0.70 -> REQUEST BSE-high; Stage-1 candidate withheld."),
    ("04_abstention_AsCast_Detail_Nital.png", "roi=AsCast_Detail_Nital&replay=full&tab=workbench", 1720, 2000,
     "After BSE-high: D_high=0.9241 > T -> ABSTAIN; no accepted measurement; withheld candidates; 3-step trace; cost 11,114,905.6."),
    ("05_evaluation_mode_wrong_accept_Q980_9h_AC_Detail_Vilella.png", "roi=Q980_9h_AC_Detail_Vilella&replay=full&eval=1&tab=workbench", 1720, 2900,
     "Evaluation mode ON (retrospective): accepted 40.18 % is a WRONG ACCEPT; reference 19.32 %, |error| 20.86 pp > 5 pp; counterfactuals below."),
    ("06_evaluation_mode_abstention_AsCast_Detail_Nital.png", "roi=AsCast_Detail_Nital&replay=full&eval=1&tab=workbench", 1720, 2900,
     "Evaluation mode ON for the abstained ROI: withheld candidate 21.50 % vs reference 62.05 % (|error| 40.55 pp) is counterfactual only."),
    ("07_benchmark_policies.png", "roi=AsCast_Detail_Vilella&replay=full&tab=benchmark", 1720, 1420,
     "Benchmark top: outer-test exposure + unequal-coverage disclosures, KPI cards, policy comparison table."),
    ("11_benchmark_full.png", "roi=AsCast_Detail_Vilella&replay=full&tab=benchmark", 1720, 3980,
     "Benchmark full page: tables, 3 functional SVG charts, per-specimen/threshold/budget tables, per-ROI rows, cross-checks, frozen file links. Sections 08/09/10/14 are pixel-exact crops of this capture."),
    ("12_dataset_rois.png", "tab=dataset&roi=AsCast_Detail_Vilella", 1720, 1150,
     "Dataset & ROI browser: 3 specimens x 4 ROIs, folds, offsets, dwell/file ids, cost proxies."),
    ("13_methods_disclosures.png", "tab=about&roi=AsCast_Detail_Vilella", 1720, 1250,
     "Methods, scientific engine version, units, observation vs evaluation isolation, limitations and supplementary status."),
]


def find_browser() -> str:
    for path in BROWSER_CANDIDATES:
        if Path(path).exists():
            return path
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return found
    raise SystemExit("No Chrome/Edge executable found for headless screenshots.")


def capture(browser: str, base_url: str, name: str, query: str, width: int, height: int, budget_ms: int, attempt: int = 0) -> tuple[Path, float]:
    import uuid

    out = SHOTS_DIR / name
    if out.exists():
        out.unlink()
    profile = Path(tempfile.gettempdir()) / "opencode" / ("metrix-shot-" + uuid.uuid4().hex[:10])
    profile.mkdir(parents=True, exist_ok=True)
    url = f"{base_url.rstrip('/')}/?{query}"
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
        "--disable-background-networking",
        "--disable-sync",
        "--metrics-recording-only",
        f"--user-data-dir={profile}",
        f"--window-size={width},{height}",
        f"--virtual-time-budget={budget_ms}",
        f"--screenshot={out}",
        url,
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=100)
    except subprocess.TimeoutExpired:
        if attempt < 1:
            return capture(browser, base_url, name, query, width, height, budget_ms, attempt + 1)
        raise RuntimeError(f"Screenshot timed out twice for {name}")
    elapsed = time.time() - t0
    if not out.exists() or out.stat().st_size < 20_000:
        if attempt < 1:
            return capture(browser, base_url, name, query, width, height, budget_ms, attempt + 1)
        raise RuntimeError(f"Screenshot failed for {name}: rc={proc.returncode}\nSTDOUT:{proc.stdout[-500:]}\nSTDERR:{proc.stderr[-800:]}")
    return out, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8765")
    parser.add_argument("--only", default="", help="Comma-separated filename substrings to capture")
    parser.add_argument("--budget-ms", type=int, default=12000)
    args = parser.parse_args()
    SHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    print(f"browser: {browser}")
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    failed = 0
    for name, query, width, height, note in SHOTS:
        if only and not any(o in name for o in only):
            continue
        try:
            out, elapsed = capture(browser, args.base_url, name, query, width, height, args.budget_ms)
            print(f"[ok] {name}  {width}x{height}  {out.stat().st_size:,} bytes  {elapsed:.1f}s  — {note}")
        except Exception as exc:  # report and continue
            failed += 1
            print(f"[FAIL] {name}: {exc}")
    if not only and failed == 0:
        crop_script = WORKBENCH_DIR / "scripts" / "crop_benchmark_sections.py"
        subprocess.run([sys.executable, str(crop_script)], check=False)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
