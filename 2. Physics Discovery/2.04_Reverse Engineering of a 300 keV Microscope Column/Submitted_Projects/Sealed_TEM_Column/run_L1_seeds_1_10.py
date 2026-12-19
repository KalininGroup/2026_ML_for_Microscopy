"""Batch L1 seeds 1-10: solve + score, append a summary table."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SEEDS = list(range(1, 11))
SUMMARY = ROOT / "L1_seeds_1_10_summary.jsonl"
TABLE = ROOT / "L1_seeds_1_10_table.txt"


def run(cmd: list[str], cwd: Path) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out


def parse_solve_log(text: str) -> dict:
    info = {
        "fallback": "fallback" in text.lower() and "keeping public design" in text.lower(),
        "labels": None,
        "data_cost": None,
        "chi2_nu": None,
        "max_z": None,
        "c_mag": None,
        "usable": None,
        "acq": None,
    }
    for line in text.splitlines():
        if "usable settings:" in line:
            info["usable"] = line.split("usable settings:")[-1].strip()
        if "stage2 summary:" in line:
            # data=35.74 prior=25.67 chi2_nu=0.458 max|z|=1.83 c_mag=-0.02108
            parts = line.split("stage2 summary:")[-1]
            info["stage2"] = parts.strip()
            for tok in parts.replace(",", " ").split():
                if tok.startswith("data="):
                    info["data_cost"] = float(tok.split("=", 1)[1])
                elif tok.startswith("chi2_nu="):
                    info["chi2_nu"] = float(tok.split("=", 1)[1])
                elif tok.startswith("max|z|="):
                    info["max_z"] = float(tok.split("=", 1)[1])
                elif tok.startswith("c_mag="):
                    info["c_mag"] = float(tok.split("=", 1)[1])
        if line.startswith("labels:"):
            info["labels"] = line.split("labels:", 1)[1].strip()
        if "of 3000 full acquisitions" in line:
            # L1_3.json: 0 images, 0.00 of 3000 full acquisitions, ...
            try:
                mid = line.split("of 3000")[0]
                info["acq"] = float(mid.split(",")[-1].strip().split()[0])
            except Exception:
                pass
        if ("fit rejected" in line or "keeping public design" in line
                or "too few usable" in line or "falling back to the public design" in line):
            info["fallback"] = True
        if "-> ACCEPT" in line:
            info["fallback"] = False
        if "-> REJECT" in line:
            info["fallback"] = True
    return info


def parse_score(text: str) -> dict:
    total = acc = inter = None
    for line in text.splitlines():
        if line.startswith("score "):
            # score 0.415  (accuracy 0.380, interval 0.467)
            total = float(line.split()[1])
            if "accuracy" in line:
                acc = float(line.split("accuracy")[1].split(",")[0].strip())
            if "interval" in line:
                inter = float(line.split("interval")[1].rstrip(")").strip())
    return {"total": total, "accuracy": acc, "interval": inter, "raw": text}


def main() -> int:
    rows = []
    SUMMARY.write_text("", encoding="utf-8")
    for seed in SEEDS:
        out_json = ROOT / f"L1_{seed}.json"
        t0 = time.time()
        print(f"\n===== SEED {seed} solve =====", flush=True)
        code, slog = run(
            [
                PY, "-u", str(ROOT / "titan_column_L1" / "solve.py"),
                "--level", "L1", "--seed", str(seed), "--local",
                "--out", str(out_json), "--team", "SahanaDil",
            ],
            ROOT,
        )
        print(slog, flush=True)
        sinfo = parse_solve_log(slog)
        scode, scout = 1, ""
        score = {"total": None, "accuracy": None, "interval": None}
        if code == 0 and out_json.exists():
            print(f"===== SEED {seed} score =====", flush=True)
            scode, scout = run(
                [PY, "-u", "-m", "mlm3.column_oracle.score", str(out_json)],
                ROOT,
            )
            print(scout, flush=True)
            score = parse_score(scout)
        row = {
            "seed": seed,
            "solve_ok": code == 0,
            "score_ok": scode == 0,
            "elapsed_s": round(time.time() - t0, 1),
            **sinfo,
            **{k: score[k] for k in ("total", "accuracy", "interval")},
        }
        rows.append(row)
        with SUMMARY.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"SEED {seed}: total={row.get('total')} acc={row.get('accuracy')} "
            f"int={row.get('interval')} fallback={row.get('fallback')} "
            f"elapsed={row['elapsed_s']}s",
            flush=True,
        )

    # Markdown-ish table
    lines = [
        "seed  total   accuracy  interval  fallback  usable     acq    labels",
        "----  ------  --------  --------  --------  ---------  -----  ------",
    ]
    for r in rows:
        lines.append(
            f"{r['seed']:>4}  "
            f"{(r['total'] if r['total'] is not None else float('nan')):6.3f}  "
            f"{(r['accuracy'] if r['accuracy'] is not None else float('nan')):8.3f}  "
            f"{(r['interval'] if r['interval'] is not None else float('nan')):8.3f}  "
            f"{str(bool(r.get('fallback'))):8}  "
            f"{str(r.get('usable') or '-'):9}  "
            f"{(r.get('acq') if r.get('acq') is not None else float('nan')):5.1f}  "
            f"{r.get('labels') or '-'}"
        )
    ok = [r for r in rows if r.get("total") is not None]
    if ok:
        avg_t = sum(r["total"] for r in ok) / len(ok)
        avg_a = sum(r["accuracy"] for r in ok) / len(ok)
        avg_i = sum(r["interval"] for r in ok) / len(ok)
        n_fb = sum(1 for r in ok if r.get("fallback"))
        lines.append("")
        lines.append(
            f"n={len(ok)}  mean_total={avg_t:.3f}  mean_acc={avg_a:.3f}  "
            f"mean_int={avg_i:.3f}  fallbacks={n_fb}"
        )
    text = "\n".join(lines) + "\n"
    TABLE.write_text(text, encoding="utf-8")
    print("\n===== SUMMARY =====", flush=True)
    print(text, flush=True)
    return 0 if all(r.get("solve_ok") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
