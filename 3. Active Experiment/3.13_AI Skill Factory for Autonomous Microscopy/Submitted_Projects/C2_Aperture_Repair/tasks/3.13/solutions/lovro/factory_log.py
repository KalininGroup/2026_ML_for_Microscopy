"""Summarise the factory's development runs (logs/<task>.log, one JSON line per seeded run of a skill version)."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
rows = []
for f in sorted((HERE / "logs").glob("*.log")):
    runs = [json.loads(l) for l in f.read_text().splitlines() if l.startswith("{")]
    runs = [r for r in runs if "ok" in r]
    if not runs:
        continue
    ok = sum(r["ok"] for r in runs); t = sum(r["seconds"] for r in runs)
    fails = [r for r in runs if not r["ok"]]
    rows.append((f.stem, len(runs), ok, t, sum(1 for r in runs if r.get("err")), [r["seed"] for r in fails][-8:]))
lines = ["| task | dev runs | passed | twin time (min) | crashes | last failing seeds |", "|---|---|---|---|---|---|"]
for name, n, ok, t, crashes, fs in rows:
    lines.append(f"| {name} | {n} | {ok} | {t / 60:.1f} | {crashes} | {fs} |")
text = "# Development runs (all skill versions, logs/<task>.log)\n\n" + "\n".join(lines) + "\n"
(HERE / "logs" / "SUMMARY.md").write_text(text)
print(text)
