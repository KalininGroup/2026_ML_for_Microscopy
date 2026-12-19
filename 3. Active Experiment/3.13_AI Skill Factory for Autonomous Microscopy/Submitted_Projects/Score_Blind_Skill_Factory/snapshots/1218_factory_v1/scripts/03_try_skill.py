r"""03: LLM が書いたスキル1本を試し、結果を LLM に返す（工場のループの1周）。

例：.\.venv\Scripts\python.exe scripts\03_try_skill.py --task tem_autofocus --skill lab\tem_autofocus\v1.py --slot 1 --seeds 1-3 --note "探索範囲を広げた"
    --promote を付けると、検証用の seed で採点し、今の skills/ の版より良ければ置き換える。

1回ごとに、規則の検査 → 新しいツインの起動 → 採点 → 停止 → 記録、を行う。
記録：results/factory/<タスク>/attempt_NNN/（skill.py, runs.jsonl, summary.json）と results/factory/log.csv
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from factory import guard
from factory.bench import score
from factory.paths import RESULTS, ROOT, SKILLS
from factory.twin import twin

TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
VALIDATION = list(range(501, 513))   # 採用の判定用
SEED_LIMIT = 1000                    # 1000 以上は最終確認用。ループの中では使わせない
LIMIT_S = 400                        # seed 1つあたりの上限時間

sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # µ などで表示が落ちないように
ap = argparse.ArgumentParser(description="スキルを試して結果を返す")
ap.add_argument("--task", required=True, choices=TASKS)
ap.add_argument("--skill", required=True, type=Path)
ap.add_argument("--slot", type=int, required=True, help="ツインの番号（並列に使うとき、重ならないようにする）")
ap.add_argument("--seeds", default="1-3", help="例：1-3 または 4,7,9（1〜499）")
ap.add_argument("--note", required=True, help="何を変えたか、なぜか（工場の記録に残る）")
ap.add_argument("--promote", action="store_true")
ap.add_argument("--after", nargs="*", default=[], choices=TASKS,
                help="先にこのタスクの準備と採用版のスキルを動かしてから採点する。公式の採点は全タスクを続けて動かすので、その再現")
a = ap.parse_args()

if a.promote:
    seeds = VALIDATION
else:
    seeds = []
    for part in a.seeds.split(","):
        lo, _, hi = part.partition("-")
        seeds += range(int(lo), int(hi or lo) + 1)
    if min(seeds) < 1 or max(seeds) >= VALIDATION[0]:
        sys.exit("--seeds には 1〜499 を使う（501 以降は検証用と最終確認用）")

home = RESULTS / "factory" / a.task
home.mkdir(parents=True, exist_ok=True)
num = 1 + max([int(p.name[8:]) for p in home.glob("attempt_*")], default=0)
d = home / f"attempt_{num:03d}"
d.mkdir()
shutil.copy2(a.skill, d / "skill.py")
start = datetime.now()

bad = guard.check((d / "skill.py").read_text(encoding="utf-8"))
runs, crash = [], None
if bad:
    print("規則違反のため実行しない:", *bad, sep="\n  ")
else:
    out = d / "runs.jsonl"
    with twin(slot=a.slot) as port:
        try:
            p = subprocess.run([sys.executable, "-W", "ignore", "-m", "factory.bench", str(d / "skill.py"), a.task,
                                str(port), ",".join(map(str, seeds)), str(out), ",".join(a.after)], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=LIMIT_S * len(seeds))
            crash = p.stderr[-2000:] if p.returncode else None
        except subprocess.TimeoutExpired:
            crash = f"時間切れ（{LIMIT_S} 秒 × {len(seeds)} seed）"
    if out.exists():
        runs = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    done = {r["seed"] for r in runs}
    runs += [dict(seed=s, ok=False, seconds=float(LIMIT_S), check={}, error="未実行または時間切れ") for s in seeds if s not in done]

s = score(runs)
keys = ("defocus_nm", "eucentricZ_um", "c2Aperture")
for r in runs:
    state = " ".join(f"{k}: {r['before'].get(k)} → {r['after'].get(k)}" for k in keys if "before" in r)
    print(f"seed {r['seed']}  {'合格' if r['ok'] else '不合格'}  {r['seconds']:.1f}s  {json.dumps(r['check'], ensure_ascii=False)}\n   {state}")
    if r.get("error"):
        print("   エラー:", r["error"])
    if r.get("returned") and not r["ok"]:
        print("   戻り値:", json.dumps(r["returned"], ensure_ascii=False)[:800])
    if r.get("log"):
        print("   スキルの出力:", r["log"][-1200:])
if crash:
    print("採点プロセスの異常:", crash)

promoted = False
if a.promote and not bad:
    best_f = home / "best.json"
    best = json.loads(best_f.read_text(encoding="utf-8")) if best_f.exists() else {"score": 0.0}
    promoted = s["score"] > best["score"] and not a.after    # 続けて動かす条件は best.json と比べられないので、記録だけする
    print(f"検証: {s['score']:.3f}（今の採用版 {best['score']:.3f}）→ {'採用' if promoted else '見送り'}")
    if promoted:
        shutil.copy2(d / "skill.py", SKILLS / f"{a.task}.py")
        best_f.write_text(json.dumps({**s, "attempt": num}, indent=1), encoding="utf-8")

wall = (datetime.now() - start).total_seconds()
info = dict(attempt=num, task=a.task, kind="検証" if a.promote else "試行", after=a.after,
            note=(f"[{'→'.join(a.after)} の後] " if a.after else "") + a.note, seeds=seeds, **s,
            violations=bad, crash=crash, promoted=promoted, wall_seconds=round(wall), time=f"{start:%Y-%m-%d %H:%M:%S}")
(d / "summary.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
log = RESULTS / "factory" / "log.csv"
new = not log.exists()
with open(log, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as fh:
    w = csv.writer(fh)
    if new:
        w.writerow(["time", "task", "attempt", "kind", "n_seeds", "success_rate", "mean_seconds", "score", "promoted", "wall_seconds", "note"])
    w.writerow([info["time"], a.task, num, info["kind"], len(seeds), round(s["success_rate"], 3), s["mean_seconds"],
                round(s["score"], 4), promoted, round(wall), info["note"]])
print(f"試行 {num}: 成功率 {s['success_rate']:.2f}  平均 {s['mean_seconds']} 秒  点数 {s['score']:.3f}   記録 {d}")
