"""Two false-alarm runs on the same scans, scan by scan. From the repo root, with PYTHONPATH set to it:
python results/track_b/c1b_compare.py OLD_DIR NEW_DIR [key_old key_new]   (key: alarm or alarm_strict)"""
import json
import sys
from pathlib import Path

import numpy as np

from copilot.control.false_alarms import ARMS, outcome, paired_diff, sign_p, wilson

old_dir, new_dir = sys.argv[1:3]
ko, kn = sys.argv[3:5] if len(sys.argv) > 4 else ("alarm", "alarm")
load = lambda d: {r["i"]: r for r in map(json.loads, Path(d, "scans.jsonl").read_text("utf-8").splitlines())}
old, new = load(old_dir), load(new_dir)
assert old.keys() == new.keys() and len(old) == 1000, (len(old), len(new))
for i in old:  # same scans and same recordings
    assert all(old[i][k] == new[i][k] for k in ("seed", "class", "onset", "px", "kind"))
    for a in ARMS:
        assert all(old[i]["arms"][a][k] == new[i]["arms"][a][k] for k in ("time_s", "err_nm", "sigma_nm", "noise_seed"))
rng = np.random.default_rng(0)


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k} = {100 * k / n:.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]"


def med(x):
    x = np.asarray(x)
    b = np.median(rng.choice(x, (4000, x.size)), axis=1)
    return f"{np.median(x):.0f} [{np.percentile(b, 2.5):.0f}, {np.percentile(b, 97.5):.0f}]"


def pair(a, b, what):
    n, o = sum(y == what != x for x, y in zip(a, b)), sum(x == what != y for x, y in zip(a, b))
    d, lo, hi = paired_diff(n, o, len(a))
    return f"+{n}/-{o}, {100 * d:+.1f} pts [{100 * lo:+.1f}, {100 * hi:+.1f}], p {sign_p(n, o):.2g}"


clean = [i for i in sorted(old) if old[i]["class"] == 0]
dam = [i for i in sorted(old) if old[i]["class"]]
print(f"same scans and recordings checked; {len(clean)} clean, {len(dam)} damaged; old {Path(old_dir).name} {ko}, new {Path(new_dir).name} {kn}")
for a in ARMS:
    print(f"\n{a}")
    res = {}
    for tag, rows, key in (("old", old, ko), ("new", new, kn)):
        c, d = [outcome(rows[i], a, key) for i in clean], [outcome(rows[i], a, key) for i in dam]
        late = {i: rows[i]["arms"][a][key] - rows[i]["onset"] for i, x in zip(dam, d) if x == "valid"}
        res[tag] = c, d, late
        print(f"  {tag}: false {rate(c.count('alarm'), len(c))} | missed {rate(d.count('missed'), len(d))} | "
              f"too early {rate(d.count('premature'), len(d))} | delay {med(list(late.values()))}")
    (c0, d0, l0), (c1, d1, l1) = res["old"], res["new"]
    both = [l1[i] - l0[i] for i in l0 if i in l1]
    print(f"  false    {pair(c0, c1, 'alarm')}\n  missed   {pair(d0, d1, 'missed')}\n  early    {pair(d0, d1, 'premature')}\n"
          f"  in time  {pair(d0, d1, 'valid')}\n  delay where both in time (n {len(both)}): median change {med(both)}, "
          f"later {sum(x > 0 for x in both)} / earlier {sum(x < 0 for x in both)}, p {sign_p(sum(x > 0 for x in both), sum(x < 0 for x in both)):.2g}")
