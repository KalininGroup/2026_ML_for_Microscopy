"""Re-score only the methods whose teammate code changed since the pinned commit.

    python rescore_changed.py --dry-run            fetch, list what changed and which methods it touches; change nothing
    python rescore_changed.py                      re-export changed code, re-run those methods on the 2,000-start sample
                                                   (simulated-edge and recorded-only rules) and the 200-run timing, rebuild
                                                   reports/, print old against new
    python rescore_changed.py --method v4          only this method (and its variants), even if nothing changed
    python rescore_changed.py --pin                after a good run, move the pins in setup_code.py to the new commits
    python rescore_changed.py --retrain            allow retraining v4's held-out models when its code changed (about 25
                                                   minutes per rule, all 7 days in parallel)

Read-only towards the teammates' branches: it runs `git fetch` and `git archive`, never push, commit or checkout.
Old vendor code and old sample results are moved to dated folders under vendor/_old/ and reports/data/sample/_old/, so
any step can be undone by moving them back.
"""
import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

from setup_code import CODE, HERE, VENDOR

# What each adapter in methods.py actually reads from the teammates' code, by vendor folder. A change to any of these
# paths re-runs the listed methods. Paths are inside the branch.
USES = {
    "koandgo_untrained-search": [
        (["imports:untrained_search/code/combined.py"], ["bayes_fair", "bayes_nb", "bayes_ro", "bayes_nb_ro"]),  # combined.Play
        (["bayes_search/search.py", "bayes_search/tables"],                                          # maps search, and the
         ["bayes80_fair", "bayes80_ro", "bayes_fair", "bayes_nb", "bayes_ro", "bayes_nb_ro"]),       # lmin scores it holds
        (["bayes_search/results/per_start.csv"], ["rl_heldout"]),                                    # report only
    ],
    "koandgo_full-workspace": [
        (["workspace/local/ms_search.py", "workspace/local/ms_signals.py", "workspace/local/ms_finish.py", "workspace/local/ms_round2.py",
          "workspace/local/ms_scores.py", "workspace/outputs/baselines/bank"], ["kms", "kms_nb", "kms_ro", "kms_nb_ro"]),
    ],
    "jmgerac_night-survey": [
        (["tables"], ["kms", "kms_nb", "kms_ro", "kms_nb_ro"]),                  # the trained search reads v4's feature tables
        (["env.py", "feat.py", "configs", "tables", "v3_clean", "v4", "v4_reorder", "finish/fc02_skip.py"],
         ["v4", "v4_ro", "v4_all40"]),
        (["night2/out/j2/final_model"], ["v4_all40"]),
    ],
}
TIMED = {"kms", "bayes_fair", "bayes80_fair", "v4", "rl", "dfd2", "dfd2_notie", "dfd"}       # timing.py's methods
NEEDS_TRAINING = {"v4", "v4_ro"}
PY = sys.executable


def git(*a, check=True):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=check).stdout.strip()


def repo():
    r = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r.returncode == 0:
        return Path(r.stdout.strip())
    alt = HERE.parent / "afas_playground_repo"                 # this machine: the playground folder is not itself a clone
    if (alt / ".git").exists():
        return alt
    sys.exit("No git clone of sem-afas-workbench found. Run this from inside one.")


def closure(start, commits):
    """start and every file in its folder that it imports, directly or not, at any of these commits."""
    import ast
    folder, seen, todo = start.rsplit("/", 1)[0], set(), [start]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for c in commits:
            src = subprocess.run(["git", "-C", str(REPO), "show", f"{c}:{f}"], capture_output=True, text=True).stdout
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                names = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and n.module else []
                for name in names:
                    g = f"{folder}/{name.split('.')[0]}.py"
                    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{c}:{g}"], capture_output=True).returncode == 0:
                        todo.append(g)
    return sorted(seen)


def changes():
    """{vendor folder: (branch, pin, head, changed paths, methods touched, other changed files)}"""
    out = {}
    for name, (branch, pin, paths) in CODE.items():
        git("fetch", "-q", "origin", branch)
        head = git("rev-parse", f"origin/{branch}")
        files = git("diff", "--name-only", pin, head).splitlines() if head != pin else []
        used, methods = [], []
        for prefixes, ms in USES.get(name, []):
            prefixes = [q for p in prefixes for q in (closure(p[8:], [pin, head]) if p.startswith("imports:") else [p])]
            hit = [f for f in files if any(f == p or f.startswith(p.rstrip("/") + "/") for p in prefixes)]
            if hit:
                used += hit
                methods += [m for m in ms if m not in methods]
        out[name] = (branch, pin, head, sorted(set(used)), methods, sorted(set(files) - set(used)))
    return out


def export(name, branch, commit, paths, stamp, keep_models):
    """Replace vendor/<name> with the code at commit. The old folder moves to vendor/_old/."""
    tar = subprocess.run(["git", "-C", str(REPO), "archive", commit, *paths], capture_output=True, check=True).stdout
    new = VENDOR / f"{name}.part"
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(new, filter="data")
    old = VENDOR / name
    if old.exists():
        for d in keep_models:                                  # trained models that stay valid
            if (old / d).exists():
                shutil.copytree(old / d, new / d, dirs_exist_ok=True)
        (VENDOR / "_old").mkdir(exist_ok=True)
        old.rename(VENDOR / "_old" / f"{name}-{CODE[name][1][:7]}-{stamp}")
    new.rename(old)


def stats(f):
    a = np.load(f)["rows"].astype(int)
    hit = (a[:, 7] == 0) & (a[:, 4:7] == 0).all(1)
    return 100 * hit.mean(), a[:, 8].mean()


def main():
    global REPO
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--method", action="append", default=[], help="re-run this method even if nothing changed (repeatable)")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    REPO = repo()
    ch = changes()
    todo = list(a.method)
    for name, (branch, pin, head, used, methods, other) in ch.items():
        print(f"{branch}: pinned {pin[:7]}, branch head {head[:7]}" + ("  (no change)" if pin == head else ""))
        if pin != head:
            for line in git("log", "--format=  %h %ad %s", "--date=format:%m-%d %H:%M", f"{pin}..{head}").splitlines():
                print(line)
            print(f"  files the adapters use that changed: {', '.join(used) or 'none'}")
            print(f"  methods to re-run: {', '.join(methods) or 'none'}")
            if other:
                print(f"  other changed files ({len(other)}), not read by any adapter: {', '.join(other[:8])}{' ...' if len(other) > 8 else ''}")
        todo += [m for m in methods if m not in todo]
    todo = [m for m in todo if m != "rl_heldout"]               # comes from per_start.csv; report.py re-reads it
    if a.dry_run:
        print("Dry run: nothing changed." if todo or any(c[3] for c in ch.values()) else "Dry run: nothing to re-run.")
        return
    if NEEDS_TRAINING & set(todo) and not a.retrain:
        sys.exit("v4's code changed, so its held-out models must be retrained (about 25 minutes per rule). Run again with --retrain.")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name, (branch, pin, head, used, methods, other) in ch.items():
        if used:
            keep = [] if NEEDS_TRAINING & set(methods) else ["v4/cache", "v4/cache_recorded"]
            print(f"Exporting {branch} at {head[:7]} into vendor/{name} (old copy in vendor/_old/)", flush=True)
            export(name, branch, head, CODE[name][2], stamp, keep)
    if NEEDS_TRAINING & set(todo):
        for script in ("train_v4_heldout.py", "train_v4_recorded.py"):
            print(f"Retraining: {script}", flush=True)
            subprocess.run([PY, "-W", "ignore", script], cwd=HERE, check=True)
    if not todo:
        print("Nothing to re-run.")
    else:
        samp = HERE / "reports" / "data" / "sample"
        old = samp / "_old" / stamp
        before = {}
        for m in todo:
            if (samp / f"{m}.npz").exists():
                before[m] = stats(samp / f"{m}.npz")
                old.mkdir(parents=True, exist_ok=True)
                (samp / f"{m}.npz").rename(old / f"{m}.npz")
        print(f"Re-running {', '.join(todo)} on the {a.sample}-start sample (old results in {old.relative_to(HERE)})", flush=True)
        subprocess.run([PY, "-W", "ignore", "benchmark.py", "--workers", str(a.workers), "--sample", str(a.sample), *todo], cwd=HERE, check=True)
        timed = [m for m in todo if m in TIMED]
        if timed:
            subprocess.run([PY, "-W", "ignore", "timing.py", *timed], cwd=HERE, check=True)
        subprocess.run([PY, "-W", "ignore", "report.py"], cwd=HERE, check=True, stdout=subprocess.DEVNULL)
        print("\nmethod            before (exact, images)   after")
        for m in todo:
            b, n = before.get(m, (None, None)), stats(samp / f"{m}.npz")
            print(f"{m:18s}{'new' if b[0] is None else f'{b[0]:5.1f}%  {b[1]:5.1f}':>24s}   {n[0]:5.1f}%  {n[1]:5.1f}")
        print("\nReports rebuilt. Restart serve.py so the pages run the new code.")
    if a.pin:
        src = (HERE / "setup_code.py").read_text()
        for name, (branch, pin, head, *_) in ch.items():
            if pin != head:
                src = src.replace(pin, git("rev-parse", head))
                print(f"Pinned {branch} to {head[:7]}")
        (HERE / "setup_code.py").write_text(src)


if __name__ == "__main__":
    main()
