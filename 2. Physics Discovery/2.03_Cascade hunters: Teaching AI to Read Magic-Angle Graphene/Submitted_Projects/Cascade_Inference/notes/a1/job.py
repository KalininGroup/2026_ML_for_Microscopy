"""Serial lab recorder. Keep plans, transcripts and products in ignored scratch."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import resource
import shlex
import subprocess
import sys
import time


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def disk_kib():
    return sum(int(row.split()[0]) for row in output(
        "du", "-sk", "approaches", "configs", "notes", "results", "figures",
        "scratch", "artifacts", "runs", ".cache").splitlines())


def main():
    tag, seconds, hypothesis, population, *args = sys.argv[1:]
    limit = int(seconds)
    python = ".venv/bin/python"
    command = [python, *args]
    assert output("git", "branch", "--show-current") == "agent/a1"
    assert not output("git", "status", "--porcelain")
    assert Path("GOAL.md").is_file() and not Path("GOAL.md").is_symlink()
    assert digest(Path("GOAL.md")) == digest(Path("notes/a1/GOAL.md"))
    assert os.sched_getaffinity(0) == {0, 12}
    assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in
               ("OPENBLAS", "MKL", "OMP", "NUMEXPR", "BLIS"))
    root = Path("scratch/a1")
    assert root.resolve() == root.absolute()
    os.umask(0o077)
    prior = sorted((json.loads(p.read_text()) for p in root.glob("*/record.json")),
                   key=lambda r: r["started"])
    assert len(prior) == len(list(root.glob("*/plan.json")))
    charged = sum(r["seconds"] for r in prior)
    assert 0 < limit <= 2700 - charged - 5
    before = disk_kib()
    assert before < 7 * 1024**2
    uid = output(python, "-c", "import uuid; print(uuid.uuid4().hex)")
    dest = root / uid
    dest.mkdir(parents=True)
    os.environ.update(TMPDIR=str(Path("scratch").absolute()), HF_HUB_OFFLINE="1",
                      A1_OUTPUT=str(dest), A1_JOB=uid)
    plan = dict(id=uid, owner="a1", tag=tag, hypothesis=hypothesis, split=population,
                previous=prior[-1]["id"] if prior else None,
                started=dt.datetime.now(dt.UTC).isoformat(), revision=output("git", "rev-parse", "HEAD"),
                dataset=os.environ["CASCADE_REVISION"], protocol="cascade-v1",
                lock_sha256=digest(Path("uv.lock")), python=sys.version,
                command=shlex.join(command), invocation=shlex.join([python, *sys.argv]),
                seeds=dict(a1=31, injection=3101, resampling=3102, official=0),
                config="notes/a1/PLAN.md and committed configs as specified by command",
                budget_seconds=limit, prior_seconds=charged, before_kib=before)
    save(dest / "plan.json", plan)
    print(dest, tag, plan["started"], flush=True)
    # Cap each process. Children share the two-CPU mask and the job deadline.
    resource.setrlimit(resource.RLIMIT_AS, (3 * 1024**3, 3 * 1024**3))
    start = time.monotonic()
    with (dest / "console.txt").open("xb") as log:
        code = subprocess.call(["timeout", "-k", "3", str(limit), *command],
                               stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    hashes = {str(p.relative_to(dest)): digest(p) for p in dest.rglob("*") if p.is_file()}
    record = dict(plan, status="complete" if code == 0 else "failed", exit=code,
                  seconds=elapsed, cpu_seconds=usage.ru_utime + usage.ru_stime,
                  peak_process_kib=usage.ru_maxrss, after_kib=disk_kib(), sha256=hashes)
    save(dest / "record.json", record)
    print((dest / "console.txt").read_text()[-5000:])
    print(f"{code=} wall={elapsed:.3f}s cumulative={charged + elapsed:.3f}s "
          f"peak={usage.ru_maxrss} KiB local={record['after_kib']} KiB")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
