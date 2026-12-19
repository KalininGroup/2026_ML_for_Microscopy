"""Lead-only real study ledger. No evaluation split, dev or blind handling."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import resource
import shlex
import sys
import time
import uuid

from evaluation.check import REV, sha, verify
from evaluation.run import git, revision, save

HERE = Path("notes/phase4")
RUNS = Path("runs")
BASE = "ca6fcd3a7e34149b7dd669f27f21a0db5a8ad178"
LOCK = "49076b577022edcd26ab0c19927475c5fa533cfce9039e9b3201ef892fd1b7c9"


def plain(path):
    if path.absolute() != path.resolve():
        raise ValueError("Unexpected link in study path")
    return path


def load(path):
    return json.loads(plain(path).read_text())


def checked(uid, stage):
    if not re.fullmatch(r"p4-[0-9a-f]{32}", uid):
        raise ValueError("Invalid run reference")
    folder = plain(RUNS / uid)
    record = load(folder / "record.json")
    if (record["id"] != uid or record["status"] != "complete" or record["stage"] != stage
            or record["dataset"] != REV or record["lock"] != LOCK):
        raise ValueError("Incompatible predecessor")
    for name, digest in record["outputs"].items():
        if Path(name).name != name or sha(plain(folder / name)) != digest:
            raise ValueError("Predecessor digest mismatch")
    return folder, record


def resources():
    out = {}
    for key, kind in (("parent", resource.RUSAGE_SELF), ("children", resource.RUSAGE_CHILDREN)):
        stat = resource.getrusage(kind)
        out[key] = dict(max_rss_kib=stat.ru_maxrss, cpu_s=stat.ru_utime + stat.ru_stime)
    return out


@contextmanager
def job(stage, scope, previous=None, **details):
    os.umask(0o077)
    if (not Path(".git").is_dir() or git("branch", "--show-current") != "main"
            or Path(sys.prefix) != Path.cwd() / ".venv" or sha(Path("uv.lock")) != LOCK):
        raise RuntimeError("Use the pinned main checkout")
    revision_id = revision()
    # Every scientific operation must have committed sources and a plan.
    git("diff", "--exit-code", BASE, "--", "evaluation", "src", "scripts", "tests",
        "approaches/a1", "approaches/a3", "approaches/a4", "configs/a1", "configs/a3",
        "configs/a4", "env.sh", "uv.lock", "pyproject.toml")
    if any(os.getenv(k + "_NUM_THREADS") != "1" for k in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR")):
        raise RuntimeError("Source env.sh")
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    limit = 6 * (1 << 30)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft < 0 or soft > limit:
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    start = time.monotonic()
    uid = "p4-" + uuid.uuid4().hex
    folder = plain(RUNS / uid)
    folder.mkdir(mode=0o700)
    plans = [HERE / "plan.md", HERE / "methods.md", Path("configs/phase4/study.json")]
    record = dict(id=uid, stage=stage, start=datetime.now(timezone.utc).isoformat(),
                  revision=revision_id, owner="lead", dataset=REV, lock=LOCK, python=sys.version,
                  cpu=sorted(os.sched_getaffinity(0)), command=shlex.join(sys.orig_argv),
                  plans={str(p): sha(p) for p in plans if p.exists()}, previous=previous,
                  scope=scope, interpretation="see notes/phase4/log.md", **details)
    save(folder / "plan.json", record)
    print(uid, flush=True)
    try:
        root = verify("theory")
        if plain(root) != Path(os.environ["CASCADE_HUNTERS_DATA"]):
            raise ValueError("Wrong snapshot")
        yield folder, record
        if revision() != revision_id:
            raise RuntimeError("Sources changed during run")
        record["status"] = "complete"
    except BaseException as error:
        record.update(status="failed", error=type(error).__name__)
        raise
    finally:
        outputs = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
        record.update(outputs=outputs, seconds=time.monotonic() - start, resources=resources(),
                      bytes=sum(p.stat().st_size for p in folder.iterdir()))
        save(folder / "record.json", record)
        print(record["status"], round(record["seconds"], 2), "seconds", record["resources"])
