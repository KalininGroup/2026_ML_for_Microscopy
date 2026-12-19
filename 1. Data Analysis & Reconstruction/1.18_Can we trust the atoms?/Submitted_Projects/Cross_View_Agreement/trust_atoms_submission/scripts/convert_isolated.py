"""Isolated one-time conversion of checksum-pinned ParticleLocSeg pickles to NPZ.

Layers of protection (no OS sandbox is available without admin rights):
  1. Full-file MD5 (pinned upstream) + SHA-256 recorded.
  2. Static opcode gate: every pickle global must be in the starter's allowlist,
     checked WITHOUT unpickling, before any deserialization happens.
  3. Official starter RestrictedUnpickler (find_class allowlist) via the unmodified
     starter function atoms_challenge.prepare.particlelocseg.
  4. Python audit hook installed after warm-up: blocks network, process creation,
     ctypes, registry, dynamic code (exec/compile), loading of new non-numpy/pandas
     modules, file writes outside --out, and file reads outside an allowlist.
  5. Caller runs this non-elevated, with `python -I`, a scrubbed environment and an
     empty working directory.
Usage: python -I convert_isolated.py --kind {experimental,ladder} --source PKL
       --out DIR --starter-src DIR [--max-scenes N]
"""

import argparse
import collections
import hashlib
import io
import json
import os
import pickletools
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--kind", required=True, choices=["experimental", "ladder"])
ap.add_argument("--source", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--starter-src", required=True)
ap.add_argument("--max-scenes", type=int, default=None)
args = ap.parse_args()

T0 = time.time()
norm = lambda p: os.path.normcase(os.path.abspath(p))
SOURCE, OUT, STARTER = norm(args.source), norm(args.out), norm(args.starter_src)
PINNED_MD5 = {"experimental": "56bed6de4121b6af80567d7b856a6c83",
              "ladder": "5ead6d36c9a12de27d9cc72bd96057a6"}
report = {"kind": args.kind, "source": args.source, "out": args.out,
          "python": sys.version, "executable": sys.executable,
          "isolated_flag": bool(sys.flags.isolated)}

# ---- 1. checksums --------------------------------------------------------------
md5, sha = hashlib.md5(), hashlib.sha256()
with open(SOURCE, "rb") as fh:
    for block in iter(lambda: fh.read(1 << 24), b""):
        md5.update(block); sha.update(block)
report.update(md5=md5.hexdigest(), sha256=sha.hexdigest(), bytes=os.path.getsize(SOURCE))
if report["md5"] != PINNED_MD5[args.kind]:
    sys.exit(f"ABORT: MD5 mismatch {report['md5']}")

# ---- 2. static opcode gate (no unpickling) -------------------------------------
ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("builtins", "slice"),
}
if args.kind == "ladder":
    ALLOWED |= {("pandas.core.frame", "DataFrame"),
                ("pandas.core.internals.managers", "BlockManager"),
                ("pandas._libs.internals", "_unpickle_block"),
                ("pandas.core.indexes.base", "_new_Index"),
                ("pandas.core.indexes.base", "Index"),
                ("pandas.core.indexes.range", "RangeIndex")}
memo, stack, found = {}, [], collections.Counter()
UNSAFE_OPS = {"GLOBAL", "INST", "OBJ", "EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID"}
with open(SOURCE, "rb") as fh:
    for op, arg, _ in pickletools.genops(fh):
        n = op.name
        if n in UNSAFE_OPS:
            sys.exit(f"ABORT: opcode {n} present")
        if n in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            stack.append(arg)
        elif n == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else None
        elif n in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo.get(arg))
        elif n == "STACK_GLOBAL":
            found[(stack[-2], stack[-1])] += 1
            stack.append(None)
        else:
            stack.append(None)
        stack = stack[-8:]
report["pickle_globals"] = sorted(".".join(k) for k in found)
if not set(found) <= ALLOWED:
    sys.exit(f"ABORT: disallowed globals {sorted(set(found) - ALLOWED)}")

# ---- warm-up imports (before lock-down) ----------------------------------------
sys.path.insert(0, STARTER)
import numpy as np  # noqa: E402
if args.kind == "ladder":
    import pandas as pd  # noqa: E402
from atoms_challenge import data as _d, prepare, restricted_pickle  # noqa: E402,F401
import pickle  # noqa: E402
if args.kind == "ladder":  # exercise the lazy pandas reconstruction path once
    frame = pd.DataFrame({"x": [0.1], "y": [0.2], "s": ["a"]})
    restricted_pickle.load(io.BytesIO(pickle.dumps(frame, protocol=4)), allow_pandas=True)
restricted_pickle.load(io.BytesIO(pickle.dumps(np.zeros((2, 2), np.float32), protocol=4)))
np.savez_compressed(io.BytesIO(), image=np.zeros((2, 2), np.float32), xy=np.zeros((0, 2)))

# ---- 4. audit hook --------------------------------------------------------------
READ_OK = [norm(p) for p in {sys.prefix, sys.base_prefix, sys.exec_prefix,
                             os.path.dirname(sys.executable), STARTER, OUT}]
WRITE_OK = [OUT]
BLOCK_PREFIX = ("socket.", "subprocess.", "ctypes.", "winreg.", "http.", "urllib.",
                "ftplib.", "smtplib.", "webbrowser.", "os.exec", "os.spawn",
                "os.posix_spawn", "glob.", "shutil.")
BLOCK_EXACT = {"os.system", "os.startfile", "os.kill", "os.fork", "exec", "compile",
               "os.chmod", "os.symlink", "os.link", "sys.addaudithook",
               "code.__new__", "function.__new__", "_winapi.CreateProcess"}
FS_EVENTS = {"os.mkdir", "os.remove", "os.rename", "os.replace", "os.rmdir",
             "os.truncate", "os.utime"}
LOCAL_MODULE_OK = ("numpy", "pandas", "encodings", "zipfile", "zlib", "_compression",
                   "binascii", "csv", "_csv", "json", "datetime", "_strptime",
                   "dateutil", "pytz", "tzdata", "six")
blocked, imports_after_lock = [], []


def within(path, prefixes):
    p = norm(path)
    return any(p == q or p.startswith(q + os.sep) for q in prefixes)


def hook(event, a):
    if event in BLOCK_EXACT or event.startswith(BLOCK_PREFIX):
        blocked.append(event)
        raise PermissionError(f"audit-blocked: {event}")
    if event == "import":
        name = a[0]
        imports_after_lock.append(name)
        if not name.split(".")[0] in LOCAL_MODULE_OK:
            blocked.append(f"import {name}")
            raise PermissionError(f"audit-blocked import: {name}")
    elif event == "open":
        path, mode, flags = a
        if isinstance(path, int) or path is None:
            return
        path = os.fsdecode(path)
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        ok = within(path, WRITE_OK) if writing else (
            norm(path) == SOURCE or within(path, READ_OK))
        if not ok:
            blocked.append(f"open {'w' if writing else 'r'} {path}")
            raise PermissionError(f"audit-blocked open: {path}")
    elif event in FS_EVENTS:
        for p in a:
            if isinstance(p, (str, bytes, os.PathLike)) and not within(os.fsdecode(p), WRITE_OK):
                blocked.append(f"{event} {p}")
                raise PermissionError(f"audit-blocked {event}: {p}")


sys.addaudithook(hook)
report["audit_hook"] = {"read_ok": READ_OK, "write_ok": WRITE_OK}

# Self-test: each forbidden action must raise inside the locked process.
probes = {
    "network": lambda: __import__("socket").create_connection(("example.com", 80), 2),
    "subprocess": lambda: __import__("subprocess").run(["cmd", "/c", "echo"]),
    "os.system": lambda: os.system("echo x"),
    "read_home": lambda: open(os.path.join(os.path.dirname(SOURCE), "..", "..", "..", "NTUSER.DAT"), "rb"),
    "read_other_project_file": lambda: open(os.path.join(os.path.dirname(SOURCE), "wei_atom.h5"), "rb"),
    "write_outside_out": lambda: open(os.path.join(os.path.dirname(SOURCE), "probe.txt"), "w"),
    "exec": lambda: exec("1+1"),
}
selftest = {}
for name, fn in probes.items():
    try:
        fn()
        selftest[name] = "NOT BLOCKED"
    except PermissionError:
        selftest[name] = "blocked"
    except Exception as exc:  # e.g. ImportError raised by a blocked import
        selftest[name] = f"blocked-other:{type(exc).__name__}"
report["selftest"] = selftest
blocked.clear()
imports_after_lock.clear()
if any(v == "NOT BLOCKED" for v in selftest.values()):
    print(json.dumps(report, indent=2))
    sys.exit("ABORT: audit hook self-test failed")

# ---- 3. official restricted conversion ------------------------------------------
t1 = time.time()
try:
    prepare.particlelocseg(args.source, args.out, kind=args.kind,
                           max_scenes=args.max_scenes, allow_large=True)
    report["status"] = "ok"
except Exception as exc:  # report, never swallow silently
    report["status"] = f"error: {type(exc).__name__}: {exc}"
report["blocked_events"] = blocked
report["imports_after_lock"] = sorted(set(imports_after_lock))
report["convert_seconds"] = round(time.time() - t1, 1)
report["total_seconds"] = round(time.time() - T0, 1)
print(json.dumps(report, indent=2))
sys.exit(0 if report["status"] == "ok" and not blocked else 1)
