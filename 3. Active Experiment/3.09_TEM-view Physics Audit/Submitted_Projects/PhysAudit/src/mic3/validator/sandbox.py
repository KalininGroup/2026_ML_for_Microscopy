"""Untrusted code speaks a bounded JSON protocol. Only the broker owns the kit."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

PUBLIC = {"info", "state", "oracle", "profile", "profile_fields", "set", "use_preset", "set_profile",
          "step", "aberrations", "structure", "acquire", "fresh_specimen", "abtem_request", "fit_ctf_image"}


class Meter:
    def __init__(self, limit=50, blobs=None, oracle_limit=2, allow_diff_oracle=False):
        self.limit, self.used, self.blobs = limit, 0, blobs
        self.oracles = 0
        self.oracle_limit = oracle_limit
        self.allow_diff_oracle = allow_diff_oracle

    def call(self, tem, name, args, kwargs):
        if name not in PUBLIC:
            raise PermissionError("Unknown instrument method")
        if not isinstance(args, list) or not isinstance(kwargs, dict):
            raise ValueError("Invalid arguments")
        if name in ("step", "acquire"):
            n = args[0] if args else kwargs.get("steps", kwargs.get("n"))
            if n is not None and (type(n) is not int or not 0 <= n <= 200):
                raise ValueError("Use 0..200 steps")
        if name == "acquire":
            if self.used >= self.limit:
                raise PermissionError("Acquisition budget exhausted")
            self.used += 1
        if name == "oracle":
            from mic3.instrument.abtem_oracle import simulate_request
            state = tem.state()
            modes = ("tem", "diff") if self.allow_diff_oracle else ("tem",)
            max_fov = 10 if self.allow_diff_oracle else 8
            max_t = 25 if (self.allow_diff_oracle and state["mode"] == "diff") else 5
            if (self.oracles >= self.oracle_limit or state["mode"] not in modes
                    or state["fov_nm"] > max_fov or state["thickness_nm"] > max_t):
                raise ValueError("Oracle budget or geometry limit")
            self.oracles += 1
            value = simulate_request(tem.abtem_request(preset="quick", seed=0), cache_dir=None)
        elif name == "fit_ctf_image":
            # Reconstruct numpy array if passed via JSON list or raw dict
            if args and isinstance(args[0], list):
                args = [np.asarray(args[0], dtype=float), *args[1:]]
            return {"value": getattr(tem, name)(*args, **kwargs)}
        else:
            value = getattr(tem, name)(*args, **kwargs)
            if name != "acquire":
                return {"value": value}
        out = {}
        for key, arr in value.arrays.items():
            a = np.ascontiguousarray(arr)
            if a.dtype.hasobject or a.nbytes > 128 << 20:
                raise ValueError("Unsupported array")
            raw = a.tobytes()
            sha = hashlib.sha256(raw).hexdigest()
            if self.blobs is not None:
                self.blobs.mkdir(parents=True, exist_ok=True)
                path = self.blobs / (sha + ".z")
                if not path.exists():
                    path.write_bytes(zlib.compress(raw, 6))
            out[key] = dict(dtype=a.dtype.str, shape=list(a.shape), sha256=sha,
                            raw=base64.b64encode(raw).decode())
        return {"arrays":out, "meta":value.meta}


def _line(proc, deadline):
    data = bytearray()
    while len(data) < 65536:
        if not select.select([proc.stdout], [], [], max(0, deadline-time.monotonic()))[0]:
            raise TimeoutError("Worker timeout")
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            raise RuntimeError("Worker exited before reply")
        data.extend(chunk)
        if data.endswith(b"\n"):
            return json.loads(data)
    raise ValueError("Worker message too long")


def execute(code, call, timeout=100, legacy_json=False, legacy_scope=False,
            memory_mb=1536, cpu_s=22, max_calls=256):
    calls = []
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).with_name("worker.py").resolve())]
    if legacy_scope:
        cmd.append("--legacy-scope")
    if legacy_json:
        cmd.append("--legacy-json")
    if memory_mb != 1536:
        cmd.extend(["--memory-mb", str(memory_mb)])
    if cpu_s != 22:
        cmd.extend(["--cpu-s", str(cpu_s)])
    env = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", LC_ALL="C.UTF-8")
    with tempfile.TemporaryDirectory() as work, subprocess.Popen(
            cmd, cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, close_fds=True) as proc:
        try:
            deadline = time.monotonic()+timeout
            if _line(proc, deadline) != "ready":
                raise RuntimeError("Sandbox unavailable")
            def reply(obj):
                data = memoryview((json.dumps(obj, allow_nan=False)+"\n").encode())
                os.set_blocking(proc.stdin.fileno(), False)
                while data:
                    if not select.select([], [proc.stdin], [], max(0, deadline-time.monotonic()))[1]:
                        raise TimeoutError("RPC timeout")
                    data = data[os.write(proc.stdin.fileno(), data):]
            reply(code)
            for _ in range(max_calls):
                msg = _line(proc, deadline)
                if isinstance(msg, dict) and isinstance(msg.get("done"), dict):
                    result = {k:v for k,v in msg["done"].items() if k in ("stdout","error","metric")}
                    if "metric" in result and not math.isfinite(result["metric"]):
                        raise ValueError("Nonfinite metric")
                    return dict(result, calls=calls)
                name, args, kwargs = msg
                try:
                    value = call(name, args, kwargs)
                except Exception as e:
                    value = {"error": str(e).split("\n")[0][:220]}
                reply(value)
                for arr in value.get("arrays", {}).values():
                    arr.pop("raw")
                calls.append(dict(method=name, args=args, kwargs=kwargs, response=value))
            raise ValueError("Too many instrument calls")
        except Exception as e:
            return dict(error=str(e)[:300], calls=calls, stdout="")
        finally:
            proc.kill()
