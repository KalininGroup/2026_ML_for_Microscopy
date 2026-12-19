"""One disposable analysis interpreter. No model input is read before lockdown."""
import base64
import contextlib
import ctypes
import io
import json
import os
import resource
import sys
import types
import warnings

import numpy as np
import scipy
from scipy import fft, ndimage, optimize, signal, special, stats


def lockdown(memory_mb=1536, cpu_s=22):
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(sec.seccomp_init(0x00050001))  # default EPERM
    if not ctx or sec.seccomp_attr_set(ctx, 4, 1):  # synchronize every thread
        raise RuntimeError("seccomp TSYNC unavailable")
    for name in """read write close exit exit_group rt_sigreturn rt_sigaction rt_sigprocmask
                sigaltstack brk mmap munmap mprotect mremap madvise futex clock_gettime
                gettimeofday getpid gettid getrandom sched_yield getrusage restart_syscall""".split():
        nr = sec.seccomp_syscall_resolve_name(name.encode())
        if nr >= 0 and sec.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
            raise RuntimeError("seccomp rule failed")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
    resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
    if sec.seccomp_load(ctx):
        raise RuntimeError("seccomp activation failed")
    try:
        os.open("/", os.O_RDONLY)
    except PermissionError:
        return
    raise RuntimeError("filesystem still accessible")


def send(obj):
    sys.__stdout__.write(json.dumps(obj, allow_nan=False) + "\n")
    sys.__stdout__.flush()


class Client:
    def __getattr__(self, name):
        def rpc(*args, **kwargs):
            send([name, args, kwargs])
            response = json.loads(sys.__stdin__.readline())
            if "error" in response:
                raise RuntimeError(response["error"])
            if "arrays" not in response:
                return response["value"]
            arrays = {key: np.frombuffer(base64.b64decode(a["raw"]), dtype=a["dtype"]).reshape(a["shape"]).copy()
                      for key, a in response["arrays"].items()}
            return types.SimpleNamespace(arrays=arrays, meta=response["meta"])
        return rpc


def _int_flag(flag, default):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
    return default


if __name__ == "__main__":
    lockdown(memory_mb=_int_flag("--memory-mb", 1536), cpu_s=_int_flag("--cpu-s", 22))
    send("ready")
    code = json.loads(sys.stdin.readline())
    scope = dict(np=np, scipy=scipy, tem=Client())
    if "--legacy-scope" not in sys.argv:
        scope.update(fft=fft, ndimage=ndimage, optimize=optimize, signal=signal, special=special, stats=stats)
    stream = io.StringIO()
    result = {}
    with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
        try:
            exec(compile(code, "<experiment>", "exec"), scope)
            if "metric" in scope:
                value = float(scope["metric"])
                if np.isfinite(value) or "--legacy-json" in sys.argv:
                    result["metric"] = value
                else:
                    result["error"] = "Nonfinite metric"
        except BaseException as e:
            tb = e.__traceback__
            while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == "<experiment>":
                tb = tb.tb_next
            result["error"] = f"{type(e).__name__} at line {tb.tb_lineno}: {str(e)[:400]}"
    result["stdout"] = stream.getvalue()[:6000]
    send({"done": result})
