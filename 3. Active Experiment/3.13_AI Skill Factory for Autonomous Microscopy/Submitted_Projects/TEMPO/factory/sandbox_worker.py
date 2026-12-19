"""Sandbox worker. Executed as ``python -I sandbox_worker.py`` with an EMPTY environment.

Reads {"task":..., "source":...} as JSON on stdin, validates and runs the numerical oracle, prints one JSON line.
Layers (best effort, platform dependent):
  1. AST allow-list (no imports/attributes/strings/while/lambda/**)
  2. exec with a minimal builtins dict
  3. resource limits (CPU seconds, address space, open files, no new processes)
  4. an audit hook that aborts on file/socket/subprocess/exec events once the worker is armed
  5. parent enforces a wall-clock timeout, empty environment and a private temporary cwd
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # explicit: -I removes the implicit path


def _limits(cpu_s, mem_mb):
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
        if hasattr(resource, "RLIMIT_NPROC"):
            try:
                resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
            except (ValueError, OSError):
                pass
        if sys.platform.startswith("linux"):  # RLIMIT_AS is not reliably enforced on macOS
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        return True
    except Exception:
        return False


BLOCKED = ("open", "socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.fork", "os.posix_spawn",
           "os.remove", "os.rename", "os.mkdir", "ctypes.", "shutil.", "urllib.", "http.")


def _arm():
    def hook(event, args):
        if event == "import":
            return
        for b in BLOCKED:
            if event == b or (b.endswith(".") and event.startswith(b)):
                raise RuntimeError(f"blocked by sandbox: {event}")
    sys.addaudithook(hook)


def main():
    req = json.loads(sys.stdin.read())
    from factory import kernel_checks as kc  # imported BEFORE arming
    limits = _limits(int(req.get("cpu_s", 5)), int(req.get("mem_mb", 512)))
    _arm()
    out = {"ok": False, "limits_applied": limits}
    try:
        clean = kc.validate_kernel(req["source"])
        out["clean"] = clean
        out["oracle"] = kc.run_oracle(req["task"], clean, req.get("params") or {})
        out["ok"] = True
    except kc.KernelRejected as e:
        out.update(stage="validate", code=e.code, message=e.message)
    except kc.OracleFailure as e:
        out.update(stage="oracle", code=e.code, message=str(e)[:600])
    except MemoryError:
        out.update(stage="oracle", code="RESOURCE_LIMIT", message="memory limit")
    except RuntimeError as e:
        out.update(stage="oracle", code="SANDBOX_VIOLATION" if "sandbox" in str(e) else "RUNTIME_EXCEPTION", message=str(e)[:600])
    except Exception as e:  # runtime exception in generated code
        out.update(stage="oracle", code="RUNTIME_EXCEPTION", message=f"{type(e).__name__}: {e}"[:600])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
