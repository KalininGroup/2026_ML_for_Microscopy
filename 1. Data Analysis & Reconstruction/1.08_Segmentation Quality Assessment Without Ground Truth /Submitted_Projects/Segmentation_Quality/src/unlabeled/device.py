"""Run the heavy 3D filters on an NVIDIA GPU (CUDA) when one can be used,
otherwise on the CPU.

Choose with  python main.py rank --device auto|cpu|cuda  (default auto).
  auto  use CUDA if CuPy is installed and a CUDA GPU answers, else the CPU
  cpu   always the CPU
  cuda  CUDA or stop with an error that says why it cannot be used

CUDA needs CuPy, which is optional, matching the installed CUDA toolkit:
pip install cupy-cuda13x  (CUDA 13)  or  cupy-cuda12x  (CUDA 12). Nothing else changes.

The GPU gives the same measurements as the CPU: every filter result is turned
into yes/no voxels far from the rounding limit, and counting is exact. So a
cache filled on one device is reused on the other. If a file fails on the GPU
(for example it does not fit in GPU memory), it is redone on the CPU.
"""
import os

import numpy as np
from scipy import ndimage as cpu_ndi

CHOICES = ("auto", "cpu", "cuda")
_backend = {}


def _try_cuda():
    """(cupy, cupyx.scipy.ndimage, gpu name) or (None, reason)."""
    try:
        import cupy as cp
        import cupyx.scipy.ndimage as gpu_ndi
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None, "no CUDA GPU found"
        cp.asarray([1.0]).sum().item()  # fails if the driver does not work
        name = cp.cuda.runtime.getDeviceProperties(0)["name"]
        name = name.decode() if isinstance(name, bytes) else str(name)
        return (cp, gpu_ndi, name), None
    except ImportError:
        return None, "CuPy is not installed (see README.md, GPU)"
    except Exception as err:
        return None, f"{type(err).__name__}: {err}"


def choose(wanted=None):
    """Pick the device once. Returns a line to print. Worker processes started
    later read the choice from the environment variable UNLABELED_DEVICE."""
    wanted = (wanted or os.environ.get("UNLABELED_DEVICE") or "auto").lower()
    if wanted not in CHOICES:
        raise ValueError(f"device must be one of {CHOICES}, not {wanted!r}")
    if wanted == "cpu":
        _backend.update(name="cpu", xp=np, ndi=cpu_ndi)
        message = "Device: CPU"
    else:
        found, why = _try_cuda()
        if found:
            cp, gpu_ndi, gpu = found
            _backend.update(name="cuda", xp=cp, ndi=gpu_ndi)
            message = f"Device: CUDA GPU ({gpu})"
        elif wanted == "cuda":
            raise RuntimeError(f"--device cuda was asked for, but CUDA cannot be used: {why}")
        else:
            _backend.update(name="cpu", xp=np, ndi=cpu_ndi)
            message = f"Device: CPU (CUDA not used: {why})"
    os.environ["UNLABELED_DEVICE"] = _backend["name"]
    return message


def name():
    if not _backend:
        choose()
    return _backend["name"]


fallbacks = 0  # files redone on the CPU after the GPU failed (in this process)


def run(fn, *args):
    """fn(xp, ndi, *args) on the chosen device. xp is numpy or cupy, ndi the
    matching scipy.ndimage. If the GPU fails, the file is redone on the CPU.
    If it failed for any reason other than memory, the GPU is not tried again
    in this process (the same error would come back for every file)."""
    global fallbacks
    if name() == "cpu":
        return fn(np, cpu_ndi, *args)
    cp = _backend["xp"]
    try:
        return fn(cp, _backend["ndi"], *args)
    except Exception as err:
        out_of_memory = "OutOfMemory" in type(err).__name__
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        fallbacks += 1
        reason = f"{type(err).__name__}: {str(err).splitlines()[0][:150]}"
        if out_of_memory:
            print("\n  GPU out of memory, redoing this file on the CPU", flush=True)
        else:
            print(f"\n  GPU failed ({reason})\n  Using the CPU from now on.", flush=True)
            _backend.update(name="cpu", xp=np, ndi=cpu_ndi)
            os.environ["UNLABELED_DEVICE"] = "cpu"
        return fn(np, cpu_ndi, *args)
