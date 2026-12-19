"""Build and load the C kernels. SIMULATION ONLY twin.

The kernels (afm_twin/c/*.c) are compiled on first use with the system C compiler ($CC, else cc, clang or gcc) into a cache folder
(<package>/_build, or a temporary folder if the package folder is read-only) and loaded with ctypes. Nothing is downloaded.
If no compiler works: contact mode falls back to a slow pure-Python kernel (afm_twin/_pycontact.py, same equations, fine for small scans);
tapping mode has no fallback and raises an error that says what to install (macOS: `xcode-select --install`; Debian/Ubuntu: `apt install build-essential`).
Set AFM_TWIN_BACKEND=python to force the fallback."""
import ctypes, os, shutil, subprocess, sys, tempfile, warnings
_HERE = os.path.dirname(os.path.abspath(__file__)); _CACHE = {}; LAST_ERROR = {}
SUFFIX = ".dylib" if sys.platform == "darwin" else ".so"

def _build_dir():
    for d in (os.path.join(_HERE, "_build"), os.path.join(tempfile.gettempdir(), "afm_twin_build_%s" % (os.getuid() if hasattr(os, "getuid") else "u"))):
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK): return d
        except OSError: pass
    return None

def find_compiler():
    cands = [os.environ.get("CC")] if os.environ.get("CC") else []
    cands += ["cc", "clang", "gcc"]
    for c in cands:
        if c and shutil.which(c.split()[0]): return c
    return None

def load(name):
    """Return a ctypes library for c/<name>_kernel.c, or None (reason in LAST_ERROR[name])."""
    if name in _CACHE: return _CACHE[name]
    lib = None
    if os.environ.get("AFM_TWIN_BACKEND", "").lower() == "python": LAST_ERROR[name] = "AFM_TWIN_BACKEND=python"
    elif sys.platform.startswith("win"): LAST_ERROR[name] = "Windows is not supported by the C build step"
    else:
        src = os.path.join(_HERE, "c", name + "_kernel.c"); out_dir = _build_dir(); cc = find_compiler()
        if out_dir is None: LAST_ERROR[name] = "no writable folder for the compiled library"
        elif cc is None: LAST_ERROR[name] = "no C compiler found (looked for $CC, cc, clang, gcc)"
        else:
            out = os.path.join(out_dir, "lib%s%s" % (name, SUFFIX))
            try:
                if not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src):
                    tmp = out + ".%d.tmp" % os.getpid()
                    r = subprocess.run(cc.split()+["-O2", "-shared", "-fPIC", "-o", tmp, src, "-lm"], capture_output=True, text=True)
                    if r.returncode != 0: raise RuntimeError("compiler failed: " + r.stderr[-400:])
                    os.replace(tmp, out)
                lib = ctypes.CDLL(out)
            except Exception as e: LAST_ERROR[name] = str(e); lib = None
    _CACHE[name] = lib
    return lib

def require(name, what):
    lib = load(name)
    if lib is None:
        raise RuntimeError("%s needs the compiled C kernel but it could not be built (%s). Install a C compiler (macOS: `xcode-select --install`; "
                           "Debian/Ubuntu: `sudo apt install build-essential`) and run again. Contact mode still works without it (slow pure-Python fallback)." % (what, LAST_ERROR.get(name)))
    return lib
