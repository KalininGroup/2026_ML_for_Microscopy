# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path

ROOT = Path(SPECPATH)
WS = ROOT.parent
hidden = [
    "thermal_drift", "thermal_drift.pipeline", "thermal_drift.thermal", "thermal_drift.mechanics",
    "thermal_drift.raster", "thermal_drift.surface", "thermal_drift.validation", "thermal_drift.io_utils",
    "afm_quality", "afm_quality.config", "afm_quality.engine", "afm_quality.features", "afm_quality.scoring",
    "afm_quality.baselines", "afm_quality.preprocessing", "afm_quality.corruptions",
    "force_recon", "force_recon.models", "force_recon.sampling", "force_recon.metrics", "force_recon.data",
    "afm_nhf_io", "afm_nhf_io.reader", "NSFopen", "NSFopen.read", "NSFopen.read.nhf", "NSFopen.read.read",
    "scipy.interpolate", "scipy.linalg", "scipy.ndimage", "scipy.integrate", "scipy.special",
    "pandas", "h5py",
]
excludes = [
    "tkinter", "IPython", "jupyter", "jupyter_client", "jupyter_core", "notebook", "nbformat", "nbclient",
    "pytest", "_pytest", "reportlab", "fitz", "pymupdf", "nbconvert", "tifffile", "skimage", "sklearn",
    "openpyxl", "xlsxwriter", "pyarrow", "sqlalchemy", "fastapi", "uvicorn", "starlette", "httpx",
    "PyQt5", "PyQt6", "PySide2", "PySide6", "wx", "gtk", "google", "grpc", "onnxruntime",
]
datas = [
    (str(ROOT / "configs"), "configs"),
    (str(ROOT / "demo"), "demo"),
    (str(ROOT / "static"), "static"),
    (str(ROOT / "assets"), "assets"),
]

a = Analysis(
    [str(ROOT / "launcher.py")],
    pathex=[str(ROOT), str(WS / "challenge-2.10" / "src"), str(WS / "challenge-1.12" / "src"),
            str(WS / "challenge-1.14" / "src"), str(WS / "shared-tools" / "afm_nhf_io")],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AFM-TRIAD",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="AFM-TRIAD",
)
