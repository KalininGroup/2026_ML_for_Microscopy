"""Utilidades sin dependencias GPU; firmas y escrituras atómicas."""
from pathlib import Path
import hashlib
import json
import os
import platform
import importlib.metadata

ROOT = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)

def code_hash():
    return fingerprint({str(p.relative_to(ROOT)): sha(p) for p in sorted(ROOT.rglob('*.py')) if not any(x in p.parts for x in ['cache', 'runs', '__pycache__'])})

def environment():
    packages = {}
    for name in ['numpy', 'scipy', 'torch', 'pandas', 'numba', 'pyarrow']:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = 'missing'
    return dict(python=platform.python_version(), packages=packages)

def manifest(root, destination=None):
    root = Path(root)
    result = {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    if destination: write(destination, result)
    return result

def verify_manifest(root):
    root = Path(root); expected = read(root/'manifest.json')
    for rel, digest in expected.items():
        p = (root/rel).resolve()
        if not p.is_relative_to(root.resolve()) or not p.is_file() or sha(p) != digest:
            raise ValueError(f'Archivo incompatible con manifiesto: {rel}')
    return fingerprint(expected)

def safe_extract(archive, destination):
    import zipfile
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for i in z.infolist():
            p = (destination/i.filename).resolve()
            if not p.is_relative_to(destination.resolve()) or ((i.external_attr >> 16) & 0o170000) == 0o120000:
                raise ValueError('Ruta no permitida dentro del ZIP')
        z.extractall(destination)
    return verify_manifest(destination)
