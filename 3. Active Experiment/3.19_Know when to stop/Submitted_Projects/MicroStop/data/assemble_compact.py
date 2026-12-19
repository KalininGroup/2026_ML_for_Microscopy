"""Reassemble the compact HCCI data archive distributed in GitHub chunks."""
from pathlib import Path
import hashlib
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "hcci_processed.zip"
PARTS = [ROOT / "compact_parts" / f"hcci_processed.zip.part{i:02d}" for i in range(13)]
SHA256 = "c88b4342a12e29f1fb19c84bee20751cbafe9c5686658be5e4026b5ae1039258"

def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()

def main():
    if DEST.exists():
        if digest(DEST) != SHA256:
            raise SystemExit(f"{DEST} exists but has a different checksum. Move it aside before retrying.")
        print(f"Already verified: {DEST}")
        return
    missing = [p.name for p in PARTS if not p.is_file()]
    if missing:
        raise SystemExit("Missing compact archive parts: " + ", ".join(missing))
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=ROOT, prefix="hcci_", suffix=".tmp", delete=False) as out:
            tmp = Path(out.name)
            for part in PARTS:
                with part.open("rb") as src:
                    shutil.copyfileobj(src, out)
        if digest(tmp) != SHA256:
            raise SystemExit("Reassembled archive checksum mismatch; check downloaded chunks.")
        with zipfile.ZipFile(tmp) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise SystemExit(f"Corrupt ZIP member: {bad}")
        tmp.replace(DEST)
        print(f"Reassembled and verified: {DEST}")
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()

if __name__ == "__main__":
    main()
