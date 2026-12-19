"""Offline integrity checks. Full verification hashes blind files as opaque bytes."""
import hashlib
import os
from pathlib import Path
import sys

REV = "1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc"
DIGESTS = {
    "theory": "a611ccb7ca0b0cb56b370b0acbe4cf49a992d55c40dee189aad5cbb87ab4865a",
    "pseudo/dev": "549ed05a27c8420ca7d469127d2a4224a646466c7ab04dd6721f0d9fa82b106c",
    ".": "40905a503652ef00f309d7902e80c751d1fc2c2d65c47f4f4c894d754314e505",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(part):
    root = Path.cwd() / "data" / REV
    if os.getenv("CASCADE_HUNTERS_DATA") != str(root) or os.getenv("CASCADE_REVISION") != REV:
        raise RuntimeError("Source env.sh in the checkout root")
    digest = hashlib.sha256()
    for path in sorted((root / part).rglob("*")):
        rel = path.relative_to(root)
        if ".cache" not in rel.parts and path.is_file():
            digest.update(str(rel).encode() + b"\0" + bytes.fromhex(sha(path)))
    if digest.hexdigest() != DIGESTS[part]:
        raise ValueError(f"Snapshot mismatch for {part}")
    return root


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "theory"
    print(verify(part), part, DIGESTS[part])
