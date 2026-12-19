"""Verify the SHA-256 digests of a clean distribution, ignoring extra local files."""
from pathlib import Path
import hashlib
import re
import sys


def check(root):
    root = Path(root).resolve()
    entries = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    seen = set()
    for entry in entries:
        digest, sep, path = entry.partition("  ")
        if not (sep and re.fullmatch("[0-9a-f]{64}", digest) and path):
            raise ValueError("Malformed checksum line")
        file = root / path
        if (path in seen or file.is_symlink() or not file.resolve().is_relative_to(root)
                or file.resolve().relative_to(root).as_posix() != path):
            raise ValueError("Duplicate or invalid path: " + path)
        seen.add(path)
        with file.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != digest:
            raise ValueError("Digest mismatch: " + path)
    required = {"README.md", "docs/summary.pdf", "review.html", "tools/check_files.py"}
    if not required.issubset(seen):
        raise ValueError("Incomplete checksum list")
    return len(seen)


if __name__ == "__main__":
    try:
        count = check(Path(__file__).resolve().parents[1])
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(count, "listed files verified against SHA256SUMS.txt")
