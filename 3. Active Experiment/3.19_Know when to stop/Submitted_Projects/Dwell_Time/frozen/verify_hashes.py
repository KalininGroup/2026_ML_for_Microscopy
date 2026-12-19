"""Check that the frozen policy files match the fingerprints recorded in FROZEN.md before the lockbox was opened."""
import hashlib, re, pathlib
here = pathlib.Path(__file__).parent
rec = dict(re.findall(r"- `(.+?)`: ([0-9a-f]{64})", (here.parent / "FROZEN.md").read_text()))
for f, h in rec.items():
    got = hashlib.sha256((here / f).read_bytes()).hexdigest()
    print(f"{f:18s} {'OK' if got == h else 'MISMATCH'}")
