from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
entries = (root / 'MANIFEST.sha256').read_text(encoding='utf-8').splitlines()
for entry in entries:
    digest, path = entry.split('  ', 1)
    file = root / path
    if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
        raise SystemExit('Missing or modified: ' + path)
print('Verified', len(entries), 'files')
