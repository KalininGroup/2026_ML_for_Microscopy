"""Build the clean code ZIP for the hackathon submission (no API key, no virtual environments, no caches).
    python make_submission_zip.py            -> submission/TwinLitho_3.21_code.zip
Aborts if any included file contains something that looks like an Anthropic API key."""
import os, sys, zipfile, re
ROOT = os.path.dirname(os.path.abspath(__file__)); NAME = os.path.basename(ROOT)
SKIP_DIRS = {'.venv', '.venv-vm', '__pycache__', '.git', 'submission', '_run_logs', '.ipynb_checkpoints'}
SKIP_FILES = {'anthropic_key.txt', '.env', 'make_submission_zip.py'}
out_dir = os.path.join(ROOT, 'submission'); os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, 'TwinLitho_3.21_code.zip'); key = re.compile(rb'sk-ant-[A-Za-z0-9_\-]{10,}')
files = []
for d, dirs, fs in os.walk(ROOT):
    dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
    for f in fs:
        if f in SKIP_FILES or f.endswith('.pyc'): continue
        files.append(os.path.join(d, f))
bad = [f for f in files if key.search(open(f, 'rb').read())]
if bad: sys.exit('STOP: possible API key found in: ' + ', '.join(os.path.relpath(b, ROOT) for b in bad))
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(files): z.write(f, os.path.join(NAME, os.path.relpath(f, ROOT)))
print(f'{len(files)} files, {os.path.getsize(out)/1e6:.1f} MB -> {out}')
