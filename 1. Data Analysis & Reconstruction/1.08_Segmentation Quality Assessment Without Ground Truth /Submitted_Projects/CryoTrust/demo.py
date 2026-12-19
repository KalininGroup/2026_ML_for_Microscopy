"""One-command local demo. Bootstrap a project-local environment, then run the viewer."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    if sys.version_info < (3, 10):
        sys.exit('Use Python 3.10 or newer with venv and pip.')
    env = ROOT / '.venv-demo'
    python = env / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    stamp = env / '.installed'
    requirements = ROOT / 'requirements.txt'
    signature = hashlib.sha256(requirements.read_bytes()).hexdigest()
    if not python.is_file():
        print('Creating a local demo environment…', flush=True)
        venv.create(env, with_pip=True)
    if not stamp.exists() or stamp.read_text() != signature or subprocess.call(
            [str(python), '-c', 'import numpy, scipy, PIL']) != 0:
        subprocess.run([str(python), '-m', 'pip', 'install', '-r', str(requirements)], check=True)
        stamp.write_text(signature)
    args = sys.argv[1:]
    if not any(arg.split('=')[0] in ('--run', '--preview', '--prepare') for arg in args):
        args.insert(0, '--prepare')
    os.execv(str(python), [str(python), str(ROOT / 'app.py'), *args])


if __name__ == '__main__':
    main()
