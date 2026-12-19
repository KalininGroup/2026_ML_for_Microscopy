"""Rerun the supplied notebook in a temporary local Jupyter kernel using this Python."""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / 'Study.ipynb'
REFERENCE = '58c577e6e82cf660ae6ed071f4bcc50bf43a5ffc1667243a695b72c0ad531e7b'


# Preserve the earlier run's provenance after moving its last comparison first.
STORED_ORDER = (1, 7, 2, 3, 4, 5, 6)


def payload(cells, *, stored=False):
    result = {'tables': [], 'text': [], 'figures': []}
    for j, cell in enumerate(cells, 1):
        if cell.execution_count != (STORED_ORDER[j-1] if stored else j):
            raise ValueError('Notebook cells did not run in order')
        for out in cell.outputs:
            if out.output_type == 'stream' and out.name == 'stdout':
                result['text'].append(out.text)
            elif out.output_type == 'display_data' and 'image/png' in out.data:
                from PIL import Image
                data = base64.b64decode(out.data['image/png'])
                with Image.open(io.BytesIO(data)) as im:
                    if im.size != (1360, 676):
                        raise ValueError('Unexpected image dimensions')
                    im.verify()
                result['figures'].append(hashlib.sha256(data).hexdigest())
            elif out.output_type == 'display_data' and 'text/html' in out.data:
                result['tables'].append(out.data['text/html'])
            else:
                raise ValueError('Unexpected notebook output or warning')
    return result


def execute(destination, home):
    # Set private Jupyter paths before importing any library that caches those paths.
    for key in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ.update(HOME=str(home), JUPYTER_PATH=str(home/'data'), JUPYTER_DATA_DIR=str(home/'data'),
                      JUPYTER_RUNTIME_DIR=str(home/'runtime'), JUPYTER_CONFIG_DIR=str(home/'config'),
                      IPYTHONDIR=str(home/'ipython'), XDG_CACHE_HOME=str(home/'cache'),
                      PYDEVD_DISABLE_FILE_VALIDATION='1', PYTHONDONTWRITEBYTECODE='1')
    import nbformat
    from jupyter_client import AsyncKernelManager
    from nbclient import NotebookClient

    data = NOTEBOOK.read_bytes()
    if NOTEBOOK.is_symlink() or hashlib.sha256(data).hexdigest() != REFERENCE:
        raise ValueError('Use this helper with the unchanged Study.ipynb. Edit a copy interactively.')
    book = nbformat.reads(data.decode('utf8'), as_version=4)
    nbformat.validate(book)
    code = [c for c in book.cells if c.cell_type == 'code']
    expected = payload(code, stored=True)
    before = [(c.cell_type,c.source) for c in book.cells]
    for cell in code:
        cell.outputs = []
        cell.execution_count = None

    # The temporary kernel lives only for this run. No kernel is installed.
    spec = home/'data'/'kernels'/'sparse-local'
    spec.mkdir(parents=True)
    (spec/'kernel.json').write_text(json.dumps(dict(display_name='Sparse STEM offline',
        language='python', argv=[sys.executable,'-IB','-m','ipykernel_launcher','-f',
                                 '{connection_file}','--HistoryManager.enabled=False'])), encoding='utf8')
    manager = AsyncKernelManager(kernel_name='sparse-local', transport='ipc', ip=str(home/'bus'),
                                 cache_ports=False, connection_file=str(home/'session.json'))
    for i,label in enumerate(('shell','control','iopub','stdin','hb'),1):
        setattr(manager,label+'_port',i)
    if manager.transport != 'ipc' or manager.cache_ports:
        raise ValueError('Local IPC kernel unavailable')
    client = NotebookClient(book, km=manager, timeout=180, allow_errors=False, record_timing=False)
    try:
        client.execute(cwd=str(ROOT), cleanup_kc=True)
    finally:
        if manager.has_kernel:
            asyncio.run(manager.shutdown_kernel(now=True))
    nbformat.validate(book)
    if before != [(c.cell_type,c.source) for c in book.cells]:
        raise ValueError('Cell sources changed unexpectedly')
    fresh = payload([c for c in book.cells if c.cell_type == 'code'])
    if len(code)!=7 or len(fresh['tables'])!=7 or len(fresh['figures'])!=1:
        raise ValueError('Unexpected notebook structure')
    if fresh['text']!=expected['text'] or fresh['tables']!=expected['tables']:
        raise ValueError('Saved numerical output differs from this run. Check versions and platform.')
    with destination.open('x', encoding='utf8') as f:
        nbformat.write(book, f)
    print('PASS seven code cells in order. Tables and text match stored results.')
    print('Figure byte-identical' if fresh['figures']==expected['figures'] else
          'Figure encoding differs. Inspect its appearance before reuse.')


def main():
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--out',type=Path,required=True,help='New .ipynb file in an existing directory')
    target=p.parse_args().out.absolute()
    if not __debug__:
        p.error('Use Python with assertions enabled')
    if target.exists() or target.is_symlink() or not target.parent.is_dir() or target.suffix!='.ipynb':
        p.error('Choose a new .ipynb file in an existing directory')
    if sys.platform not in ('darwin','linux'):
        p.error('The local IPC helper supports macOS and Linux. Open a copy interactively on other systems.')
    with tempfile.TemporaryDirectory(prefix='stem-',dir='/tmp') as temp:
        execute(target, Path(temp).resolve())


if __name__=='__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, ImportError, AssertionError) as exc:
        print('Notebook verification incomplete.',str(exc),file=sys.stderr)
        raise SystemExit(2)
