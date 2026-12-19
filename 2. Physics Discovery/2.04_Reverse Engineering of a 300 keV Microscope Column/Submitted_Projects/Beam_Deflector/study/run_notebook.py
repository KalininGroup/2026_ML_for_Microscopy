"""Run the existing, unchanged notebook in a fresh local IPC kernel without publishing outputs."""
from pathlib import Path
import json, os, sys, tempfile, asyncio
from importlib.util import find_spec
ROOT=Path(__file__).resolve().parent


def require_kernel():
    required=('nbformat','nbclient','jupyter_client','ipykernel','ipykernel_launcher','IPython')
    missing=[key for key in required if find_spec(key) is None]
    if missing:raise ImportError(', '.join(missing))


def replay():
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    require_kernel()
    os.umask(0o077)
    for key in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    with tempfile.TemporaryDirectory(prefix='geo-',dir='/tmp') as folder:
        top=Path(folder)
        data=top/'data'
        spec=data/'kernels'/'geometry-local'
        spec.mkdir(parents=True)
        spec.joinpath('kernel.json').write_text(json.dumps(dict(
            display_name='Geometry offline check',language='python',
            argv=[sys.executable,'-IB','-m','ipykernel_launcher','-f','{connection_file}',
                  '--HistoryManager.enabled=False'])))
        os.environ.update(JUPYTER_PATH=str(data),JUPYTER_RUNTIME_DIR=folder,JUPYTER_CONFIG_DIR=folder,
                          IPYTHONDIR=str(top/'ipython'),JUPYTER_DATA_DIR=str(data),PYDEVD_DISABLE_FILE_VALIDATION='1')
        import nbformat
        from jupyter_client import AsyncKernelManager
        from nbclient import NotebookClient
        nb=nbformat.read(ROOT/'geometry.ipynb',as_version=4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type=='code':
                c['execution_count']=None
                c['outputs']=[]
        manager=AsyncKernelManager(kernel_name='geometry-local',transport='ipc',ip=str(top/'k'),
                                   connection_file=str(top/'conn.json'))
        client=NotebookClient(nb,km=manager,timeout=180,allow_errors=False,record_timing=False)
        try:
            client.execute(cwd=str(ROOT),cleanup_kc=True)
            cells=[c for c in nb.cells if c.cell_type=='code']
            if not cells or [c.execution_count for c in cells]!=list(range(1,len(cells)+1)):
                raise RuntimeError('Incomplete notebook execution')
            for cell in cells:
                for output in cell.outputs:
                    if output.output_type=='stream':print(output.text,end='')
            print('Verified',len(cells),'freshly executed code cells.')
        finally:
            if manager.has_kernel:asyncio.run(manager.shutdown_kernel(now=True))


if __name__=='__main__':
    try:replay()
    except ImportError as exc:
        print('Notebook environment incomplete ('+str(exc)+'). '
              'Use CPython 3.12.12 with requirements-notebook.txt as described in README.md. '
              'For the numerical checks alone, run python -IB verify.py with requirements.txt.',
              file=sys.stderr)
        sys.exit(2)
