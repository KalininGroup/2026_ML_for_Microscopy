"""Download the public Wei HDF5 snapshot and fail closed on any mismatch.
J. Wei et al., DOI 10.18126/E73H-3W6N, CC BY 4.0. No account is needed.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import argparse,hashlib,time
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError
from atoms_challenge.prepare import WEI_AUDITED_SHA256 as SHA
URL='https://data.materialsdatafacility.org/foundry/foundry_wei_atom_locating_benchmark_v1.1/wei_atom.h5'
SIZE=233921879
def access(url,headers,timeout):
    return urlopen(Request(url,headers={'User-Agent':'Agnuxo1Lab-reproducible-STEM-study/1.0','Accept-Encoding':'identity',**headers}),timeout=timeout)
def verified(path):
    if path.stat().st_size==SIZE:
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()==SHA:return
    raise ValueError(f'The bytes in {path} differ from the audited source. Keep them separately.')
def download(out):
    if out.exists():
        verified(out)
        print('Existing snapshot verified',SHA)
        return
    folder=out.parent
    folder.mkdir(exist_ok=True,parents=True)
    u=URL
    h=hashlib.sha256()
    n=0
    tmp=out.with_suffix('.h5.partial')
    with tmp.open('xb') as outp:
        while n<SIZE:
            stop=min(SIZE-1,n+16777216-1)
            for attempt in range(4):
                try:
                    with access(u,{'Range':f'bytes={n}-{stop}'},130) as r:
                        if r.status==206:
                            if r.headers.get('Content-Range') not in (f'bytes {n}-{stop}/{SIZE}',f'bytes {n}-{stop}/*'):raise ValueError('Unexpected public response size')
                            b=r.read(stop-n+2)
                            if len(b)!=stop-n+1:raise IOError('Short read')
                        elif n==0 and r.status==200:
                            if 'html' in r.headers.get('Content-Type',''):raise ValueError('HTML response')
                            b=r.read(SIZE+1)
                            if len(b)!=SIZE:raise ValueError('Unverified length')
                        else:raise ValueError('Unexpected response')
                    if n==0 and b[:8]!=b'\x89HDF\r\n\x1a\n':raise ValueError('Expected HDF5')
                    break
                except (OSError,URLError) as exc:
                    if getattr(exc,'code',0) in (401,403,404) or attempt==3:raise
                    time.sleep(2**attempt)
            outp.write(b);h.update(b);n+=len(b)
            print('MDF bytes',n,flush=True)
    if n!=SIZE or h.hexdigest()!=SHA:raise ValueError('Not the audited copy')
    try:
        with access(u,{'Range':f'bytes={SIZE}-{SIZE}'},45) as extra:
            if extra.read(1):raise ValueError('Unexpected trailing bytes')
    except HTTPError as exc:
        if exc.code!=416:raise
    if out.exists():raise FileExistsError('Keep previous copy')
    tmp.rename(out)
    verified(out)
    print('MDF snapshot verified',SHA)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dest',type=Path,default=Path('data/raw/wei_atom.h5'))
    download(ap.parse_args().dest)
