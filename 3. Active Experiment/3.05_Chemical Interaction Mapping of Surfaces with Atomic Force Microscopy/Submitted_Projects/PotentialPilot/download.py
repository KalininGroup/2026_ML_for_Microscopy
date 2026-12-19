"""Fetch the published, immutable Zenodo input. No authentication required."""
import hashlib
from pathlib import Path
import time
from urllib.request import Request, urlopen

name = 'CoPc_Current_FrequencyShift_clean.h5'
target = Path('_tmp/verified')/name
part = target.with_suffix('.h5.part')
sha = '441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398'
size = 286240479


def verify(path):
    with path.open('rb') as f:
        if path.stat().st_size!=size or hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError(f'Check size and SHA256 of {path}. Existing file preserved.')


if __name__=='__main__':
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        for attempt in range(8):
            start = part.stat().st_size if part.exists() else 0
            if start>=size:
                break
            try:
                url = f'https://zenodo.org/api/records/25105350/files/{name}/content'
                with urlopen(Request(url,headers={'Range':f'bytes={start}-'}),timeout=60) as r:
                    if r.status==206:
                        if not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                            raise ValueError('Unexpected range')
                    elif start or r.status!=200:
                        raise ValueError('Server did not support resume')
                    with part.open('ab') as f:
                        while chunk:=r.read(262144):
                            f.write(chunk)
            except OSError as exc:
                print(exc,flush=True)
                time.sleep(2+attempt)
        verify(part)
        part.replace(target)
    verify(target)
    print('SHA256 verified',target)
