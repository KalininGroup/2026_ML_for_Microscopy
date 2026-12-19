"""Source acquisition for the 1.18 study. Francisco Angulo de Lafuente, MIT.
The official checksum is verified BEFORE deserializing. No disk-sized raw copy needed.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, shutil, sys, time
from collections import deque
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from atoms_challenge.data import save_dataset, split_for_group, to_xy, read_manifest
from atoms_challenge.sources import SOURCES
from atoms_challenge.restricted_pickle import load
from atoms_challenge.download import verify

DOI = "10.5281/zenodo.10887716"
EXPERIMENTAL_SHA = "c11a23a3a7a8b0e3222383fa601888428cdbdcf9638855d3fadd3e17c5f61280"
class Consume(io.RawIOBase):
    """Free verified blocks as the restricted importer consumes them."""
    def __init__(self, chunks):
        self.items = chunks
    def readable(self):
        return True
    def readinto(self, b):
        if not self.items:
            return 0
        part = self.items.popleft()
        n = min(len(part), len(b))
        b[:n] = part[:n]
        if len(part)>n:
            self.items.appendleft(part[n:])
        return n

def fetch_verified(kind, source=None):
    s = SOURCES[kind]
    url = 'https://zenodo.org/records/10887716/files/' + s['file'] + '?download=1'
    blocks=deque()
    md5=hashlib.md5()
    sha=hashlib.sha256()
    size=0
    def add(chunk):
        nonlocal size
        size+=len(chunk)
        if size>s['bytes']:
            raise ValueError('Unexpected response length')
        md5.update(chunk)
        sha.update(chunk)
        blocks.append(memoryview(chunk))
    if source:
        verify(source,s)
        with open(source,'rb') as f:
            while c:=f.read(4*1024**2):
                add(c)
    else:
        chunk=16*1024**2
        while size<s['bytes']:
            stop=min(size+chunk,s['bytes'])-1
            for attempt in range(6):
                try:
                    req=Request(url,headers={'Range':f'bytes={size}-{stop}', 'User-Agent':'MicHack3-118/1.0 science-reproduction','Accept-Encoding':'identity'})
                    with urlopen(req, timeout=160) as r:
                        if r.status==200 and size==0:
                            while b:=r.read(4*1024**2):
                                add(b)
                            if size!=s['bytes']:
                                raise OSError('Incomplete full response')
                        else:
                            if r.status!=206 or r.headers.get('Content-Range')!=f"bytes {size}-{stop}/{s['bytes']}":
                                raise ValueError('Range mismatch')
                            b=r.read(stop-size+2)
                            if len(b)!=stop-size+1:
                                raise OSError('Short range')
                            add(b)
                    print('source',kind,size,s['bytes'],flush=True)
                    break
                except (TimeoutError,OSError) as exc:
                    print('retry',attempt+1,type(exc).__name__,getattr(exc,'code',None),flush=True)
                    if attempt==5: raise
                    time.sleep(2**(attempt+1))
    if size != s['bytes'] or md5.hexdigest()!=s['md5']:
        raise ValueError('Source length or pinned MD5 mismatch')
    stamp={'file':s['file'],'url':url,'bytes':size,'md5':md5.hexdigest(),'sha256':sha.hexdigest()}
    if kind=='experimental' and stamp['sha256']!=EXPERIMENTAL_SHA:
        raise ValueError('Experimental SHA-256 mismatch')
    if kind=='ladder' and stamp['sha256']!='eecde97f5452d8772351fa18cd06f34bcc57911f3ca47ff95066319222444c58':
        raise ValueError('Ladder SHA-256 mismatch')
    return blocks,stamp

def prepare(kind, dest, source=None):
    dest=Path(dest)
    folder=dest/kind
    if (folder/'manifest.csv').exists():
        raise FileExistsError('Refusing to overwrite an existing manifest')
    dest.mkdir(exist_ok=True,parents=True)
    if kind=='ladder' and shutil.disk_usage(dest).free < 650_000_000:
        raise RuntimeError('Insufficient free space for prepared image set')
    blocks,stamp=fetch_verified(kind,source)
    print(json.dumps(stamp),flush=True)
    with io.BufferedReader(Consume(blocks),buffer_size=256*1024) as f:
        d=load(f,allow_pandas=(kind=='ladder'))
    assert len(d['images'])==(500 if kind=='ladder' else 10)
    def samples():
        for i in range(30 if kind=='ladder' else 0,len(d['images'])):
            group=f'particlelocseg-{kind}-{i:05d}'
            if kind=='experimental':
                img=d['images'][i]
                xy=to_xy(d['points'][i],np.asarray(img).shape,'row-col')
                variants=[('original',img)]
                split='test'
                domain='experimental'
            else:
                base=np.asarray(d['images'][i])
                frame=d['dataframes'][i]
                xy=to_xy(np.column_stack([frame['x'],frame['y']]),base.shape,'fraction-xy')
                variants=[(f'noise-{j:02d}',a) for j,a in enumerate(d['benchmark_sets'][i])]
                assert len(variants)==12
                split=split_for_group(group)
                domain='procedural-synthetic'
            for lvl,img in variants:
                yield dict(image_id=f'{group}-{lvl}', image=img, xy=xy,group_id=group,
                           split=split,domain=domain,noise_level=lvl,pixel_size_nm='',source='doi:'+DOI)
    save_dataset(samples(),folder,{'dataset':'ParticleLocSeg','kind':kind,'license':'CC-BY-4.0','source':stamp,
        'coordinate_order':'xy = column,row in px','transform':'Official NPZ conversion from row-col (experimental) or fractional xy (ladder). Ladder scenes 0 to 29 excluded before use. No labels beyond coordinates.'})
    print('prepared',kind,len(read_manifest(folder)),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('kind',choices=['experimental','ladder'])
    a.add_argument('--dest',default='data')
    a.add_argument('--source',type=Path)
    opt=a.parse_args()
    prepare(opt.kind,opt.dest,opt.source)

