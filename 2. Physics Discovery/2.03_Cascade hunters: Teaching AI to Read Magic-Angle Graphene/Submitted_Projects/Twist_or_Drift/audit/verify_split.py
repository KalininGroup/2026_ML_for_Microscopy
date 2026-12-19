"""Verify predictions and input bytes against the published 15 December dataset.

Pass a Git checkout of the dataset as --index. GIT_LFS_SKIP_SMUDGE=1 suffices
for this checkout. --data is a separate, populated copy of the dataset.
The optional --online queries the current default branch. Never read test truth.
"""
from pathlib import Path
import argparse, csv, datetime, json, math, hashlib, subprocess, io
import urllib.request

REVISION='1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc'
DATASET='omniscale-ai/cascade-hunters'

def check(root, index, csv_path, online=False):
    def git(*args, **kw):
        return subprocess.check_output(['git','-C',str(index),*args],**kw)
    paths=git('ls-tree','-r','--name-only',REVISION,'--','pseudo/test/').decode().splitlines()
    stamp=git('show','-s','--format=%cI',REVISION).decode().strip()
    assert len(paths)==1200 and len(set(paths))==len(paths)
    if online:
        with urllib.request.urlopen('https://huggingface.co/api/datasets/'+DATASET+'/revision/main',timeout=30) as f:
            repo=json.load(f)
        assert repo['sha']==REVISION, 'The dataset has changed. Check the newly published test split.'
        assert sorted(s['rfilename'] for s in repo['siblings'] if s['rfilename'].startswith('pseudo/test/'))==sorted(paths)
    buf=io.BytesIO(git('cat-file','--batch',input=''.join(REVISION+':'+p+'\n' for p in paths).encode()))
    hashes={}; ids=set()
    for path in paths:
        oid, kind, n = buf.readline().split()
        content = buf.read(int(n))
        assert kind==b'blob' and buf.read(1)==b'\n'
        loaded = (root/path).read_bytes()
        hashes[path]=hashlib.sha256(loaded).hexdigest()
        if path.endswith('.npy'):
            version,digest,size=content.decode().splitlines()
            assert version=='version https://git-lfs.github.com/spec/v1'
            assert size=='size '+str(len(loaded)) and digest=='oid sha256:'+hashes[path], path
        else:
            assert loaded==content and path.endswith('/meta.json'), path
            name=json.loads(content)['id']
            assert name==path.split('/')[2] and name not in ids
            ids.add(name)
    assert len(ids)==240
    assert {p.name for p in (root/'pseudo/test').glob('pe_*') if p.is_dir()}==ids
    columns=['theta','eps','w0w1','theta_sigma','eps_sigma','w0w1_sigma']
    with csv_path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        assert reader.fieldnames==['id']+columns
        rows=list(reader)
    got=[r['id'] for r in rows]
    assert len(rows)==len(set(got))==240 and set(got)==ids
    assert all(len(r)==7 and all(math.isfinite(float(r[c])) for c in columns) for r in rows)
    assert all(all(float(r[c])>0 for c in columns[3:]) for r in rows)
    return dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dataset=DATASET,
                revision=REVISION,published_utc=stamp,checked_remote_main=online,files_verified=len(paths),
                test_ids=len(ids),csv_ids=len(got),duplicates=len(got)-len(set(got)),missing=len(ids-set(got)),
                unknown=len(set(got)-ids),id_set_sha256=hashlib.sha256(('\n'.join(sorted(ids))+'\n').encode()).hexdigest(),
                file_manifest_sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),official_score=None)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--predictions',type=Path,required=True)
    p.add_argument('--online',action='store_true')
    a=p.parse_args()
    print(json.dumps(check(a.data,a.index,a.predictions,a.online),indent=2))
