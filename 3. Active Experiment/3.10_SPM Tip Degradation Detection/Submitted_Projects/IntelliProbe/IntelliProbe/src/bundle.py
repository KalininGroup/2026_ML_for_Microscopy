"""Relative-path runtime model manifest for the frozen IntelliProbe ensemble."""
import json,hashlib
from pathlib import Path
from integrated_detector import load_models,PATHS,ROOT
from fusion import load_native
from threadpoolctl import threadpool_limits

NATIVE=('native_original.joblib','native_stress.joblib','texture.pt')
MANIFEST=ROOT/'models'/'model_manifest.json'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()

def read_manifest(verify=True):
    if not MANIFEST.is_file():raise FileNotFoundError('The fitted model manifest is missing. Obtain the complete IntelliProbe release.')
    manifest=json.loads(MANIFEST.read_text())
    expected=set(PATHS)|{'rescue','native_original','native_stress','texture'}
    if set(manifest['files'])!=expected:raise ValueError('Frozen model manifest incomplete')
    paths={}
    for k,r in manifest['files'].items():
        p=(ROOT/r['path']).resolve()
        if ROOT.resolve() not in p.parents or not p.is_file():raise FileNotFoundError(p)
        if verify and digest(p)!=r['sha256']:raise ValueError('Weight checksum mismatch: '+k)
        paths[k]=p
    return paths

def load(verify=True):
    paths=read_manifest(verify)
    with threadpool_limits(limits=1):
        models=load_models(ROOT,{k:str(v) for k,v in paths.items() if k in PATHS or k=='rescue'},True)
        native=load_native([paths[k] for k in ('native_original','native_stress','texture')])
    return models,native


def use_cumulative():
    policy=ROOT/"models"/"alarm_policy.json"
    return bool(json.loads(policy.read_text()).get("cumulative",False)) if policy.is_file() else False
