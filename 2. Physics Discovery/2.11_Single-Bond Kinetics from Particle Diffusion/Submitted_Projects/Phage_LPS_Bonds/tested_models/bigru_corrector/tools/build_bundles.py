"""Dos ZIP separados: entrenamiento sin verdad real y evaluación final."""
from pathlib import Path
import sys
import shutil
import zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from comun import ROOT,read,write,sha,manifest,verify_manifest,code_hash

def build():
    prepared=ROOT/'prepared';evaluation=ROOT/'evaluation_only';verify_manifest(prepared);verify_manifest(evaluation)
    if not (ROOT/'reports/preregistration.json').exists():raise FileNotFoundError('Registrar protocolo primero')
    stage=ROOT/'cache/bundle_stage'
    if stage.exists():shutil.rmtree(stage)
    (stage/'experiment').mkdir(parents=True)
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if any(x in rel.parts for x in ['cache','prepared','artifacts','runs','evaluation_only','__pycache__','.pytest_cache']):continue
        if rel.parts[0]=='reports' and p.name!='preregistration.json':continue
        if p.is_file():
            dest=stage/'experiment'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    shutil.copytree(prepared,stage/'prepared')
    # No target arrays or bonds column are present in the real feature set.
    assert not list((stage/'prepared/real').rglob('y*'))
    write(stage/'manifest.json',manifest(stage))
    artifacts=ROOT/'artifacts';artifacts.mkdir(exist_ok=True)
    outputs=[]
    for name,folder in [('v6_training_bundle.zip',stage),('v6_evaluation_only.zip',evaluation)]:
        dest=artifacts/name;tmp=dest.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for p in sorted(folder.rglob('*')):
                if p.is_file():z.write(p,p.relative_to(folder).as_posix())
        tmp.replace(dest)
        with zipfile.ZipFile(dest) as z:
            if z.testzip() is not None:raise ValueError('ZIP corrupto')
        outputs.append(dict(file=name,bytes=dest.stat().st_size,sha256=sha(dest)))
    write(artifacts/'bundles.json',dict(code=code_hash(),bundles=outputs,real_bonds_in_training_bundle=False))
    return outputs

if __name__=='__main__':print(build())
