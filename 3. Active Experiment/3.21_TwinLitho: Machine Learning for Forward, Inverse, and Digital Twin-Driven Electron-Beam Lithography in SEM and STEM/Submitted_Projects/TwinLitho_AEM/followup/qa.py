"""Run repository checks in an isolated copy. No submitted files are regenerated in place."""
from pathlib import Path
import tempfile,sys,subprocess,shutil,os,zipfile
root=Path(__file__).resolve().parents[1]
def run(args,cwd=root):
    print('>',*args,flush=True)
    s=subprocess.check_output(args,cwd=cwd,text=True)
    print(s.strip(),flush=True)
    return s.strip()
protected='Report.pdf benchmark.csv summary.csv all_scores.csv plans.npz best.pt history.csv baseline.csv train.npz validation.npz TwinLitho_AEM_TU_Darmstadt.zip twinlitho.py twinlitho_workflows.py LICENSE'.split()
def guard():
    assert not run(['git','diff','--stat','78d23ee','--',*protected])
guard()
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'copy'
    shutil.copytree(root,p,ignore=shutil.ignore_patterns('.git','__pycache__','.venv*','test.cjs'))
    py=[sys.executable,'-B']
    if '--full' in sys.argv:
        run(py+['check.py'],p)
    assert 'Verified all 32 scores, 20 plans and both virtual bowtie replays.' in run(py+['verify.py'],p)
    run(py+['build_site.py'],p)
    n,e=run(['node','test.cjs'],p).split()
    assert n=='64' and float(e)<1e-10
    if '--rebuild' in sys.argv:
        shutil.copyfile(p/'index.html',root/'index.html')
    else:
        assert (p/'index.html').read_bytes()==(root/'index.html').read_bytes()
    if '--full' in sys.argv:
        run(py+['followup/check_selection.py'],p)
guard()
