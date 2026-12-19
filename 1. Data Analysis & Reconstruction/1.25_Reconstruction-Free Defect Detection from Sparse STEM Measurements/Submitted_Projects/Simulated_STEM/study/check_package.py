"""Verify the delivered study inventory and stored results using the standard library."""
from pathlib import Path
import hashlib, json, sys, subprocess, csv
D=Path(__file__).resolve().parent
def check():
    if not __debug__:raise SystemExit('Use Python without -O.')
    refs={}
    for l in (D/'PACKAGE.sha256').read_text(encoding='utf-8').splitlines():
        sig,n=l.split('  ',1)
        p=D/n
        if p.resolve()!=p or not p.is_file() or not p.is_relative_to(D) or n in refs:raise ValueError('Missing or ambiguous file '+n)
        with p.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sig:raise ValueError('Content changed in '+n)
        refs[n]=sig
    assert 'check_package.py' in refs and 'README.md' in refs and 'RESULTS.html' in refs
    prod=[p for p in refs if p.endswith('.ipynb')]
    assert len(prod)==1
    nb=json.loads((D/prod[0]).read_bytes())
    c=[v for v in nb['cells'] if v['cell_type']=='code']
    assert [v['execution_count'] for v in c]==[1,7,2,3,4,5,6]
    assert 'cnn/emseek.csv' in ''.join(c[1]['source'])
    assert all(v.get('outputs') for v in c)
    assert all(o['output_type']!='error' for v in c for o in v['outputs'])
    print('Matched',len(refs),'files and checked',len(c),'saved notebook cells.',flush=True)
    cmd=['verify.py']
    r=subprocess.run([sys.executable,'-IBS',*cmd],cwd=D/'evidence/recovery',capture_output=True,text=True,timeout=25)
    if r.returncode:raise RuntimeError(r.stderr[-800:])
    print('The aggregate comparison passed its numerical checks. No new scientific evaluation was run.')
if __name__=='__main__':check()
