"""Offline check for the convergence and defocus study. NumPy and SciPy only, no abTEM and no GPU.
Confirms the protocol lock and the render hashes, then rebuilds results.json from the saved planes byte for byte.
Usage: python -E -B verify.py"""
import json,hashlib,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent;H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
L=json.loads((here/'protocol.lock.json').read_text())
for n,h in L['sha256'].items():assert H(here/n)==h,n
R=json.loads((here/'renders.sha256.json').read_text())
for n,h in R.items():assert H(here/n)==h,n
print('protocol lock and %d render hashes match'%len(R))
g=json.loads((here/'gate.json').read_text());assert g['passed'] and g['max_abs_diff']<=g['tolerance'];print('gate as recorded at render time (not recomputed here): zero defocus matched the saved render within %.1e'%g['max_abs_diff'])
before=H(here/'results.json');B=(here/'results.json').read_bytes();r=subprocess.run([sys.executable,'-E','-B','analyze.py'],cwd=here,capture_output=True,text=True);assert r.returncode==0,r.stderr[-800:]
a=(here/'results.json').read_bytes();(here/'results.json').write_bytes(B);assert a.replace(b'\r\n',b'\n')==B.replace(b'\r\n',b'\n'),'results.json changed on recomputation; the stored file was put back';print('results.json reproduced from the saved planes');print(r.stdout.strip())
