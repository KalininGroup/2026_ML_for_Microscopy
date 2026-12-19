import urllib.request as ur,concurrent.futures,hashlib
from pathlib import Path
w=Path('mdf');w.mkdir(exist_ok=True)
def get(n):
 url='https://data.materialsdatafacility.org/mdf_open/zhang_nrr_stem_v1.1/RawData/ParameterTest/'+n
 fp=w/n
 if not fp.exists():
    with ur.urlopen(url,timeout=140)as f:
        assert f.url.split('/')[2]=='data.materialsdatafacility.org'
        b=f.read(75000000)
        assert 200000<len(b)<75000000 and not b.startswith(b'<html'),(n,len(b))
        if f.headers.get('Content-Length'):assert int(f.headers['Content-Length'])==len(b)
        fp.write_bytes(b)
 print(n,fp.stat().st_size,hashlib.sha256(fp.read_bytes()).hexdigest(),flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(get,['S2.emi','S2_1.ser','S2_2.ser']))
