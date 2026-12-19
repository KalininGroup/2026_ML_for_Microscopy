from pathlib import Path
import urllib.request as ur,re,json,hashlib
w=Path('independent')
w.mkdir(exist_ok=True)
s=Path('catalog/paradim.html').read_text(encoding='utf8')
u='https://data.paradim.org/doi/mjbn-ym63/'
records=[]
for n in [2,3,5]:
    path=next(l for l in re.findall('href="(.*?)"',s)if l.startswith(f'Figure%20{n}/') and l.endswith('.tif'))
    dst=w/f'f{n}.tif'
    if not dst.exists():
        with ur.urlopen(u+path,timeout=60)as resp:
            assert int(resp.headers.get('Content-Length',0))<600000000
            t=resp.read(600000001)
        assert t[:2]in [b'II',b'MM'] and len(t)<600000000
        dst.write_bytes(t)
    info=dict(file=dst.name,src=u+path,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size)
    print(dst,info['bytes'],flush=True)
    records.append(info)
    (w/'manifest.json').write_text(json.dumps(records,indent=2))
