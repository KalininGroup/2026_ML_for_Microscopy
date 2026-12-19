import json,os,sys,urllib.request,time
from concurrent.futures import ThreadPoolExecutor
fs=json.load(open('d11/files.json'))
fs.sort(key=lambda o:(o['path'].endswith('.tiff'),o['path']))
def get(o):
    dst='d11/data'+o['path']
    os.makedirs(os.path.dirname(dst),exist_ok=True)
    if os.path.exists(dst) and os.path.getsize(dst)==o['size']: return 0
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(o['url'],headers={'User-Agent':'Mozilla/5.0'}),timeout=120) as r: b=r.read()
            if len(b)==o['size']:
                open(dst,'wb').write(b); return len(b)
        except Exception as e: err=e
        time.sleep(1)
    print('FAIL',o['path'],err,flush=True); return -1
t=time.time()
with ThreadPoolExecutor(12) as ex: r=list(ex.map(get,fs))
print('ok',sum(1 for x in r if x>=0),'fail',sum(1 for x in r if x<0),'bytes',sum(x for x in r if x>0),'sec %.1f'%(time.time()-t))
