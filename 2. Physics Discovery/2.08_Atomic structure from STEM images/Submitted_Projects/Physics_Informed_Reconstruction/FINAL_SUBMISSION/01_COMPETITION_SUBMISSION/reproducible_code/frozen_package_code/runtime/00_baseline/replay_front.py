from blind import *
import multiprocessing as mp,traceback
def task(r):
 u=r['token'];p=Path('out')/(u+'.json')
 if p.exists():return
 try:
  st=time.perf_counter();im=np.array(Image.open('images/'+u+'.png'),float);rows,events,img=solve(im)
  a=sorted((v for v in rows if v['method']=='symmetry'),key=lambda v:v['loss'])
  p.with_suffix('.tmp').write_text(js(dict(winner=a[0],lattices=[v['L'] for v in a],runtime=time.perf_counter()-st)));p.with_suffix('.tmp').rename(p)
 except Exception:p.with_suffix('.err').write_text(traceback.format_exc())
if __name__=='__main__':
 with mp.get_context('fork').Pool(8) as pool:
  for n,_ in enumerate(pool.imap_unordered(task,json.load(open('inputs.json'))),1):
   if n%20==0:print(n,flush=True)
