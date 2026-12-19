import sys; sys.path.insert(0,'shared')
import ctf_tune as T
from multiprocessing import Pool
if __name__=='__main__':
    with Pool(20) as p:
        for s in (2,1):
            for hp in [{"kmax":0.55},{"kmax":0.62},{"kmax":0.75}]:
                if s==1 and hp["kmax"]==0.55: continue
                print('seed',s,hp,T.run(s,99,hp,p)[0],flush=True)
