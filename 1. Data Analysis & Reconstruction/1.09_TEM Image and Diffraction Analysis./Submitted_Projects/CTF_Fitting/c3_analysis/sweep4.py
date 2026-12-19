import sys; sys.path.insert(0,'shared')
import ctf_tune as T
from multiprocessing import Pool
if __name__=='__main__':
    with Pool(20) as p:
        for hp in [{"kmax":0.53},{"kmax":0.55},{"kmax":0.5,"wk":1.0},{"kmax":0.5,"wk":2.0},{"kmax":0.5,"kmin":0.02}]:
            print('seed1',hp,T.run(1,99,hp,p)[0],flush=True)
        for hp in [{},{"kmax":0.5},{"kmax":0.53}]:
            print('seed2',hp,T.run(2,99,hp,p)[0],flush=True)
