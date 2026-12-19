import sys; sys.path.insert(0,'shared')
import ctf_tune as T
from multiprocessing import Pool
if __name__=='__main__':
    with Pool(20) as p:
        for hp in [{"wk":3.0},{"wk":2.0,"kmax":0.5},{"wk":3.0,"kmax":0.5},{"wk":2.0,"clip_hi":5.0}]:
            print('seed1',hp,T.run(1,99,hp,p)[0],flush=True)
        for hp in [{},{"wk":2.0}]:
            print('seed2',hp,T.run(2,99,hp,p)[0],flush=True)
