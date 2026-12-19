"""Regenerate the simulated benchmark stacks (the 384 non-adapted ones) with whatever library the COPY of ResolveFusion holds.
    python -P regen.py <copy of ResolveFusion> <workers>"""
import os, sys, time
from pathlib import Path
rf = Path(sys.argv[1]).resolve(); os.chdir(rf); sys.path.insert(0, str(rf))
import fusion_data as fd
if __name__ == '__main__':
    from multiprocessing import Pool
    items = [(j, rep, False) for j in range(fd.N) for rep in range(2)]; t = time.time()
    with Pool(int(sys.argv[2])) as pool:
        for i, k in enumerate(pool.imap_unordered(fd.task, items)):
            if i % 20 == 0: print(i, len(items), k, round(time.time() - t), 's', flush=True)
    print('DONE', round(time.time() - t), 's')
