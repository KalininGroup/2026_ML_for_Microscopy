"""The classical rival (classical_rival.py) on the films of second_round_test.py: same films, misalignments, noise, movement and spread of focus; 5 rounds of 16 images, or ROUNDS=9 in the environment.
python rival_thin_film.py FILM CASE...
RIVAL | film | case | error at the start (limit 1) | after each round | images | seconds"""
import sys, time
import numpy as np
import classical_rival as R
import second_round_test as T
from robust_submission import shifts

if __name__ == "__main__":
    film = sys.argv[1]; folder, kw = T.FILMS[film]
    for c in map(int, sys.argv[2:]):
        S = T.Scope(f"{folder}/pot_{c}.npz", c, kw); start = T.err(S.left()); t = time.time(); e, old = [], R._apply
        S.s = np.concatenate([shifts(np.random.default_rng(8000 + 10000 * j + c), **kw) if kw.get("drift") else np.zeros((16, 2)) for j in range(R.ROUNDS)])      # as in Scope: in each round of 16 images the film moves anew
        def hook(tem, p): old(tem, p); e.append(T.err(S.left()))
        R._apply = hook; R.align(S, {"id": "corrector-ronch"}); R._apply = old
        print(f"RIVAL|{film}|{c}|{start:.0f}|{' '.join(f'{x:.2f}' for x in e)}|{S.n}|{time.time() - t:.0f}", flush=True)
