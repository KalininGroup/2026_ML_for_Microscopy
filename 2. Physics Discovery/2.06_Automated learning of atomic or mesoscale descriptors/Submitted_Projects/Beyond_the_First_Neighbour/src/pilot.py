"""Small, independent feasibility test inspired by the FeSeTe challenge.
Run with Python 3.10+ and NumPy. No download, GPU or notebook stack required.
"""
import argparse
from itertools import product
from time import perf_counter

import numpy as np

GRID = np.array(list(product([0., .15, .30, .45, .60], [-.24, -.12, 0., .12, .24])))
# Opposite displacements give the same spatial mean on a torus, by reindexing.
OFFSETS = [(y, x) for y, x in product(range(-2, 3), repeat=2) if (y, x) > (0, 0)]
N = 30
PITCH = 8


def simulate(params, rng, sweeps=100, anisotropic=False):
    """Independent periodic fixed-composition chains, one final image per chain.

    Choose one site in the top-left 2x2 of each 3x3 tile, with a random
    global shift. No chosen sites interact, so all swaps in a batch have
    additive energy increments. The proposals are independent of the state.
    """
    assert N % 6 == 0
    size = N * N
    b = len(params)
    spins = np.ones((b, size), dtype=np.int8)
    spins[:, round(.45 * size):] = -1
    spins = rng.permuted(spins, axis=1)
    coords = np.arange(size).reshape(N, N)
    starts = coords[::3, ::3].ravel()
    nbr = np.stack([np.roll(coords, d, axis=(0, 1)).ravel() for d in
                    [(0, 1), (1, 0), (0, -1), (-1, 0),
                     (1, 1), (1, -1), (-1, 1), (-1, -1)]], axis=1)
    row = np.arange(b)[:, None]
    base = row * size
    for _ in range(18 * sweeps):  # 18 batches of N^2/18 swap attempts
        shift = rng.integers(0, 3, (2, b, 1))
        jitter = rng.integers(0, 2, (2, b, len(starts)))
        y, x = shift + jitter
        sites = ((starts // N + y) % N) * N + (starts % N + x) % N
        i, j = np.split(rng.permuted(sites, axis=1), 2, axis=1)
        a, c = spins[row, i], spins[row, j]
        # H/kT = sum w * [unlike]. Swapping changes only the two local fields.
        diff = spins.ravel()[nbr[i] + base[..., None]] - spins.ravel()[nbr[j] + base[..., None]]
        if anisotropic:
            field = (params[:, :1] * diff[:, :, :4:2].sum(2)
                     + params[:, 1:] * diff[:, :, 1:4:2].sum(2))
        else:
            field = (params[:, :1] * diff[:, :, :4].sum(2)
                     + params[:, 1:] * diff[:, :, 4:].sum(2))
        de = (a - c) * .5 * field
        take = rng.random(de.shape) < np.exp(-de)
        spins[row, i] = np.where(take, c, a)
        spins[row, j] = np.where(take, a, c)
    assert np.all((spins > 0).sum(1) == round(.45 * size))
    return spins.reshape(b, N, N)


def physics(s):
    """12 bins via center, count of bright neighbors, ring changes."""
    ring = np.stack([np.roll(s, d, (1, 2)) for d in
                     [(1, 0), (0, -1), (-1, 0), (0, 1)]], axis=-1)
    count = (ring > 0).sum(-1)
    changes = (ring != np.roll(ring, 1, axis=-1)).sum(-1)
    codes = 6 * (s > 0) + count + (count > 2) + (changes == 4)
    hist = np.stack([(codes == k).mean((1, 2)) for k in range(12)], axis=1)
    # Fractions of unlike axial and diagonal bonds from the 12 bins alone.
    axial = np.array([0, 1, 2, 2, 3, 4])
    weights = np.stack([np.r_[axial, 4 - axial], np.tile([0, 2, 2, 4, 2, 0], 2)], axis=1) / 4
    recovered = hist @ weights
    direct = np.stack([(s != np.roll(s, d, (1, 2))).mean((1, 2))
                       for d in [(1, 0), (0, 1), (1, 1), (1, -1)]], axis=1)
    np.testing.assert_allclose(recovered, direct.reshape(len(s), 2, 2).mean(2), atol=1e-12)
    return hist, recovered


def render(s, rng, noise):
    """Notebook-style STM with periodic Gaussian peaks (truncated at 8 pixels)."""
    p = PITCH
    amp = np.where(s > 0, 1.25, .70) * rng.normal(1., .04, s.shape)
    r = np.arange(N * p)
    dist = (r[:, None] - (r[::p] + p // 2) + len(r) // 2) % len(r) - len(r) // 2
    kernel = np.exp(-.5 * (dist / 1.25) ** 2) * (np.abs(dist) <= p)
    image = kernel @ amp @ kernel.T
    phase = 2 * np.pi * r / len(r)
    image += .12 * (np.sin(1.1 * phase) + .7 * np.cos(.8 * phase[:, None]))
    image += rng.normal(0., noise, image.shape)
    image -= image.min((1, 2), keepdims=True)
    return image / image.max((1, 2), keepdims=True)


def tiles(images):
    p = PITCH
    t = images.reshape(-1, N, p, N, p).transpose(0, 1, 3, 2, 4)
    return t - t.mean((3, 4), keepdims=True)


def project(t, template):
    """Project registered cells onto a learned mean spot."""
    z = np.einsum('bijuv,uv->bij', t, template)
    z -= z.mean((1, 2), keepdims=True)
    z /= z.std((1, 2), keepdims=True)
    return z


def correlations(z):
    return np.stack([(z * np.roll(z, d, (1, 2))).mean((1, 2)) for d in OFFSETS], axis=1)


def conditional_weights(z):
    """Predict a masked center linearly from all 24 surrounding intensities.

    The normal equations for a periodic field depend only on relative
    displacements. FFT avoids materializing a patch matrix for each image.
    """
    both = np.r_[OFFSETS, -np.array(OFFSETS)]
    diffs = both[:, None, :] - both[None, :, :]
    cov = np.fft.ifft2(abs(np.fft.fft2(z))**2).real / N**2
    rhs = cov[:, both[:, 0], both[:, 1]]
    gram = cov[:, diffs[:, :, 0], diffs[:, :, 1]]
    weights = np.linalg.solve(gram + .01 * np.eye(len(both)), rhs[..., None])[..., 0]
    return weights.reshape(len(z), 2, -1).mean(1)


def fit_modes(z, rng):
    """Select modes against spatial shuffles of the same training images."""
    def centered(matrix):
        return matrix - matrix.mean(0)

    null = []
    for _ in range(50):
        shuffled = rng.permuted(z.reshape(len(z), -1), axis=1).reshape(z.shape)
        null.append([np.linalg.svd(centered(fn(shuffled)), compute_uv=False)[0]
                     for fn in (correlations, conditional_weights)])
    # Exploratory safety margin. Shuffling removes even weak correlations,
    # which can otherwise cause an extra, unstable mode to clear the cutoff.
    cutoffs = 1.25 * np.quantile(null, .95, axis=0)
    modes = []
    for fn, cutoff in zip((correlations, conditional_weights), cutoffs):
        x = centered(fn(z))
        _, sv, vt = np.linalg.svd(x, full_matrices=False)
        rank = int((sv > cutoff).sum())
        print(fn.__name__, 'singular values', sv[:5].round(3),
              'shuffle cutoff', round(float(cutoff), 3), 'rank', rank)
        print('Loadings', vt[:rank].round(2))
        modes.append(vt[:rank].T)
    return modes


def score(name, features, n_ref, n_test, grid, hist=False):
    f = features.reshape(-1, len(grid), features.shape[-1])
    lib = f[-n_test-n_ref:-n_test].mean(0)
    tests = f[-n_test:].reshape(-1, features.shape[-1])
    if hist:  # Hellinger and statistical angle have the same ordering
        tests, lib = np.sqrt(tests), np.sqrt(lib)
    d = np.linalg.norm(tests[:, None] - lib, axis=2)
    truth = np.tile(grid, (n_test, 1))
    err = np.abs(grid[d.argmin(1)] - truth)
    print(f'{name:25} {err[:,0].mean():7.4f} {err[:,1].mean():7.4f} {(err.sum(1)==0).mean():7.1%}')


def main(seed=87, sweeps=100, anisotropic=False):
    n_fit, n_ref, n_test = 6, 6, 10
    grid = np.array(list(product(np.unique(GRID[:, 0]), repeat=2))) if anisotropic else GRID
    split = n_fit * len(grid)
    rng = np.random.default_rng(seed)
    start = perf_counter()
    s = np.concatenate([simulate(grid, rng, sweeps, anisotropic) for _ in range(n_fit + n_ref + n_test)])
    hist, bonds = physics(s)
    print(f'{len(s)} lattices, both bond count identities passed. MC + checks {perf_counter()-start:.1f}s')
    for noise in (.12, .30):
        rr = np.random.default_rng(seed ^ 100)
        batches = (tiles(render(batch, rr, noise)) for batch in np.split(s, n_fit + n_ref + n_test))
        train = np.concatenate([next(batches) for _ in range(n_fit)])
        template = train.mean((0, 1, 2))
        z = np.concatenate([project(train, template)] + [project(t, template) for t in batches])
        features = correlations(z)
        image_hist, _ = physics(np.where(z > 0, 1, -1))
        print('Noise', noise)
        print('Offsets (row, col)', OFFSETS)
        basis, learned = fit_modes(z[:split], np.random.default_rng(10))
        labels = 'wx  MAE wy' if anisotropic else 'w1  MAE w2'
        print(f'Method                     MAE {labels}   exact')
        score('True lattice 12 bins', hist, n_ref, n_test, grid, hist=True)
        if not anisotropic:
            score('True lattice two bonds', bonds, n_ref, n_test, grid)
        score('Image threshold 12 bins', image_hist, n_ref, n_test, grid, hist=True)
        # Comparison given the correct interaction geometry, same image signal.
        x, y = (features[:, OFFSETS.index(offset)] for offset in [(0, 1), (1, 0)])
        diagonal = features[:, [OFFSETS.index((1, i)) for i in (-1, 1)]].mean(1)
        known = (x, y) if anisotropic else ((x + y) / 2, diagonal)
        score('Image known geometry', np.column_stack(known), n_ref, n_test, grid)
        score('Image all offsets', features, n_ref, n_test, grid)
        score('Image conditional weights', conditional_weights(z), n_ref, n_test, grid)
        if basis.shape[1]:
            score('Image PCA', features @ basis, n_ref, n_test, grid)
        if learned.shape[1]:
            score('Image learned offsets', features @ learned, n_ref, n_test, grid)
            # D4 is used only here, on the extracted site arrays. Compare the
            # same image transformed vs. fresh chains at the same parameters.
            test = z[-n_test * len(grid):]
            f = features[-len(test):] @ learned
            changes = [np.linalg.norm(correlations(np.rot90(view, k, (1, 2))) @ learned - f, axis=1)
                       for view in [test, test[:, :, ::-1]] for k in range(4)
                       if view is not test or k != 0]
            repeat = np.linalg.norm(f - np.roll(f, len(grid), axis=0), axis=1)
            print(f'Mean transformed / same-setting replicate distance: {np.mean(changes)/repeat.mean():.3f}')
    print(f'Total {perf_counter()-start:.1f}s')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=87)
    parser.add_argument('--sweeps', type=int, default=100)
    parser.add_argument('--anisotropic', action='store_true', help='Replace axial/diagonal by horizontal/vertical penalties')
    main(**vars(parser.parse_args()))
