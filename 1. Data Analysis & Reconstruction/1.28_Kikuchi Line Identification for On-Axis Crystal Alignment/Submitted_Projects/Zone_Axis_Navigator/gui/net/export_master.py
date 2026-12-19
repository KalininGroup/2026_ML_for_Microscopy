"""Put a master pattern from the notebook's .npz into the page (the "master" field of gui/data.js).

    python gui/net/export_master.py [masters.npz] [key]       (defaults: ../../kikuchi_masters.npz, gaas)

The notebook (section 3) stores each abTEM master pattern at half resolution (561 x 561, +-0.28 rad around [110]),
doubles it back to 1121 x 1121 and applies the same band-pass as to the camera images. This does the same with
numpy only (scipy's gaussian_filter, mode "reflect", truncate 4, rebuilt here), then keeps every second point
and stores the result as 8 bits over -4..4, the form the page decodes.
"""
import base64, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data.js')

STEP, HALF = 5e-4, .28                                    # notebook's master grid (rad)
KV, TIF_SCALE = 300, 20 / 52                               # notebook settings: kV, 1/nm per camera pixel
V = KV * 1e3; LAM = 1.226426 / np.sqrt(V * (1 + 0.97847e-6 * V)); K = TIF_SCALE * LAM   # radians per camera pixel


def gauss1d(a, sigma, axis):
    r = int(4 * sigma + .5); x = np.arange(-r, r + 1); w = np.exp(-.5 * (x / sigma) ** 2); w /= w.sum()
    a = np.moveaxis(a, axis, -1); p = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(r, r)], mode='symmetric')   # numpy "symmetric" = scipy "reflect"
    out = np.zeros_like(a, dtype=np.float64)
    for i, wi in enumerate(w): out += wi * p[..., i:i + a.shape[-1]]
    return np.moveaxis(out, -1, axis)


def gauss(a, sigma): return gauss1d(gauss1d(a, sigma, 0), sigma, 1)


def zoom2(m):                                              # scipy.ndimage.zoom(order=1) from n to 2n-1 points: corners kept, midpoints added
    n = m.shape[0]; out = np.zeros((2 * n - 1, 2 * n - 1))
    out[::2, ::2] = m; out[1::2, ::2] = (m[:-1] + m[1:]) / 2; out[:, 1::2] = (out[:, :-2:2] + out[:, 2::2]) / 2
    return out


def page_master(npz, key='gaas'):
    z = np.load(npz, allow_pickle=False)
    if key not in z.files: raise SystemExit(f'{npz} has no "{key}" master; it holds {z.files}')
    m = z[key].astype(np.float64)
    if m.shape != (561, 561): raise SystemExit(f'{npz}[{key}] is {m.shape}; the page expects 561 x 561 over +-{HALF} rad (the notebook\'s format)')
    P = zoom2(m); ax = np.arange(-HALF, HALF + STEP / 2, STEP); GX, GY = np.meshgrid(ax, ax)
    f = K / STEP; G = gauss(P, 1.5 * f); G = G - gauss(G, 14 * f); G /= G[np.hypot(GX, GY) < .2].std()
    return G[::2, ::2]


def encode(G): return base64.b64encode(np.round((np.clip(G, -4, 4) + 4) / 8 * 255).astype(np.uint8).tobytes()).decode()


def read_data():
    s = open(DATA, encoding='utf-8').read().strip()
    return json.loads(re.sub(r'^const DATA=', '', s).rstrip(';'))


def write(npz, key='gaas', quiet=False):
    D = read_data(); old = np.frombuffer(base64.b64decode(D['master']), np.uint8).astype(np.float64)
    G = page_master(npz, key); D['master'] = encode(G); D['size'] = G.shape[0]; D['half'] = HALF
    new = np.frombuffer(base64.b64decode(D['master']), np.uint8).astype(np.float64)
    with open(DATA, 'w', encoding='utf-8', newline='\n') as f: f.write('const DATA=' + json.dumps(D, ensure_ascii=False) + ';\n')
    c = np.corrcoef(old, new)[0, 1] if old.size == new.size else float('nan')
    if not quiet: print(f'master pattern from {os.path.basename(npz)} [{key}] -> data.js (correlation with the previous one {c:.4f})')
    return c


if __name__ == '__main__':
    a = sys.argv[1:]
    write(a[0] if a else os.path.join(HERE, '..', '..', 'kikuchi_masters.npz'), a[1] if len(a) > 1 else 'gaas')
