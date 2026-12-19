"""Export the all-zone-axes model of Kikuchi_GaAs_all_zone_axes.ipynb into gui/axes_data.js.

    python gui/net/export_axes.py PATCHES.npz CNN.pt

1. The master pattern for all beam directions is built from the abTEM patches exactly as in the notebook
   (section 5, build_master; needs scipy). It is symmetric, so only its lower triangle is stored, in 8 bits.
2. The CNN (section 7) is stored with every batch norm folded into the convolution before it, so the browser
   needs only convolutions with a bias. Weights in 16 bits (or 8 bits per output channel with --int8).
"""
import base64, hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'axes_data.js')
LO, HI = -3.5, 8.0                  # master range stored in 8 bits (the built master spans -3.48 .. 8)
EXPECTED = [((24, 1, 5, 7), (2, 2)), ((48, 24, 3, 5), (2, 2)), ((96, 48, 3, 5), (2, 2)), ((160, 96, 3, 5), (1, 1)),
            ((192, 160, 3, 5), (3, 2)), ((256, 192, 1, 5), (1, 1)), ((320, 256, 1, 5), (1, 1))]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def b64(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def master_triangle(face):
    n = face.shape[0]; i, j = np.tril_indices(n)
    return np.round((np.clip(face[i, j], LO, HI) - LO) / (HI - LO) * 255).astype(np.uint8)


def unpack_triangle(t, n):
    face = np.zeros((n, n), np.float32); i, j = np.tril_indices(n); face[i, j] = face[j, i] = t.astype(np.float32) / 255 * (HI - LO) + LO
    return face


def check(sd):
    """The browser network has a fixed shape: refuse a checkpoint with other layers."""
    for i, (shape, _) in enumerate(EXPECTED):
        w = sd.get(f'f.{i}.c.weight')
        if w is None or tuple(w.shape) != shape or f'f.{i}.c.bias' in sd:
            raise SystemExit(f'layer f.{i}: expected a {shape} convolution without bias, found {None if w is None else tuple(w.shape)}. '
                             'The browser version (gui/orient.js) has to be changed for a network with other layers.')
    if tuple(sd['h.0.weight'].shape) != (512, 640) or sd['h.3.weight'].shape[1] != 512:
        raise SystemExit('the head of the network differs from 640 -> 512 -> classes')


def fold(sd):
    """Batch norm folded into each convolution: returns [(weight, bias, kernel, stride)] and the head."""
    layers = []
    for i, (shape, stride) in enumerate(EXPECTED):
        W = sd[f'f.{i}.c.weight'].astype(np.float64)
        g, b, m, v = (sd[f'f.{i}.b.{k}'].astype(np.float64) for k in ('weight', 'bias', 'running_mean', 'running_var'))
        s = g / np.sqrt(v + 1e-5)
        layers.append((W * s[:, None, None, None], b - m * s, shape[2:], stride))
    head = [(sd['h.0.weight'].astype(np.float64), sd['h.0.bias'].astype(np.float64)), (sd['h.3.weight'].astype(np.float64), sd['h.3.bias'].astype(np.float64))]
    return layers, head


def quantise(W, int8):
    if not int8: return W.astype(np.float16).astype(np.float64), dict(w=b64(W.astype(np.float16)), bits=16)
    flat = W.reshape(W.shape[0], -1); scale = np.abs(flat).max(1) / 127 + 1e-12; q = np.round(flat / scale[:, None]).astype(np.int8)
    return (q * scale[:, None]).reshape(W.shape), dict(w=b64(q), bits=8, scale=scale.astype(np.float32).tolist())


def export_cnn(sd, int8=False):
    check(sd); layers, head = fold(sd); out, used = [], []
    for W, b, k, s in layers:
        Wq, d = quantise(W, int8); out.append(dict(o=W.shape[0], i=W.shape[1], k=list(k), s=list(s), b=b.astype(np.float32).tolist(), **d)); used.append((Wq, b, k, s))
    hq = []
    for W, b in head:
        Wq, d = quantise(W, int8); out.append(dict(o=W.shape[0], i=W.shape[1], fc=True, b=b.astype(np.float32).tolist(), **d)); hq.append((Wq, b))
    return out, (used, hq)


def forward_folded(net, x):
    """numpy forward of the folded network, the same arithmetic as the browser."""
    from scipy.special import erf
    gelu = lambda v: 0.5 * v * (1 + erf(v / math.sqrt(2)))
    layers, head = net; x = np.asarray(x, np.float64)[None]
    for W, b, (kh, kw), s in layers:
        x = np.concatenate([x[..., -(kw // 2):], x, x[..., :kw // 2]], -1) if kw // 2 else x
        x = np.pad(x, ((0, 0), (kh // 2, kh // 2), (0, 0)))
        win = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::s[0], ::s[1]]
        x = gelu(np.einsum('chwij,ocij->ohw', win, W) + b[:, None, None])
    x = x.mean(1); z = np.concatenate([x.max(-1), x.mean(-1)])
    (W0, b0), (W1, b1) = head; return W1 @ gelu(W0 @ z + b0) + b1


def write(patches_path, cnn_path, int8=False, face=None):
    sys.path.insert(0, HERE)
    import axes_ref as A
    from read_pt import load_state_dict
    if face is None: face = A.build_master(np.load(patches_path))
    tri = master_triangle(face); stored = unpack_triangle(tri, face.shape[0])
    print(f'master: {face.shape[0]} x {face.shape[0]} directions per symmetry unit, 8-bit error RMS {np.sqrt(((stored - face)**2).mean()):.4f} (pattern std 1)')
    ck = load_state_dict(cnn_path); sd = ck['net'] if 'net' in ck else ck
    cnn, _ = export_cnn(sd, int8)
    n_w = sum(l['o'] * l['i'] * (l['k'][0] * l['k'][1] if 'k' in l else 1) for l in cnn)
    meta = dict(patches=os.path.basename(patches_path), patches_sha256=sha256(patches_path), network=os.path.basename(cnn_path), network_sha256=sha256(cnn_path),
                trained_steps=len(ck.get('ls', [])), weights=n_w, classes=cnn[-1]['o'])
    data = dict(meta=meta, n=int(face.shape[0]), lo=LO, hi=HI, face=b64(tri), cnn=cnn, rings=24, angles=256, class_step=2.5)
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('// all-zone-axes model of Kikuchi_GaAs_all_zone_axes.ipynb: master pattern (8-bit lower triangle) and CNN (batch norm folded)\n')
        f.write('const AXES=' + json.dumps(data, separators=(',', ':')) + ';\n')
    print(f'wrote {os.path.normpath(OUT)} ({os.path.getsize(OUT) / 1e6:.2f} MB): network {meta["network"]}, {n_w / 1e6:.2f} M weights in {cnn[0]["bits"]} bits')
    return meta


def current():
    """(patches sha, network sha) of the model now in axes_data.js, or (None, None)."""
    if not os.path.exists(OUT): return None, None
    with open(OUT, encoding='utf-8') as f:
        head = f.read(4000)
    meta = json.loads(head[head.index('{"meta":') + 8:head.index('},"n"') + 1])
    return meta.get('patches_sha256'), meta.get('network_sha256')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    write(args[0], args[1], int8='--int8' in sys.argv)
