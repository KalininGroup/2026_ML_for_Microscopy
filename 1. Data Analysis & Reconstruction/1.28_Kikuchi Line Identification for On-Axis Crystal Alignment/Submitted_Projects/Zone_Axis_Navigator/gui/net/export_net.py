"""Export the notebook's neural network (../kikuchi_cnn.pt) for the browser: gui/netw.js

    python gui/net/export_net.py [weights.pt] [--bits 8|16]       (default: ../../kikuchi_cnn.pt)

Usually run by gui/build.py, which takes the file name from gui/sources.json.

Batch-norm layers are folded into the convolutions before export. No torch is needed.
"""
import base64, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_pt import load_state_dict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', 'kikuchi_cnn.pt')
OUT = os.path.join(HERE, '..', 'netw.js')
# the network of the notebook (section 5): conv-BN-ReLU blocks, then two linear layers
CONVS = [(0, 1, 2), (3, 4, 2), (6, 7, 1), (9, 10, 2), (12, 13, 1)]   # (conv index, batch-norm index, stride)
LINEARS = [16, 18]


def check(sd, src):
    want = {f'{c}.weight' for c, _, _ in CONVS} | {f'{l}.{p}' for l in LINEARS for p in ('weight', 'bias')}
    want |= {f'{b}.{p}' for _, b, _ in CONVS for p in ('weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked')}
    if set(sd) != want or sd['0.weight'].shape[1] != 1 or sd[f'{LINEARS[-1]}.weight'].shape[0] != 4:
        raise SystemExit(f'{os.path.basename(src)} is not the network of the notebook\'s section 5 (layers differ: missing {sorted(want - set(sd))[:6]}, '
                         f'extra {sorted(set(sd) - want)[:6]}). Its layer list must be copied into CONVS/LINEARS here and into gui/nn.js.')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def layers(sd, eps=1e-5):
    out = []
    for c, b, s in CONVS:
        w = sd[f'{c}.weight'].astype(np.float64); g = sd[f'{b}.weight'] / np.sqrt(sd[f'{b}.running_var'] + eps)
        out.append(dict(type='conv', o=w.shape[0], i=w.shape[1], k=w.shape[2], s=s, w=(w * g[:, None, None, None]).astype(np.float32),
                        b=(sd[f'{b}.bias'] - sd[f'{b}.running_mean'] * g).astype(np.float32), relu=True))
    for n, l in enumerate(LINEARS):
        w = sd[f'{l}.weight']; out.append(dict(type='fc', o=w.shape[0], i=w.shape[1], w=w.astype(np.float32), b=sd[f'{l}.bias'].astype(np.float32), relu=n < len(LINEARS) - 1))
    return out


def pack(a, bits):
    a = np.ascontiguousarray(a, np.float32)
    if bits == 16: return dict(q=16, d=base64.b64encode(a.astype('<f2').tobytes()).decode())
    rows = a.reshape(a.shape[0], -1); sc = np.abs(rows).max(1) / 127 + 1e-12          # int8, one scale per output channel
    q = np.clip(np.round(rows / sc[:, None]), -127, 127).astype(np.int8)
    return dict(q=8, d=base64.b64encode(q.tobytes()).decode(), sc=base64.b64encode(sc.astype('<f4').tobytes()).decode())


def unpack(p, shape):
    if p['q'] == 16: return np.frombuffer(base64.b64decode(p['d']), '<f2').astype(np.float32).reshape(shape)
    q = np.frombuffer(base64.b64decode(p['d']), np.int8).astype(np.float32).reshape(shape[0], -1)
    return (q * np.frombuffer(base64.b64decode(p['sc']), '<f4')[:, None]).reshape(shape)


def export(src=SRC, bits=16, quiet=False):
    sd = load_state_dict(src); check(sd, src); L = layers(sd); js = []
    for l in L:
        e = {k: v for k, v in l.items() if k not in ('w', 'b')}; e['w'] = pack(l['w'], bits); e['b'] = base64.b64encode(l['b'].astype('<f4').tobytes()).decode(); js.append(e)
    meta = dict(source=os.path.basename(src), sha256=sha256(src), np=84, pxs=3, r0=2, r1=4, bin=8, out='tilt x, tilt y (deg, camera frame) = 2*q[0:2]; sigma = exp(clamp(q[2:4],-8,5)/2)')
    text = '// The neural network of the notebook (section 5), exported by gui/net/export_net.py. Batch norm is folded in.\nconst NETW=' + json.dumps(dict(meta=meta, layers=js), separators=(',', ':')) + ';\n'
    open(OUT, 'w', encoding='utf-8', newline='\n').write(text)
    if not quiet: print(f'network from {os.path.basename(src)} -> netw.js ({len(text) / 1e6:.2f} MB, {bits}-bit weights, {sum(l["w"].size + l["b"].size for l in L) / 1e6:.3f} M parameters)')


def current():
    """source file name and sha256 recorded in netw.js"""
    if not os.path.exists(OUT): return None, None
    head = open(OUT, encoding='utf-8').read(400); m = json.loads('{' + head[head.index('"meta":') + 7:].split('}', 1)[0].split('{', 1)[1] + '}')
    return m.get('source'), m.get('sha256')


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--') and not x.isdigit()]
    export(a[0] if a else SRC, int(sys.argv[sys.argv.index('--bits') + 1]) if '--bits' in sys.argv else 16)
