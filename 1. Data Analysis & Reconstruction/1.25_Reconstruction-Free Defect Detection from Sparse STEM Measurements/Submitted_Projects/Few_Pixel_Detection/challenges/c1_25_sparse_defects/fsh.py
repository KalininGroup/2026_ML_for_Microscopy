"""FSHNet (He et al., ICCV 2021), the rebuilding network named by the challenge, on the same pixels as the other methods; then our site detector.

    python fsh.py train STEPS          start from the authors' weights, train on the 60 development images (our random pixels, their loss)
    python fsh.py eval asis|tuned dev|test

The authors' code has no licence, so it is not copied here: the network classes are read at run time from their repository
(FSHNET, default ext/fshnet, `git clone https://github.com/icthrm/Sparse-Sampling-Reconstruction ext/fshnet`), and their weights are
read as plain tensors. Their input: four sparse scans on a 1024 grid, a frequency prior and a filtered first guess. Ours: the measured
pixels of mask(i, f), split at random into four scans; the two priors are computed as in their Preprocess.py, from these pixels only.
"""
import ast, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.nn import init
from crystal import *

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = ROOT / "outputs/1.25"
REPO = pathlib.Path(os.environ.get("FSHNET", ROOT / "ext/fshnet"))
WEIGHTS = REPO / "model/STEM_Z_Prior_Init_Block_8_lr_0.0001_interpolate_True_loG/net_params_200.pkl"


def network():
    """Their classes, taken from their script without running it (it parses arguments at import)."""
    tree = ast.parse((REPO / "STEM-Prior-Init.py").read_text())
    keep = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("ResidualModule", "EncoderDecoder", "Extract", "Ours")]
    g = dict(torch=torch, nn=nn, init=init, F=F, block_size=8, layer_num=5, model_flag=True, feature_mode="loG")
    exec(compile(ast.Module(keep, []), str(REPO / "STEM-Prior-Init.py"), "exec"), g)
    net = g["Ours"]()
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return net.to(DEV)


R2 = (torch.stack(torch.meshgrid(torch.arange(N) - N // 2, torch.arange(N) - N // 2, indexing="ij")) ** 2).sum(0)


def priors(frames):
    """frames (b, 4, N, N), torch. Their fft_filter (200 strongest frequencies within radius 200) and fft_filter_prior_input
    (all frequencies within radius 150, averaged with the stack), each standardised per image."""
    r2 = R2.to(frames.device)
    S = torch.fft.fftshift(torch.fft.fft2(frames), dim=(-2, -1)).sum(1)
    mag = torch.log(S.abs() + 1e-12).flatten(1)
    top = torch.zeros_like(mag, dtype=torch.bool).scatter_(1, mag.topk(201, 1).indices, True).view_as(S.real) & (r2 <= 40000)
    back = lambda Z: torch.fft.ifft2(torch.fft.ifftshift(Z, dim=(-2, -1))).abs()
    std = lambda a: (a - a.mean((-2, -1), keepdim=True)) / (a.std((-2, -1), keepdim=True) + 1e-6)
    f = std(back(S * top))
    f_in = (frames.sum(1) + std(back(S * (r2 <= 150 ** 2)))) / 2
    return f[:, None], f_in[:, None]


def inputs(I, M, rng):
    """Measured pixels, standardised with their own mean and spread, split at random into four scans."""
    m, s = I[M].mean(), I[M].std() + 1e-6
    k = rng.integers(4, size=M.shape)
    frames = np.stack([np.where(M & (k == j), (I - m) / s, 0) for j in range(4)]).astype(np.float32)
    return torch.tensor(frames, device=DEV)[None], m, s


def rebuild(net, I, M, rng):
    x, m, s = inputs(I, M, rng)
    f, f_in = priors(x)
    with torch.no_grad():
        _, _, out = net(x, f, f_in)
    o = F.interpolate(out, size=(N, N), mode="bicubic")[0, 0].float().cpu().numpy() * s + m
    return np.where(M, I, o)


def train(steps):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = [load(i)[0] for i in split()[0]]
    net = network()
    net.train()
    for m in net.modules():  # one image per step: batch statistics would be those of one image, so the authors' running statistics are kept
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
    opt = torch.optim.Adam(net.parameters(), 1e-4)
    t, run = time.time(), 0.0
    for k in range(steps):
        I = np.rot90(X[rng.integers(len(X))], rng.integers(4)).copy()
        f = float(np.exp(rng.random() * np.log(0.005)))
        M = rng.random(I.shape) < f
        x, m, s = inputs(I, M, rng)
        fp, f_in = priors(x)
        raw = torch.tensor((I - m) / s, device=DEV, dtype=torch.float32)[None, None]
        raw = F.interpolate(raw, size=(512, 512), mode="area")
        fea, pfea, out = net(x, fp, f_in)
        tv = ((out[..., 1:, :] - out[..., :-1, :]) ** 2).mean() + ((out[..., :, 1:] - out[..., :, :-1]) ** 2).mean()
        loss = F.mse_loss(out, raw) + 0.01 * tv + 0.2 * F.mse_loss(fea, pfea)  # their three terms
        opt.zero_grad()
        loss.backward()
        opt.step()
        run += loss.item()
        if (k + 1) % 200 == 0:
            print("fsh", k + 1, "loss %.4f" % (run / 200), "%.0f s" % (time.time() - t), flush=True)
            run = 0.0
            torch.save(net.state_dict(), OUT / "fsh_tuned.pt")
    print("fsh TRAINED", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
        sys.exit()
    from multiprocessing import get_context
    from evaluate import FR, PAR, prf
    from direct import detect, match

    def sites_job(a):
        J, d = a
        x, _, _, l, _ = detect(J, np.ones((N, N), bool), PAR)
        return x, l

    kind, part = sys.argv[2:4]
    S = dict(zip(("dev", "val", "test"), split()))[part]
    S = S[::3] if part == "dev" else S
    net = network()
    if kind == "tuned":
        net.load_state_dict(torch.load(OUT / "fsh_tuned.pt", map_location=DEV, weights_only=True))
    net.eval()
    T = OUT / f"thresholds_fsh_{kind}.json"
    thr = {} if part == "dev" else json.load(open(T))
    out = {}
    for f in [q for q in FR if q < 1]:
        J, D, sec = [], [], []
        for i in S:
            I, d = load(i)
            M = mask(i, f)
            t = time.time()
            J.append(rebuild(net, I, M, np.random.default_rng([i, 7])))
            sec.append(time.time() - t)
            D.append(d)
        with get_context("fork").Pool(8) as p:
            Q = p.map(sites_job, list(zip(J, D)), chunksize=1)
        R = []
        for i, (x, l), d, s in zip(S, Q, D, sec):
            h = match(x, d)
            R.append((i, f, kind, l, h, np.where(h >= 0, np.linalg.norm(x - d[np.maximum(h, 0)], axis=1), np.nan), len(d), s, None))
        if part == "dev":
            thr[str(f)] = prf(R)
            json.dump(thr, open(T, "w"))
        r = out[str(f)] = prf(R, thr[str(f)])
        print(f"fsh-{kind} {part} {100*f:5.1f}% F1 {r['f1']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} position {r['px']:.2f} px, network {r['sec']:.3f} s", flush=True)
    json.dump(out, open(OUT / f"eval_fsh_{kind}_{part}.json", "w"), default=float)
