"""Train the exit-wave U-Net: python train.py DATA OUT [--hours H] [--bs B] [--init CKPT] ..."""
import argparse, datetime, json, math, os, queue, resource, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from model import LensLayer, ResLens, Surrogate, widen, PX

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out"); ap.add_argument("--res", help="physics waves (gen_res.py): learn the correction of the physics wave instead of the mesoscale one"); ap.add_argument("--hours", type=float, default=3); ap.add_argument("--bs", type=int, default=12)
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--init"); ap.add_argument("--ft", help="checkpoint of the same network to go on from"); ap.add_argument("--extra", nargs=2, help="DATA RES of patches without reference wave (nomad/convert.py): half of every batch on average"); ap.add_argument("--ch", type=int, nargs="*", default=[48, 96, 192, 384])
ap.add_argument("--fast", action="store_true", help="small network (FastNet)"); ap.add_argument("--use", type=int, nargs="*", help="channels of x that the network gets besides the physics wave (default all)"); ap.add_argument("--film", default="old", help="film model of the physics waves, kept in the checkpoint")
ap.add_argument("--wring", type=float, default=1.0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--chunk", type=float, default=1e9, help="minutes per job; the state is saved and the next job goes on")
ap.add_argument("--cards", type=int, nargs="*", help="batch size of every card (gpu/train.sh starts one process per card, env RANK)")
a = ap.parse_args()
RANK, WORLD = int(os.environ.get("RANK", 0)), len(a.cards or [0]); MAIN = RANK == 0; BS_ALL = sum(a.cards) if a.cards else a.bs
if a.cards: a.bs = a.cards[RANK]
if WORLD > 1: torch.cuda.set_device(RANK); dist.init_process_group("nccl", rank=RANK, world_size=WORLD, init_method="tcp://127.0.0.1:" + os.environ.get("PORT", "29533"), timeout=datetime.timedelta(minutes=30))
if not MAIN: print = lambda *v, **k: None
import faulthandler, signal; faulthandler.register(signal.SIGUSR1)              # kill -USR1: print where it is
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, resource.getrlimit(resource.RLIMIT_NOFILE)[1]),) + resource.getrlimit(resource.RLIMIT_NOFILE)[1:])
START = time.time(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); state = out / "state.pt"
if (out / "done").exists(): raise SystemExit("finished before")
dev = "cuda"; torch.manual_seed(a.seed); rng = np.random.default_rng([a.seed, RANK])
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
CRY = ("Si_wedge", "SrTiO3", "Si_bicrystal"); GRAIN = ("HEA", "steel", "Si3N4"); EASY = ("aSiN", "aC", "metallic", "nanotubes", "needles")

files = [f for f in sorted(Path(a.data).glob("*.npz")) if not f.name.startswith(CRY + GRAIN)]   # crystals: beamnet.py; grains: the base wave
if a.res: files = [f for f in files if (Path(a.res) / f.name).exists()]
if a.extra: files += sorted(Path(a.extra[0]).glob("*_N_????.npz"))
if a.limit: files = files[::max(1, len(files) // a.limit)]
t0 = time.time()
def mapped(f, keys):
    """Arrays of an uncompressed .npz mapped from the file: all processes share one copy in the page cache."""
    out, m = {}, np.memmap(f, np.uint8, "r")
    with zipfile.ZipFile(f) as Z:
        for i in Z.infolist():
            k = i.filename[:-4]
            if k not in keys: continue
            assert i.compress_type == zipfile.ZIP_STORED
            h = i.header_offset; h += 30 + int.from_bytes(m[h + 26:h + 28].tobytes(), "little") + int.from_bytes(m[h + 28:h + 30].tobytes(), "little")
            with Z.open(i) as q: v = np.lib.format.read_magic(q); shape, fo, ty = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(q); o = q.tell()
            assert not fo; out[k] = np.ndarray(shape, ty, buffer=m, offset=h + o)
    return out
def load(f):
    z = np.load(f); d = mapped(f, ("x", "mask", "y", "img"))
    if a.res: d.update(mapped((Path(a.extra[1]) if "_N_" in f.name else Path(a.res)) / f.name, ("b",)))
    return f.stem, d, float(z["df"])
with ThreadPoolExecutor(16) as ex: D = list(ex.map(load, files))
tr, va = [], []
for q, (n, z, df) in enumerate(D):
    last = int(n[-4:]); (va if last % 25 == 7 else tr).extend((q, p) for p in range(len(z["x"])))
HARD = ("metallic", "nanotubes", "needles")
w = np.array([(2.0 if D[q][0].startswith(HARD) else 1.0) if a.res else 0.5 if D[q][0].startswith(EASY) else 1.0 for q, _ in tr]); w /= w.sum()
if a.extra: nom = np.array(["_N_" in D[q][0] for q, _ in tr]); w[nom] *= 0.5 / w[nom].sum(); w[~nom] *= 0.5 / w[~nom].sum()
print("frames %d, patches train %d val %d, loaded in %.0f s, %.0f GB" % (len(D), len(tr), len(va), time.time() - t0, sum(v.nbytes for _, z, _ in D for v in z.values()) / 1e9), flush=True)

def batch(ids):
    none = np.full((3, 608, 608), np.nan, np.float16)                      # NaN: no reference wave, only the image counts
    g = lambda k: torch.from_numpy(np.stack([D[q][1][k][p] if k in D[q][1] else none for q, p in ids])).pin_memory()
    return g("x"), g("mask"), g("y"), g("img"), torch.tensor([D[q][2] for q, _ in ids]), ids, g("b") if a.res else None
Q = queue.Queue(12)
def feeder(s):
    r = np.random.default_rng([1000 + s, RANK, int(time.time())])
    while True: Q.put(batch([tr[i] for i in r.choice(len(tr), a.bs, p=w)]))
for s in range(6): threading.Thread(target=feeder, args=(s,), daemon=True).start()
def to(b): return [v.to(dev, non_blocking=True).float() for v in b[:5]] + [b[6].to(dev, non_blocking=True) if a.res else None]

def dihedral(x, k):
    """One of the 8 symmetries of the square; channels 7, 8 are a vector (x, y)."""
    if k & 4: x = x.transpose(2, 3)
    if k & 1: x = x.flip(3)
    if k & 2: x = x.flip(2)
    return x
def inverse(x, k):
    if k & 2: x = x.flip(2)
    if k & 1: x = x.flip(3)
    if k & 4: x = x.transpose(2, 3)
    return x
def aug_input(x, k):
    x = dihedral(x, k).clone(); u, v = x[:, 7].clone(), x[:, 8].clone()
    if k & 4: u, v = v, u
    x[:, 7], x[:, 8] = (-u if k & 1 else u), (-v if k & 2 else v)
    return x

RING = {}
def rings(n):
    if n not in RING:
        f = np.fft.fftfreq(n); k = np.hypot(*np.meshgrid(f, f))[:, :n // 2 + 1]; m = n // 4; i = np.floor(k / 0.5 * m).astype(int).ravel(); wt = np.full((n, n // 2 + 1), 2.0); wt[:, 0] = wt[:, -1] = 1
        h = np.hanning(n); RING[n] = (torch.tensor(np.where(i < m, i, m), device=dev), torch.tensor(wt.ravel(), device=dev, dtype=torch.float32), torch.tensor(np.outer(h, h), device=dev, dtype=torch.float32), m)
    return RING[n]
def ring_stats(p, t):
    n = p.shape[-1]; i, wt, h, m = rings(n); q = lambda v: torch.fft.rfft2((v - v.mean((-1, -2), keepdim=True)) * h).flatten(1)
    A, B = q(p), q(t); s = lambda v: torch.zeros(len(p), m + 1, device=dev).index_add_(1, i, v * wt)[:, :m]
    return s((A * B.conj()).real), s(A.abs() ** 2), s(B.abs() ** 2)
def ring_loss(p, t):
    n, a_, b_ = ring_stats(p, t); e = 1e-9 * p.shape[-1] ** 2
    return (1 - n / torch.sqrt((a_ + e) * (b_ + e))).mean(1), (torch.log(a_ + e) - torch.log(b_ + e)).abs().mean(1)
def tiles(v, o): return torch.cat([v[:, o[0] + r:o[0] + r + 128, o[1] + c:o[1] + c + 128] for r in (0, 96) for c in (0, 96)])

CIN = (3 + (11 if a.use is None else len(a.use))) if a.res else 11; SEL = None if a.use is None else torch.tensor(a.use + [11, 12, 13], device=dev)
if a.fast: a.ch = a.ch[:3]
pick = lambda v: (v if SEL is None else v[:, SEL]).contiguous(memory_format=torch.channels_last)
META = dict(ch=a.ch, cin=CIN, fast=a.fast, use=a.use, film=a.film)
lens, net = (ResLens() if a.res else LensLayer()).to(dev), Surrogate(fast=a.fast, cin=CIN, ch=tuple(a.ch)).to(dev).to(memory_format=torch.channels_last)
if a.ft: net.load_state_dict(torch.load(a.ft, map_location=dev)["ema"])
elif a.init: s0 = torch.load(a.init, map_location=dev)["ema"]; net.load_state_dict(widen(s0, CIN) if a.res else s0)
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
print("parameters %.1f M on %s" % (sum(p.numel() for p in net.parameters()) / 1e6, torch.cuda.get_device_name()), flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3, betas=(0.9, 0.99))
fwd = torch.compile(net.net) if os.environ.get("COMPILE", "1") == "1" else net.net
from model import base_wave
def run(x, m, k=0):
    with torch.autocast("cuda", dtype=torch.bfloat16): d = fwd(aug_input(x, k).contiguous(memory_format=torch.channels_last))
    return base_wave(x) + m[:, None] / 255 * inverse(d.float(), k)
def both(x, m, df, b, k=0):
    """Exit wave on the D0 grid and image."""
    if b is None: o = run(x, m, k); return o, lens(o, df)
    b0 = lens.down(b)
    with torch.autocast("cuda", dtype=torch.bfloat16): d = fwd(pick(aug_input(torch.cat([x, b0], 1), k)))
    d = inverse(d.float(), k); return b0 + d, lens(d, b, df)

@torch.no_grad()
def validate(step):
    keep = {k: v.detach().clone() for k, v in net.state_dict().items()}; net.load_state_dict(ema); net.eval(); R = {}
    for i in range(0, len(va), a.bs):
        ids = va[i:i + a.bs]; n0 = len(ids); b = batch(ids + ids[:1] * (a.bs - n0)); x, m, y, im, df, base = to(b)
        p = both(x, m, df, base)[1]; q = lens(base_wave(x), df) if base is None else lens(torch.zeros_like(y), base, df); L = []
        for v in (q, p):
            n, aa, bb = ring_stats(v, im); f = n / torch.sqrt(aa * bb + 1e-20); s = F.avg_pool1d(f[:, None], 3, 1, 1)[:, 0] < 0.5
            first = torch.where(s.any(1), s.float().argmax(1), torch.tensor(f.shape[1] - 1, device=dev)); L += [(v - im).flatten(1).std(1) / im.flatten(1).std(1), (first + .5) / f.shape[1] * .5 / PX, (torch.log(aa + 1e-12) - torch.log(bb + 1e-12)).abs().mean(1)]
        for j, (d, _) in enumerate(ids): R.setdefault(D[d][0][:-5], []).append([float(v[j]) for v in L])
    net.load_state_dict(keep); net.train(); txt = []
    for s, v in sorted(R.items()): v = np.mean(v, 0); txt.append("   %-24s rel. rms %.3f > %.3f   k(FRC 0.5) %.2f > %.2f   |dlogP| %.3f > %.3f" % (s, v[0], v[3], v[1], v[4], v[2], v[5]))
    print("validation at step %d\n%s" % (step, "\n".join(txt)), flush=True)

step, t1, hist, T, nextval, before, now = 0, time.time(), [], a.hours * 3600, 900, 0.0, 0.0
if state.exists():
    c = torch.load(state, map_location=dev); net.load_state_dict(c["net"]); ema = c["ema"]; opt.load_state_dict(c["opt"]); step, before, nextval = c["step"], c["elapsed"], c["nextval"]; rng = np.random.default_rng([a.seed + step, RANK]); t1 -= before; now = before
    print("resumed at step %d, %.2f h" % (step, before / 3600), flush=True)
def save(): torch.save(dict(net=net.state_dict(), ema=ema, opt=opt.state_dict(), step=step, elapsed=time.time() - t1, nextval=nextval), state.with_suffix(".tmp")); os.replace(state.with_suffix(".tmp"), state)
net.train()
while True:
    el = now / T                                                            # the clock of the first process, the same for all
    if el >= 1: break
    if WORLD == 1 and time.time() - START > a.chunk * 60: save(); print("chunk ends at step %d" % step, flush=True); os._exit(0)
    lr = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el)))
    for g in opt.param_groups: g["lr"] = lr
    x, m, y, im, df, base = to(Q.get()); o, p = both(x, m, df, base, int(rng.integers(8)))
    has = torch.isfinite(y[:, 0, 0, 0]).float(); y = torch.nan_to_num(y)
    sd = im.flatten(1).std(1) + 0.02; l_img = ((p - im).abs().mean((1, 2)) / sd)
    s = slice(47, 561); e = (o - y)[:, :, s, s].abs(); l_wav = (e[:, 0] + e[:, 1] + e[:, 2]).mean((1, 2)) / (y[:, :2, s, s].flatten(2).std(2).mean(1) + 0.02) * has
    r1, p1 = ring_loss(p, im); c = rng.integers(0, 33, 2); r2, p2 = ring_loss(tiles(p, c), tiles(im, c)); r2, p2 = r2.view(4, -1).mean(0), p2.view(4, -1).mean(0)
    loss = (l_img + 0.5 * l_wav + a.wring * (0.5 * r1 + 0.5 * r2) + 0.15 * (p1 + p2)).mean()
    opt.zero_grad(set_to_none=True); (loss * a.bs / BS_ALL).backward(); G = [q.grad for q in net.parameters()]
    flat = torch.cat([g.flatten() for g in G] + [torch.tensor([time.time() - t1 if MAIN else 0.0], device=dev)])
    if WORLD > 1: dist.all_reduce(flat)
    for g, v in zip(G, flat[:-1].split([g.numel() for g in G])): g.copy_(v.view_as(g))
    now = float(flat[-1]); gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    if torch.isfinite(gn): opt.step()
    step += 1; dk = min(0.999, (step + 1) / (step + 20))
    with torch.no_grad():
        for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - dk) if v.is_floating_point() else ema[k].copy_(v)
    hist.append(torch.stack([loss.detach(), l_img.mean().detach(), l_wav.mean().detach(), r1.mean().detach(), p1.mean().detach()]))
    if step % 100 == 0:
        tick, tock = time.time(), globals().get("tick", t1); speed = 100 / (tick - tock); h = torch.stack(hist[-200:]).mean(0).tolist(); print("step %6d  %.2f h  lr %.1e  loss %.4f  image %.4f  wave %.4f  ring %.4f  power %.4f  |g| %.2f  %.2f it/s  %.0f patches/s  mem %.0f GB" % (step, (time.time() - t1) / 3600, lr, *h, gn, speed, speed * BS_ALL, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if now > nextval:
        nextval = now + max(900, T / 12)
        if MAIN: validate(step); torch.save(dict(ema=ema, step=step, **META), out / "last.pt"); save()
if not MAIN: os._exit(0)
validate(step); torch.save(dict(ema=ema, step=step, **META), out / "last.pt"); (out / "done").touch(); print("done", step, flush=True); os._exit(0)
