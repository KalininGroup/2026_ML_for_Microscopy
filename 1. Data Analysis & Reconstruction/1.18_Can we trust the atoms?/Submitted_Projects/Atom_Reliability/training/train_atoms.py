"""Fase 2 del reto 1.18: red que limpia la imagen para que los atomos se puedan MEDIR con el buscador oficial.
Entrena con las 10 000 sinteticas + ruido de electrones (Poisson) y escala variable; evalua en VALIDACION con el buscador oficial.
loss=l1   : parecerse a la imagen con poco ruido.
loss=atoms: l1 + atomos perdidos + inventados + movidos, imitando de forma derivable las reglas del buscador oficial
            (normaliza al percentil 1-99, umbral 0,25, maximo en 9x9, centro de masa en 5x5)."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("--arch", default="nafnet"); p.add_argument("--loss", default="atoms"); p.add_argument("--lam", type=float, default=.1); p.add_argument("--target", default="clean"); p.add_argument("--esc", type=float, default=0., help="fraccion del lote con escenas 3D"); p.add_argument("--esc_key", default="escenas2/train_enlaces.npz")
p.add_argument("--defects", type=float, default=0.); p.add_argument("--scan", type=float, default=0.); p.add_argument("--plus", default=""); p.add_argument("--mu", type=float, default=0.); p.add_argument("--dim", type=float, default=0.); p.add_argument("--budget_min", type=float, default=0.); p.add_argument("--white", type=float, default=0., help="fraccion de imagenes con grano parejo, sin rastro"); p.add_argument("--init", default=""); p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--real", type=float, default=0.); p.add_argument("--rh", type=float, default=0., help="peso de los huecos en fotos reales: columnas borradas o corridas a mano, el maestro es la propia red antes de ajustar"); p.add_argument("--bfo", type=float, default=0., help="fraccion del lote con BiFeO3 real, solo mitad izquierda"); p.add_argument("--fis", type=int, default=0, help="1: la parte real usa el modelo fisico (columna = mancha gaussiana + fondo, ruido de conteo)"); p.add_argument("--iters", type=int, default=10000); p.add_argument("--bs", type=int, default=32); p.add_argument("--width", type=int, default=32); p.add_argument("--seed", type=int, default=0); p.add_argument("--run", default="prueba"); p.add_argument("--eval_scenes", type=int, default=0); h, _ = p.parse_known_args()
from pathlib import Path
import boot; W = Path("/tmp/r118"); W.mkdir(exist_ok=True); boot.ready(W, dino=False, sets=("ladder", "training"))
import classic_job as J, filters as F
import numpy as np, torch, torch.nn.functional as T
from concurrent.futures import ThreadPoolExecutor
from ext_archs import ARCHS
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import pooled
torch.manual_seed(h.seed); dev = "cuda"; torch.backends.cudnn.benchmark = True
CK = Path("/opt/ml/checkpoints"); CK.mkdir(exist_ok=True, parents=True); CK = CK / "ck.pt"

# ---- datos en GPU ----
R = read_manifest(W / "training", "train")
with ThreadPoolExecutor(8) as ex: S = list(ex.map(lambda r: read_sample(W / "training", r), R))
grain = np.array([F.noise_sigma(F.norm(i)) for i, _ in S]); keep = np.argsort(grain)[: int(.6 * len(S))]   # el 60 % con menos grano sirve de "casi limpia"
X = torch.tensor(np.stack([F.norm(S[k][0]) for k in keep]), dtype=torch.float32)[:, None].to(dev); NM = max(len(S[k][1]) for k in keep)
Q = torch.full((len(keep), NM, 2), -99.); [Q.__setitem__((i, slice(0, len(S[k][1]))), torch.tensor(S[k][1], dtype=torch.float32)) for i, k in enumerate(keep)]; Q = Q.to(dev); H = X.shape[-1]
print("entrenamiento", tuple(X.shape), "grano max", grain[keep].max().round(3), "columnas max", NM, flush=True)
off = torch.arange(-2, 3, device=dev).float()
if h.esc:   # escenas 3D: se agregan al final y cada lote toma una fraccion fija; reciben las mismas transformaciones, defectos y ruido que las demas
    J.s3.download_file(J.BUCKET, f"{J.PREFIX}/results/malla3d/{h.esc_key}", "/tmp/esc.npz"); Z_ = np.load("/tmp/esc.npz"); N0 = len(X); XE = torch.tensor(Z_["x"].astype(np.float32))[:, None].to(dev); QE = torch.tensor(Z_["q"]).to(dev); m_ = max(Q.shape[1], QE.shape[1]); e_ = lambda a: T.pad(a, (0, 0, 0, m_ - a.shape[1]), value=-99.); X = torch.cat([X, XE]); Q = torch.cat([e_(Q), e_(QE)]); print("escenas 3D", tuple(XE.shape), "columnas max", QE.shape[1], flush=True)
if h.bfo:   # BiFeO3 (Zenodo 4555979, CC BY 4.0): foto real con posiciones; se entrena con x < mitad, la otra mitad queda para medir
    import h5py; from scipy import ndimage as nd; from scipy.spatial import cKDTree
    def h5(n): J.s3.download_file(J.BUCKET, f"{J.PREFIX}/externos/bfo/{n}", f"/tmp/{n}"); return h5py.File(f"/tmp/{n}")
    j_ = json.loads(J.s3.get_object(Bucket=J.BUCKET, Key=f"{J.PREFIX}/results/bfo/resumen.json")["Body"].read()); K1 = j_["factor"]; _, tr_, of_ = j_["orientacion"][0]; IB = h5("Sm_0_0_HAADF.h5")["MainImage"][()].astype(float); IB = IB.T if tr_ else IB; PB = h5("Sm_0_0_UCParameterization.h5")["xy_atms"][()].reshape(2, -1).T; PB = PB[np.isfinite(PB).all(1)]
    t_ = cKDTree(PB); s_ = np.ones(len(PB), bool); o_ = []; [(o_.append(PB[v].mean(0)), s_.__setitem__(v, False)) for i, v in enumerate(t_.query_ball_point(PB, 3.)) if s_[i]]; PB = np.array(o_) - of_; cut = IB.shape[1] // 2; IB = IB[:, :cut]; PB = PB[PB[:, 0] < cut - 1]
    IB = nd.zoom(nd.gaussian_filter(IB, .4 * K1), 1 / K1, order=1, grid_mode=True, mode="nearest"); PB = (PB + .5) / K1 - .5; BT = []
    for y_ in range(0, IB.shape[0] - 128, 40):
        for x_ in range(0, IB.shape[1] - 128, 40): m_ = (PB[:, 0] > x_) & (PB[:, 0] < x_ + 127) & (PB[:, 1] > y_) & (PB[:, 1] < y_ + 127); BT.append((F.norm(IB[y_:y_ + 128, x_:x_ + 128]), PB[m_] - [x_, y_]))
    XB = torch.tensor(np.stack([a for a, _ in BT]), dtype=torch.float32)[:, None].to(dev); NB = max(len(b) for _, b in BT); QB = torch.full((len(BT), NB, 2), -99.); [QB.__setitem__((i, slice(0, len(b))), torch.tensor(b, dtype=torch.float32)) for i, (_, b) in enumerate(BT)]; QB = QB.to(dev); print("BiFeO3 recortes", tuple(XB.shape), "atomos max", NB, flush=True)
def with_bfo(x, q, ok):
    k = max(1, int(round(h.bfo * len(x)))); i = torch.randint(len(XB), (k,), device=dev); a, b = XB[i], QB[i].clone(); g = b[..., 0] > -50
    if torch.rand(1) < .5: a = a.flip(3); b[..., 0] = H - 1 - b[..., 0]
    if torch.rand(1) < .5: a = a.flip(2); b[..., 1] = H - 1 - b[..., 1]
    if torch.rand(1) < .5: a = a.transpose(2, 3); b = b.flip(-1)
    b = torch.where(g[..., None], b, torch.full_like(b, -99.)); n = max(q.shape[1], b.shape[1]); e = lambda t, v: T.pad(t, (0, 0, 0, n - t.shape[1]) if t.dim() == 3 else (0, n - t.shape[1]), value=v)
    return torch.cat([x[:-k], a]), torch.cat([e(q, -99.)[:-k], e(b, -99.)]), torch.cat([e(ok.float(), 0.)[:-k], e(g.float(), 0.)]) > .5
def heat(q, ok):   # "mapa de probabilidad" de atomo: mancha del mismo tamano en cada columna, sin importar su brillo
    g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); d = torch.cdist(torch.stack([xx, yy], -1).reshape(1, -1, 2).expand(len(q), -1, -1), torch.where(ok[..., None], q, torch.full_like(q, -999.))).amin(-1).view(-1, 1, H, H); return torch.exp(-d ** 2 / (2 * 1.5 ** 2))


def onorm(y):
    q = torch.quantile(y.flatten(1), torch.tensor([.01, .99], device=dev), dim=1); return (y - q[0][:, None, None, None]) / (q[1] - q[0]).clamp_min(1e-3)[:, None, None, None]


def shot(x):  # ruido de conteo con dosis al azar + lectura gaussiana
    b = len(x); pk = torch.exp(torch.rand(b, 1, 1, 1, device=dev) * (np.log(150) - np.log(1.5)) + np.log(1.5)); rd = .08 * torch.rand(b, 1, 1, 1, device=dev) ** 2
    ped = .6 * torch.rand(b, 1, 1, 1, device=dev) ** 2 if h.scan else 0.   # fondo con grano propio, como el soporte real
    c = (x - x.amin((2, 3), keepdim=True)).clamp_min(0); z = torch.poisson((c + ped) * pk + .1) / pk + rd * torch.randn_like(x)
    if not h.scan: return z
    # rastro del detector en la direccion de barrido (horizontal): medido en series reales, correlacion 0,34 a 0,53 con el vecino y ~0 en vertical
    n = z - c - ped; a = h.scan * torch.rand(b, 1, 1, 1, device=dev) * (torch.rand(b, 1, 1, 1, device=dev) >= h.white); k = torch.arange(4, -1, -1, device=dev).float(); ker = torch.where(k == 0, torch.ones_like(a), a ** k).view(b, 1, 1, 5)
    return c + T.conv2d(T.pad(n, (4, 0, 0, 0)).transpose(0, 1), ker, groups=b).transpose(0, 1)


def batch():
    i = torch.randint(N0 if h.esc else len(X), (h.bs,), device=dev)
    if h.esc: k = int(round(h.esc * h.bs)); i[:k] = torch.randint(N0, len(X), (k,), device=dev)
    x, q = X[i], Q[i]; b = h.bs
    s = torch.where(torch.rand(b, device=dev) < .5, torch.ones(b, device=dev), 1 + torch.rand(b, device=dev)); c = (H / s) / 2 + torch.rand(2, b, device=dev) * (H - H / s)   # recorte ampliado x1 a x2
    fx, fy, tr = [torch.where(torch.rand(b, device=dev) < .5, -1., 1.) for _ in range(3)]; tr = tr > 0
    g = (torch.arange(H, device=dev) + .5 - H / 2); yy, xx = torch.meshgrid(g, g, indexing="ij"); u, v = [torch.where(tr[:, None, None], a, d) for a, d in ((xx, yy), (yy, xx))]
    sx, sy = u * (fx / s)[:, None, None] + c[0][:, None, None], v * (fy / s)[:, None, None] + c[1][:, None, None]
    x = T.grid_sample(x, torch.stack([sx, sy], -1) * 2 / H - 1, mode="bicubic", padding_mode="reflection", align_corners=False)
    uq, vq = (q[..., 0] + .5 - c[0][:, None]) * (s * fx)[:, None], (q[..., 1] + .5 - c[1][:, None]) * (s * fy)[:, None]; qx, qy = torch.where(tr[:, None], uq, vq), torch.where(tr[:, None], vq, uq); q2 = torch.stack([qx, qy], -1) + H / 2 - .5
    ok = (q[..., 0] > -50) & (q2 > -.49).all(-1) & (q2 < H - .51).all(-1); x = dim_columns(x, q2, ok) if h.dim else x; return defects(x, q2, ok) if h.defects else (x, q2, ok)


def dim_columns(x, q, ok):
    """Subredes tenues: en una fraccion de las escenas, cerca de la mitad de las columnas queda con 10 a 60 % de su brillo. Siguen siendo atomos y conservan su etiqueta."""
    b = len(x); g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); Z = torch.where(ok[..., None], q, torch.full_like(q, -999.))
    near = torch.cdist(torch.stack([xx, yy], -1).reshape(1, -1, 2).expand(b, -1, -1), Z).argmin(-1); s = torch.where(torch.rand(q.shape[:2], device=dev) < .5, .1 + .5 * torch.rand(b, 1, device=dev), torch.ones(q.shape[:2], device=dev))
    S = torch.gather(s, 1, near).view(b, 1, H, H); S = T.avg_pool2d(T.pad(S, (1, 1, 1, 1), mode="replicate"), 3, 1); bg = T.avg_pool2d(T.pad(-T.max_pool2d(-x, 9, 1, 4), (4, 4, 4, 4), mode="replicate"), 9, 1); bg = torch.minimum(bg, x)
    use = (torch.rand(b, 1, 1, 1, device=dev) < h.dim).float(); return x * (1 - use) + use * (bg + (x - bg) * S)


def defects(x, q, ok):
    """En una fraccion de las escenas quita columnas (y a la mitad las vuelve a poner corridas): la red debe respetar el defecto, no completar el patron."""
    b = len(x); g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); x, q, ok = x.clone(), q.clone(), ok.clone(); big = torch.where(ok[..., None], q, torch.full_like(q, 1e4))
    for _ in range(3):
        use = torch.rand(b, device=dev) < h.defects; k = torch.multinomial(ok.float() + 1e-6, 1)[:, 0]; a = torch.arange(b, device=dev); use &= ok[a, k]; c = q[a, k]
        d = (big - c[:, None]).norm(dim=-1); d[a, k] = 1e4; nn = d.amin(1); use &= (nn > 5) & (nn < 40); rad = (nn.clamp(max=40) * .55)[:, None, None]
        R_ = torch.sqrt((xx - c[:, 0, None, None]) ** 2 + (yy - c[:, 1, None, None]) ** 2); w = ((rad - R_) / 1.5 + .5).clamp(0, 1); ring = (R_ - rad).abs() < 1
        bg = torch.nanquantile(torch.where(ring, x[:, 0], torch.nan).flatten(1), .25, dim=1).nan_to_num(0.)[:, None, None]; spot = ((x[:, 0] - bg) * w).clamp_min(0); spot = spot * use[:, None, None]; x[:, 0] -= spot
        mv = use & (torch.rand(b, device=dev) < .5); th = torch.rand(b, device=dev) * 2 * np.pi; v = torch.stack([th.cos(), th.sin()], -1) * (nn.clamp(max=40) * (.1 + .25 * torch.rand(b, device=dev)))[:, None]
        G = torch.stack([(xx[None] - v[:, 0, None, None] + .5) * 2 / H - 1, (yy[None] - v[:, 1, None, None] + .5) * 2 / H - 1], -1); sh = T.grid_sample(spot[:, None], G, mode="bicubic", align_corners=False)[:, 0].clamp_min(0); x[:, 0] += sh * mv[:, None, None]
        n = c + v; inside = ((n > 0) & (n < H - 1)).all(-1); q[a, k] = torch.where(mv[:, None], n, c); ok[a, k] = torch.where(use, mv & inside, ok[a, k]); big = torch.where(ok[..., None], q, torch.full_like(q, 1e4))
    return x, q, ok


def noisy(x): z = shot(x); q = torch.quantile(z.flatten(1), torch.tensor([.01, .99], device=dev), dim=1); return (z - q[0][:, None, None, None]) / (q[1] - q[0]).clamp_min(.05)[:, None, None, None]


def sample(y, gx, gy): return T.grid_sample(y, torch.stack([(gx + .5) * 2 / H - 1, (gy + .5) * 2 / H - 1], -1), mode="nearest", padding_mode="border", align_corners=False)[:, 0]


def atom_loss(y, q, ok):
    y = onorm(y); n = ok.sum().clamp_min(1); c = q.round().clamp(0, H - 1); ox, oy = off.repeat(5), off.repeat_interleave(5)
    gx, gy = c[..., 0:1] + ox, c[..., 1:2] + oy; inside = (gx >= 0) & (gx < H) & (gy >= 0) & (gy < H); v = sample(y, gx, gy)             # parches 5x5 de cada columna
    core = ((ox.abs() <= 1) & (oy.abs() <= 1)); miss = T.relu(.45 - v.masked_fill(~(inside & core), -9).amax(-1))                           # perdida: pico por debajo del umbral, con margen
    w = (v - v.masked_fill(~inside, 9).amin(-1, keepdim=True).detach()).clamp_min(0) * inside; t = w.sum(-1).clamp_min(1e-3); px, py = (w * gx).sum(-1) / t, (w * gy).sum(-1) / t
    pos = torch.sqrt((px - q[..., 0]) ** 2 + (py - q[..., 1]) ** 2 + 1e-4)                                                                    # movida: mismo centro de masa que el oficial
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(H, device=dev), indexing="ij"); far = torch.ones(len(y), H, H, dtype=torch.bool, device=dev)
    d = torch.cdist(torch.stack([xx, yy], -1).reshape(1, -1, 2).float().expand(len(y), -1, -1), torch.where(ok[..., None], q, torch.full_like(q, -99.))).amin(-1).view(-1, H, H); far = d > 2.5
    peak = (y == T.max_pool2d(y, 9, 1, 4))[:, 0] & far; inv = (T.relu(y[:, 0] - .12) * peak).sum()                                            # inventada: maximo local lejos de toda columna
    atom_loss.dist = torch.zeros((), device=dev)
    if h.plus == "distancia":   # separacion con la columna vecina mas cercana: medida frente a verdadera
        a = torch.arange(len(y), device=dev)[:, None]; g = torch.where(ok[..., None], q, torch.full_like(q, 1e4)); D = torch.cdist(g, g) + 1e5 * torch.eye(q.shape[1], device=dev); k = D.argmin(-1); u = ok & (D.amin(-1) < 60); m = torch.stack([px, py], -1)
        atom_loss.dist = ((torch.sqrt(((m - m[a, k]) ** 2).sum(-1) + 1e-4) - torch.sqrt(((q - q[a, k]) ** 2).sum(-1) + 1e-4)).abs() * u).sum() / u.sum().clamp_min(1)
    return (miss * ok).sum() / n, inv / n, (pos * ok).sum() / n


# ---- terminos extra (propuestas del Dr. Arzabe y FRC): comparan la salida con la imagen casi limpia ----
def lacunarity_map(y, r, w=25, e=.05):   # caja deslizante r; <M2>/<M>^2 en ventanas de 25 px; e evita dividir por un fondo casi nulo
    M = T.avg_pool2d(y, r, 1); return torch.log((T.avg_pool2d(M ** 2, w, 4) + e) / (T.avg_pool2d(M, w, 4) ** 2 + e))
def dbc(y):   # conteo diferencial de cajas sin redondeo, para que sea derivable: pendiente y conteos en log
    L = torch.stack([torch.log(((T.max_pool2d(y, s) + T.max_pool2d(-y, s)) / (s / H) + 1).sum((1, 2, 3))) for s in (2, 4, 8, 16)], 1); t = torch.log(torch.tensor([H / s for s in (2, 4, 8, 16)], device=dev)); t = t - t.mean(); return (L * t).sum(1) / (t ** 2).sum(), L
_f = torch.fft.fftfreq(H, device=dev) * H; _R = torch.sqrt(_f[:, None] ** 2 + _f[None] ** 2).round().long().clamp(max=H // 2).flatten()
def frc(a, b):   # correlacion por anillos de frecuencia
    A, B = torch.fft.fft2(a[:, 0]).flatten(1), torch.fft.fft2(b[:, 0]).flatten(1); s = lambda v: torch.zeros(len(a), H // 2 + 1, device=dev).index_add_(1, _R, v); return (s((A * B.conj()).real) / torch.sqrt(s(A.abs() ** 2) * s(B.abs() ** 2) + 1e-6))[:, 1:H // 2]
def plus_loss(y, t):
    if "+" in h.plus:   # combinacion: suma de terminos con el mismo peso mu
        k = h.plus; r = 0
        for p_ in k.split("+"): h.plus = p_; r = r + plus_loss(y, t)
        h.plus = k; return r
    if h.plus == "distancia": return atom_loss.dist
    if h.plus == "lacunaridad": return sum((lacunarity_map(y, r) - lacunarity_map(t, r)).abs().mean() for r in (3, 5, 9)) / 3
    if h.plus == "dbc": (a, A), (b, B) = dbc(y), dbc(t); return (a - b).abs().mean() + (A - B).abs().mean()
    if h.plus == "bordes": return oscar_loss(y, t) - torch.sqrt((y - t) ** 2 + 1e-6).mean()   # solo la parte de bordes de Oscar
    if h.plus == "frc": return (1 - frc(y, t)).mean()
    return torch.zeros((), device=dev)


net = ARCHS[h.arch](in_ch=1, c=h.width).to(dev); ema = ARCHS[h.arch](in_ch=1, c=h.width).to(dev); ema.load_state_dict(net.state_dict()); print(h, sum(q.numel() for q in net.parameters()) / 1e6, "M", flush=True)
if h.budget_min:   # redes lentas: ajusta lote e iteraciones al tiempo disponible antes de fijar el calendario
    while True:
        try:
            for k in range(13):
                if k == 3: torch.cuda.synchronize(); t_ = time.time()
                x, q, ok = batch(); net(noisy(x)).mean().backward(); net.zero_grad()
            torch.cuda.synchronize(); d_ = (time.time() - t_) / 10; break
        except torch.cuda.OutOfMemoryError: net.zero_grad(); torch.cuda.empty_cache(); h.bs //= 2
    h.iters = min(h.iters, int(h.budget_min * 60 / (d_ + .12))); print("lote", h.bs, "s/it", round(d_, 3), "iteraciones", h.iters, flush=True)
opt = torch.optim.AdamW(net.parameters(), h.lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, h.lr, h.iters, pct_start=.05); it0 = 0
if CK.exists(): s = torch.load(CK, map_location=dev, weights_only=False); net.load_state_dict(s["n"]); ema.load_state_dict(s["e"]); opt.load_state_dict(s["o"]); sch.load_state_dict(s["s"]); it0 = s["i"]; print("reanuda", it0, flush=True)
if h.init:
    import io; s_ = torch.load(io.BytesIO(J.s3.get_object(Bucket=J.BUCKET, Key=f"{J.PREFIX}/results/fase2/{h.init}/modelo.pt")["Body"].read()), map_location=dev, weights_only=False)["state"]; net.load_state_dict(s_); ema.load_state_dict(s_)
if h.real:   # fotos reales SIN respuesta: adivinar unas filas a partir de las otras. Nunca particle_1 ni las 10 reales
    import io, zipfile; from PIL import Image
    z_ = zipfile.ZipFile(io.BytesIO(J.s3.get_object(Bucket=J.BUCKET, Key=f"{J.PREFIX}/raw/various_exp_data.zip")["Body"].read())); f_ = lambda k, n: [np.asarray(Image.open(io.BytesIO(z_.read(i))), float) for i in sorted(i for i in z_.namelist() if f"/{k}/" in i and i.endswith(".tif"))[:n]]
    XR = torch.tensor(np.stack([F.norm(i) for i in f_("in_situ_particle/1frame", 110) + f_("grain_boundary_particle", 18) * 6]), dtype=torch.float32)[:, None].to(dev); print("reales para ajustar", tuple(XR.shape), flush=True)
def real_loss():
    x = XR[torch.randint(len(XR), (h.bs // 2,), device=dev)]; x = x.flip(3) if torch.rand(1) < .5 else x; x = x.flip(2) if torch.rand(1) < .5 else x; s = int(torch.rand(1) < .5); e = x[:, :, s::2]; t = ((torch.arange(H, device=dev) - s) / 2).clamp(0, H // 2 - 1); i = t.floor().long().clamp(max=H // 2 - 2); f = (t - i)[None, None, :, None]; u = e[:, :, i] * (1 - f) + e[:, :, i + 1] * f
    y = net(onorm(u))[:, :, 1 - s::2].flatten(1); o = x[:, :, 1 - s::2].flatten(1); ym, om = y.mean(1, True), o.mean(1, True); a = (((y - ym) * (o - om)).mean(1, True) / ((y - ym) ** 2).mean(1, True).clamp_min(1e-4)).clamp_min(0); return ((a * (y - ym) + om - o) ** 2).mean()   # brillo y contraste libres: solo cuenta la forma
def blur(y, r):
    if not r: return y
    k = torch.exp(-torch.arange(-8, 9, device=dev).float() ** 2 / (2 * r * r)); k = k / k.sum(); return T.conv2d(T.conv2d(T.pad(y, (8, 8, 8, 8), mode="reflect"), k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))
def fis_loss():   # fisica sin respuesta: filas NO vistas = fondo + altura * (mapa de atomos con la forma del haz), error pesado por el ruido de conteo (varianza ~ brillo)
    x = XR[torch.randint(len(XR), (h.bs // 2,), device=dev)]; x = x.flip(3) if torch.rand(1) < .5 else x; x = x.flip(2) if torch.rand(1) < .5 else x; s = int(torch.rand(1) < .5); e = x[:, :, s::2]; t = ((torch.arange(H, device=dev) - s) / 2).clamp(0, H // 2 - 1); i = t.floor().long().clamp(max=H // 2 - 2); f = (t - i)[None, None, :, None]; u = e[:, :, i] * (1 - f) + e[:, :, i + 1] * f
    y = net(onorm(u)).clamp(0, 1.5); o = x[:, :, 1 - s::2]; L_ = []; lp = lambda a: T.avg_pool2d(a, (17, 33), 1, (8, 16), count_include_pad=False); mo = lp(o); w = 1 / (mo - mo.amin((2, 3), keepdim=True) + .15); w = w / w.mean((2, 3), keepdim=True)
    for r_ in (0, 1., 1.7, 2.5): g = blur(y, r_)[:, :, 1 - s::2]; mg = lp(g); a = ((lp(g * o) - mg * mo) / (lp(g * g) - mg ** 2 + 1e-3)).clamp_min(0); L_.append((w * (lp(a) * (g - mg) + mo - o) ** 2).mean((1, 2, 3)))
    return torch.stack(L_).amin(0).mean()
if h.rh:
    import copy, arzabe_job as AJ; from scipy.spatial import cKDTree; MAE = copy.deepcopy(net).eval(); [p_.requires_grad_(False) for p_ in MAE.parameters()]; xs, as_, qs = [], [], []
    for k_, n_ in (("in_situ_particle/1frame", 110), ("grain_boundary_particle", 16)):   # nunca particle_1; las tomas de prueba empiezan en 115 y 21
        for i_ in range(n_):
            e_ = AJ.SER[k_][i_]; lo, hi = np.percentile(e_, [1, 99]); V_ = np.mean([AJ.SER[k_][j] for j in range(max(0, i_ - 5), min(n_, i_ + 6))], 0); c_ = AJ.consensus(k_, i_)
            if len(c_) < 8: continue
            d_ = cKDTree(c_).query(c_, 4)[0]; m_ = (d_[:, 1] > 5) & (d_[:, 3] < 1.8 * d_[:, 1]) & (c_ > 8).all(1) & (c_ < H - 8).all(1); t_ = np.c_[c_, d_[:, 1]][m_]
            if len(t_) >= 4: [(xs.append((e_ - lo) / (hi - lo)), as_.append((V_ - lo) / (hi - lo)), qs.append(t_)) for _ in range(6 if k_[0] == "g" else 1)]
    XH, AH = [torch.tensor(np.stack(v), dtype=torch.float32)[:, None].to(dev) for v in (xs, as_)]; n_ = max(map(len, qs)); QH = torch.tensor(np.stack([np.vstack([v, np.full((n_ - len(v), 3), -1.)]) for v in qs]), dtype=torch.float32).to(dev); print("fotos reales con huecos", tuple(XH.shape), flush=True)
def rh_loss():
    b = h.bs // 2; i = torch.randint(len(XH), (b,), device=dev); x0, q = XH[i], QH[i]; A = blur(AH[i], float(np.random.choice([0, .6, 1.]))); x = x0.clone(); a = torch.arange(b, device=dev); ok = q[..., 2] > 0; U = torch.zeros_like(x); rnd = lambda: torch.rand(b, 1, 1, device=dev)
    with torch.no_grad():
        t = MAE(onorm(x0)).clone(); g = torch.arange(H, device=dev).float(); yy, xx = torch.meshgrid(g, g, indexing="ij"); s = int(np.random.choice([-1, 1]) * np.random.randint(6, 16)); res = torch.roll(x0 - AH[i], s, 3)
        for _ in range(3):
            k = torch.multinomial(ok.float() + 1e-9, 1)[:, 0]; use = ok[a, k] & (torch.rand(b, device=dev) < .6); ok[a, k] = False; c = q[a, k]; nn = c[:, 2]; r_ = torch.sqrt((xx - c[:, 0, None, None]) ** 2 + (yy - c[:, 1, None, None]) ** 2); R_ = nn[:, None, None] * (.45 + .2 * rnd()); w = ((R_ - r_) / 1.5 + .5).clamp(0, 1) * use[:, None, None]; ring = (r_ - R_).abs() < 1; qn = .15 + .25 * np.random.rand()
            sp = []
            for im in (A, t): bg = torch.nanquantile(torch.where(ring, im[:, 0], torch.nan).flatten(1), qn, dim=1).nan_to_num(0.)[:, None, None]; sp.append(((im[:, 0] - bg) * w).clamp_min(0)); bga = bg if im is A else bga
            x[:, 0] -= sp[0] * (.9 + .2 * rnd()); t[:, 0] -= sp[1]
            gr = (torch.rand(b, device=dev) < .5).float()[:, None, None]; x[:, 0] = x[:, 0] * (1 - w * gr) + w * gr * (torch.minimum(A[:, 0], bga) + res[:, 0]); U[:, 0] = torch.maximum(U[:, 0], w)
            mv = (torch.rand(b, device=dev) < .3)[:, None, None]; th = torch.rand(b, device=dev) * 2 * np.pi; v = torch.stack([th.cos(), th.sin()], -1) * (nn * (.1 + .2 * torch.rand(b, device=dev)))[:, None]; G = torch.stack([(xx[None] - v[:, 0, None, None] + .5) * 2 / H - 1, (yy[None] - v[:, 1, None, None] + .5) * 2 / H - 1], -1)
            for im, p_ in ((x, sp[0]), (t, sp[1])): im[:, 0] += T.grid_sample(p_[:, None], G, mode="bilinear", align_corners=False)[:, 0] * mv
        if torch.rand(1) < .5: x, t, U = x.flip(3), t.flip(3), U.flip(3)
        if torch.rand(1) < .5: x, t, U = x.flip(2), t.flip(2), U.flip(2)
    return ((net(onorm(x)) - t).abs() * (1 + 15 * U)).mean()
def oscar_loss(a, b): from oscar_lib import restoration_loss; return restoration_loss(a, b)
t0 = time.time(); log = []
for it in range(it0, h.iters):
    x, q, ok = batch(); x, q, ok = with_bfo(x, q, ok) if h.bfo else (x, q, ok); z = noisy(x); tgt = {"clean": lambda: onorm(x), "mapa": lambda: heat(q, ok)}.get(h.target, lambda: noisy(x))(); y = net(z); l1 = (T.l1_loss if h.target in ("clean", "mapa") else T.mse_loss)(y, tgt); m = i_ = ps = torch.zeros((), device=dev)
    if h.loss == "atoms": m, i_, ps = atom_loss(y, q, ok)
    if h.loss == "oscar": l1 = oscar_loss(y, tgt)
    pl = plus_loss(onorm(y), onorm(tgt if h.target == "mapa" else x)) if h.plus else m * 0; L = l1 + h.lam * (m + i_ + .5 * ps) + h.mu * pl
    rl = (fis_loss if h.fis else real_loss)() if h.real else m * 0; L = L + h.real * rl
    if not torch.isfinite(L): print("perdida no finita", it, flush=True); opt.zero_grad(); sch.step(); continue
    opt.zero_grad(); L.backward(); h.rh and (h.rh * rh_loss()).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    with torch.no_grad(): [a.lerp_(b, .002 if it > 500 else .05) for a, b in zip(ema.parameters(), net.parameters())]; [a.copy_(b) for a, b in zip(ema.buffers(), net.buffers())]
    if it % 500 == 0: log.append([it, *[round(float(k), 4) for k in (l1, m, i_, ps, pl, rl)]]); print(log[-1], round(time.time() - t0), "s", flush=True)
    if it % 1000 == 999: torch.save(dict(n=net.state_dict(), e=ema.state_dict(), o=opt.state_dict(), s=sch.state_dict(), i=it + 1), CK)

# ---- evaluacion oficial en validacion ----
ema.eval()
def f(x):
    x = F.norm(x); a, b = x.shape; z = np.pad(x, ((0, -a % 16), (0, -b % 16)), mode="reflect")
    with torch.no_grad(): return ema(torch.tensor(z, dtype=torch.float32, device=dev)[None, None])[0, 0].cpu().numpy().astype(float)[:a, :b]
F.METHODS = {"gauss1": F.METHODS["gauss1"], "red": f}
V = read_manifest(J.D, "validation"); G = sorted({r["group_id"] for r in V}); G = G[:: max(1, len(G) // h.eval_scenes)][: h.eval_scenes] if h.eval_scenes else G; V = [r for r in V if r["group_id"] in G]
A = [q for r in V for q in J.A(r) if q["method"] == "red"]; C = [q for r in V if r["noise_level"] == "noise-00" for q in J.C(r)]
k = ("f1", "mean_error_px", "fp", "fn"); pl = lambda y: [round(float(pooled(y)[j]), 4) for j in k]
O = dict(config=vars(h), total=pl(A), fallos=sum(q["f1"] < .8 for q in A), err_comun=sum(q["common_err_sum"] for q in A) / sum(q["common_n"] for q in A), por_nivel={l: pl([q for q in A if q["level"] == l]) for l in sorted({q["level"] for q in A})},
    defectos={m: {pk: dict(n=len(y), vacante_rellenada=round(float(np.mean([q["invented"] for q in y])), 3), movida_hallada=round(float(np.mean([q["moved_found"] for q in y])), 3), tiron=round(float(np.mean([q["pull"] for q in y if q["pull"] != ""])), 3), err=round(float(np.mean([q["moved_err"] for q in y if q["moved_err"] != ""])), 3)) for pk in (5, 15, 60) for y in [[q for q in C if q["method"] == m and q["peak"] == pk]]} for m in F.METHODS}, log=log, s=round(time.time() - t0))
torch.save(dict(state=ema.state_dict(), config=vars(h)), J.OUT / "modelo.pt"); (J.OUT / "resumen.json").write_text(json.dumps(O, indent=1)); print(json.dumps({q: v for q, v in O.items() if q != "log"}, indent=1), flush=True)
J.a.tag = f"fase2/{h.run}"; J.save("A", A); J.save("C", C)
for n in ("modelo.pt", "resumen.json"): J.s3.upload_file(str(J.OUT / n), J.BUCKET, f"{J.PREFIX}/results/{J.a.tag}/{n}")
