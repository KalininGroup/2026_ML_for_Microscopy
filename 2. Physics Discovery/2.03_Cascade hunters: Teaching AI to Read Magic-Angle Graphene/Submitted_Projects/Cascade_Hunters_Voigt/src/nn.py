"""CNN posterior over the 86 grid cascades (simulation-based inference with the organisers' forward model)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, numpy as np, torch, torch.nn as tnn, torch.nn.functional as F, time, json, glob
torch.set_num_threads(4)
import cascade_hunters as ch

def to_input(X):
    """X (B, H, W) float with NaN for absent columns -> (B, 2, H, W): log-scaled map and mask."""
    X = torch.as_tensor(X).float()
    m = ~torch.isnan(X)
    v = torch.log(torch.nan_to_num(X, 0.0).clamp(min=0) + 0.1) * m
    return torch.stack([v, m.float()], 1)

def block(ci, co, s):
    return tnn.Sequential(tnn.Conv2d(ci, co, 3, s, 1, bias=False), tnn.BatchNorm2d(co), tnn.GELU(),
                          tnn.Conv2d(co, co, 3, 1, 1, bias=False), tnn.BatchNorm2d(co), tnn.GELU())

class Net(tnn.Module):
    def __init__(self, n_cls=86, w=48):
        super().__init__()
        self.f = tnn.Sequential(block(2, w, 1), block(w, w, 2), block(w, 2 * w, 2), block(2 * w, 2 * w, 2),
                                block(2 * w, 4 * w, 2), block(4 * w, 4 * w, 2))
        self.head = tnn.Sequential(tnn.Flatten(), tnn.Dropout(0.2), tnn.LazyLinear(512), tnn.GELU(), tnn.Linear(512, n_cls))
    def forward(self, x):
        return self.head(self.f(x))

def flip(x):  # particle-hole mirror: (bias, gate) -> (-bias, -gate); same class
    return torch.flip(x, dims=(2, 3))

def predict_logp(model, X, dev, bs=256, tta=True):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = to_input(X[i:i + bs]).to(dev)
            lp = F.log_softmax(model(x), 1)
            if tta:
                lp = torch.logsumexp(torch.stack([lp, F.log_softmax(model(flip(x)), 1)]), 0) - np.log(2)
            out.append(lp.cpu())
    return torch.cat(out).numpy()

class Cat:
    """Concatenation of memory-mapped arrays with fancy indexing (keeps RAM low)."""
    def __init__(self, arrs):
        self.a = arrs; self.off = np.cumsum([0] + [len(a) for a in arrs]); self.shape = (self.off[-1],) + arrs[0].shape[1:]
    def __len__(self):
        return self.off[-1]
    def __getitem__(self, idx):
        if isinstance(idx, slice):
            idx = np.arange(*idx.indices(len(self)))
        idx = np.asarray(idx); out = np.empty((len(idx),) + self.shape[1:], np.float32)
        k = np.searchsorted(self.off, idx, side="right") - 1
        for j in np.unique(k):
            s = k == j; out[s] = self.a[j][idx[s] - self.off[j]]
        return out

def load_train():
    """npz -> npy once, then memory-map."""
    Xs, ys = [], []
    for f in sorted(glob.glob(f"{common.SOL}/cache/sim/train_*.npz")):
        npy = f.replace(".npz", "_X.npy")
        d = np.load(f)
        if not glob.glob(npy):
            np.save(npy, d["X"])
        Xs.append(np.load(npy, mmap_mode="r")); ys.append(d["y"].astype(np.int64))
    return Cat(Xs), np.concatenate(ys)

def train(seed=0, epochs=14, out=None):
    dev = "cuda"; torch.cuda.set_per_process_memory_fraction(0.14)
    torch.manual_seed(seed); np.random.seed(seed)
    X, y = load_train()
    V = np.load(f"{common.SOL}/cache/sim/val.npz"); Xv, yv = V["X"], V["y"].astype(np.int64)
    print("train", X.shape, "val", Xv.shape, flush=True)
    model = Net().to(dev); model(to_input(X[:2]).to(dev))
    bs = 128; steps = epochs * (len(X) // bs)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.15)
    t0 = time.time(); step = 0
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(X)); tl = 0
        for i in range(0, len(X) - bs + 1, bs):
            b = np.sort(perm[i:i + bs])
            x = to_input(X[b]).to(dev); t = torch.as_tensor(y[b]).to(dev)
            fm = torch.rand(len(b), device=dev) < 0.5
            x = torch.where(fm[:, None, None, None], flip(x), x)
            loss = F.cross_entropy(model(x), t, label_smoothing=0.02)
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1; tl += loss.item()
        lp = predict_logp(model, Xv[:2000], dev, tta=False)
        print(f"ep {ep} loss {tl / (len(X) // bs):.3f} val_acc {(lp.argmax(1) == yv[:2000]).mean():.3f} t {time.time() - t0:.0f}s", flush=True)
    torch.save(model.state_dict(), out or f"{common.SOL}/cache/cnn_seed{seed}.pt")
    return model

if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 14)
