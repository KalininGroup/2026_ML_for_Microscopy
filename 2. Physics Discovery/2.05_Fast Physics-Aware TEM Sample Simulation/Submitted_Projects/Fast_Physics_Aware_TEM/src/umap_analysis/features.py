"""Features for the UMAP: features.py CKPT DATA_DIR OUT.npz. 80 patches per specimen and source (own training data, NOMAD
training realisations, NOMAD test realisation). Saved per patch: bottleneck of the U-Net (mean over the patch, 384 numbers),
image error before/after the correction, radial power spectra of the images."""
import re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
W = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(W / "unet")]
from model import ResLens, Surrogate, PX
from mlm3 import hrtem_desc as hd
ck = torch.load(sys.argv[1], map_location="cuda"); D = Path(sys.argv[2]); r = np.random.default_rng(0)
net = Surrogate(cin=ck["cin"], ch=tuple(ck["ch"])).cuda().eval(); net.load_state_dict(ck["ema"]); lens = ResLens().cuda(); keep = {}
net.net.enc[3].register_forward_hook(lambda m, i, o: keep.update(h=o.float().mean((2, 3))))
G = defaultdict(list)
for f in sorted((D / "nomad_test_inputs").glob("*.npz")): G[f.name.rsplit("_s", 1)[0], "NOMAD test"].append((f, None))
for src, a, b in (("NOMAD train", "nomad_train", "nomad_res"), ("own", "train", "train_res")):
    for f in sorted((D / a).glob("*.npz")):
        s = re.sub(r"(_N)?_\d{4}$", "", f.stem)
        if int(f.stem[-4:]) % 25 != 7: G[s, src].append((f, D / b / f.name))
NP = 80; K = 5.718; R = defaultdict(list)
spec = lambda v: np.log(hd._radial_power(v.astype(float), PX, K) + 1e-12)
for (s, src), F in sorted(G.items()):
    F = [F[i] for i in r.permutation(len(F))]; m = -(-NP // len(F)); left = NP
    for f, g in F:
        if left <= 0: break
        z = np.load(f); x = z["x"]; b = z["b"] if g is None else np.load(g)["b"]; q = r.permutation(len(x))[:min(m, left)]; left -= len(q)
        with torch.no_grad():
            X, B, df = torch.tensor(x[q]).cuda().float(), torch.tensor(b[q]).cuda(), torch.full((len(q),), float(z["df"])).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16): d = net.net(torch.cat([X, lens.down(B)], 1))
            d = d.float(); base = lens(0 * d, B, df).cpu().numpy(); pred = lens(d, B, df).cpu().numpy()
        h = keep["h"].cpu().numpy(); im = z["img"][q]
        for j in range(len(q)):
            e = lambda v: (v[j] - im[j]).std() / max(im[j].std(), 1e-9)
            R["specimen"].append(s); R["source"].append(src); R["frame"].append(f.stem); R["h"].append(h[j]); R["signal"].append(im[j].std()); R["err_base"].append(e(base)); R["err_net"].append(e(pred))
            R["p_true"].append(spec(im[j])); R["p_base"].append(spec(base[j])); R["p_net"].append(spec(pred[j])); R["p_meso"].append(spec(z["meso"][q[j]]) if g is None else np.full_like(R["p_true"][-1], np.nan))
    print(s, src, "files", len(F), "patches", NP - left, flush=True)
np.savez(sys.argv[3], **{k: np.array(v) for k, v in R.items()})
print("saved", len(R["h"]), "mem %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
