"""The network that marks defects (learn.py, "find") on random and on even pixels, same images and same rule for the limits as study.py. python study_net.py THREADS"""
import json, sys, time
import torch
from scan import *
from learn import UNet, peaks, OUT

torch.set_num_threads(int(sys.argv[1])); net = UNet().eval(); net.load_state_dict(torch.load(OUT / "find.pt", map_location="cpu")); dev, _, test = split(); t = time.time()
for part, S in (("dev", dev[::3]), ("test", test)):
    R = []
    for how in ("random", "even"):
        for q in (.05, .1, .25, .35, .5, .7, 1.):
            for i in S:
                I, d = load(i); J, M, _ = uniform(I, q, int(i), how)
                with torch.no_grad(): o = net(*(torch.tensor(a.astype(np.float32))[None, None] for a in ((J - 55) / 25, M)))[0, 0].numpy()
                x, l = peaks(o); h = match(x, d); R.append(dict(name=f"network-{how}", q=q, seed=0, image=int(i), n=len(d), l=l.round(3).tolist(), hit=(h >= 0).astype(int).tolist(), share=float(M.mean()), atoms=float(M.mean()), sec=0., land=0., error=None, cpu=0.))
            print(part, how, q, "%.0f s" % (time.time() - t), flush=True)
    json.dump(R, open(OUT / f"study_rows_net_{part}.json", "w"))
