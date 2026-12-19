import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scipy.optimize import minimize
import solver
from solver import TwinLitho, geometry, metrics, _loss_grad
from bench import PROCESS, SHIFTED
from calib import calibration_pattern, fit_process
tw = TwinLitho(PROCESS); ev = TwinLitho(SHIFTED)
out = {}
def iou(d, t, e=tw): return metrics(e.forward(d) >= 1, t, PROCESS.pitch)["IoU"]
for fam, sd in [("dots", 101), ("rings", 101), ("lines", 101), ("bowtie", 203)]:
    t = geometry(fam, sd, 80, PROCESS.pitch); k = f"{fam}{sd}"
    out[k+"_t"] = t
    du = 1.6*t; out[k+"_uni_d"] = du; out[k+"_uni_e"] = tw.forward(du)
    dp = tw.inverse(t)[0]; out[k+"_p35_d"] = dp; out[k+"_p35_e"] = tw.forward(dp)
    # ours with iterate capture
    frac = max(t.mean(), 1e-3); w_in, w_out = .5/frac, .5/(1-frac)
    x = np.clip(1.6*t, 0, PROCESS.cap).ravel(); its = [x.copy()]; cs = [4]
    for c in (4, 8, 16, 32, 64):
        cb = lambda xk, c=c: (its.append(xk.copy()), cs.append(c))
        r = minimize(_loss_grad, x, args=([(tw, 1.0)], t, c, 0.0, w_in, w_out, 1e-3), jac=True, method="L-BFGS-B",
                     bounds=[(0, PROCESS.cap)]*x.size, options=dict(maxiter=60), callback=cb)
        x = r.x
    its = np.array([i.reshape(t.shape) for i in its]); out[k+"_its"] = its; out[k+"_cs"] = np.array(cs)
    out[k+"_its_iou"] = np.array([iou(d, t) for d in its])
    print(k, "uni %.3f p35 %.3f ours %.3f (n it %d)" % (iou(du, t), iou(dp, t), out[k+"_its_iou"][-1], len(its)))
# shift case
t = geometry("rings", 101, 80, PROCESS.pitch)
d_nom = out["rings101_its"][-1]
dc = calibration_pattern(); obs = ev.forward(dc) >= 1; fp = fit_process(PROCESS, dc, obs)
d_cl = solver.plan(t, fp)
out.update(sh_t=t, sh_dnom=d_nom, sh_rnom=ev.forward(d_nom), sh_cal=dc, sh_obs=obs, sh_dcl=d_cl, sh_rcl=ev.forward(d_cl),
           sh_fit=np.array([fp.gain, fp.core, fp.dx, fp.dy]))
print("shift nominal %.3f closed %.3f fit" % (iou(d_nom, t, ev), iou(d_cl, t, ev)), fp.gain, fp.core, fp.dx, fp.dy)
np.savez_compressed("/private/tmp/claude-501/s/665997255717/scratchpad/vid/data.npz", **out)
# U-Net prediction for the ML scene
import torch
from mlmodel import UNet, predict
net = UNet(); net.load_state_dict(torch.load("unet_nominal.pt", map_location="cpu")); net.eval()
t = out["dots101_t"]; du = np.clip(predict(net, t, PROCESS), 0, PROCESS.cap)
out["dots101_unet_d"] = du
print("unet dots101 IoU %.3f" % iou(du, t))
np.savez_compressed("/private/tmp/claude-501/s/665997255717/scratchpad/vid/data.npz", **out)
