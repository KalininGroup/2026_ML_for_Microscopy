"""Check the torch twin against the original numpy simulator (forward + adjoint, several processes)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from twin_torch import *

rng = np.random.default_rng(0)
worst = 0
for proc in (NOMINAL, PUBLIC_SHIFT, HIDDEN_SHIFT, replace(NOMINAL, dx=-5, dy=4, gain=1.1, core=1.0)):
    np_twin, t_twin = TwinLitho(proc), TorchTwin(proc)
    for _ in range(3):
        a = rng.uniform(0, 4, (80, 80))
        f_np, f_t = np_twin.forward(a), t_twin.forward(to_t(a))[0, 0].numpy()
        j_np, j_t = np_twin.adjoint(a), t_twin.adjoint(to_t(a))[0, 0].numpy()
        worst = max(worst, np.abs(f_np - f_t).max(), np.abs(j_np - j_t).max())
print('max abs difference torch vs numpy (forward & adjoint):', worst)
assert worst < 2e-4
# autograd sanity: gradient of exposure-MSE wrt dose equals adjoint(residual)
proc = NOMINAL; np_twin, t_twin = TwinLitho(proc), TorchTwin(proc)
m = geometry('lines', 100); d = torch.tensor(1.6 * m, dtype=torch.float32)[None, None].requires_grad_()
loss = 0.5 * ((t_twin.forward(d) - 1.4 * to_t(m)) ** 2).sum(); loss.backward()
g_np = np_twin.adjoint(np_twin.forward(1.6 * m) - 1.4 * m)
print('autograd vs adjoint max diff:', np.abs(d.grad[0, 0].numpy() - g_np).max())
assert np.abs(d.grad[0, 0].numpy() - g_np).max() < 5e-3
print('OK')
