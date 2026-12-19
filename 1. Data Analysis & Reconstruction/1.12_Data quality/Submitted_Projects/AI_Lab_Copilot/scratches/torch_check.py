"""Check that PyTorch coexists with the MKL numpy and numba in the microhack env."""
import sys

order = sys.argv[1] if len(sys.argv) > 1 else "numpy-first"
if order == "torch-first":
    import torch
    import numpy as np
else:
    import numpy as np
    import torch
import numba

a = np.random.default_rng(0).standard_normal((500, 500))
print(order, "| numpy", np.__version__, "BLAS ok", float((a @ a).sum()) != 0.0)


@numba.njit(parallel=True, cache=False)
def psum(x):
    s = 0.0
    for i in numba.prange(x.shape[0]):
        s += x[i].sum()
    return s


print("numba", numba.__version__, "parallel ok", abs(psum(a) - a.sum()) < 1e-6, "layer", numba.threading_layer())
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.version.cuda)
t = torch.from_numpy(a)
print("cpu matmul ok", bool(torch.allclose(t @ t, torch.from_numpy(a @ a))))
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    g = t.cuda().float()
    r1 = (g @ g).cpu()
    r2 = (g @ g).cpu()
    print("gpu matmul repeatable bit for bit", bool(torch.equal(r1, r2)))
    conv = torch.nn.Conv2d(2, 8, 3, padding=1).cuda()
    x = torch.randn(1, 2, 64, 1024, device="cuda")
    with torch.no_grad():
        y1, y2 = conv(x).cpu(), conv(x).cpu()
    print("gpu conv repeatable bit for bit", bool(torch.equal(y1, y2)))
