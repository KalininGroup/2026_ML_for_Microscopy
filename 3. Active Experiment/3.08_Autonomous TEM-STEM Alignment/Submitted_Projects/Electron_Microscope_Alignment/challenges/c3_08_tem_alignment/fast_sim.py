"""The Ronchigram model of drift_solver.py with its gradient written by hand, for computers without a GPU.

Same formulas and same numbers as the automatic gradient (check_fast.py), in about a third of the time: only the pixels inside the aperture and inside
the cone being fitted are computed, and each thread works on one image at a time, so that the numbers stay in the processor's fast memory."""
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from ronch_sim import N


def cores():
    """Processor threads this program may use."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(n, int(os.environ.get("OMP_NUM_THREADS") or n)))


class FastGrad:
    def __init__(self, sim, workers=None):
        self.workers = workers or min(8, cores())
        self.pool = ThreadPoolExecutor(self.workers, initializer=torch.set_num_threads, initargs=(1,))
        self.inside = torch.nonzero(sim.A.flatten() > 0)[:, 0]      # the only pixels where the beam is not zero
        self.A = sim.A.flatten()[self.inside]
        self.BL = torch.cat([sim.B, sim.L])[:, self.inside]         # phase per unit of each aberration and of each shift (the last 2)
        ax, ay = sim.ax.flatten(), sim.ay.flatten()
        self.idx = torch.stack([i.flatten() for i in sim.idx])      # each detector pixel is read between 4 pixels of the calculation
        self.wt = torch.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay])

    def __call__(self, p, s, film, amp, m):
        """p: images x aberrations, s: images x 2, film: N x N, amp: images x W x W (square root of the data), m: W x W weights.
        Returns the misfit and its gradients with respect to p, s and film."""
        q = torch.cat([p, s], 1); sel = torch.nonzero(m.flatten() > 1e-7)[:, 0]
        w = m.flatten()[sel] / (m.sum() * len(p)); idx, wt = self.idx[:, sel], self.wt[:, sel]; T = torch.complex(film.cos(), film.sin())
        out = list(self.pool.map(lambda j: self.one(q[j], T, amp[j].flatten()[sel], w, idx, wt), range(len(q))))
        loss, gq, gf = (torch.stack(v) for v in zip(*out))
        return loss.sum(), gq[:, :-2], gq[:, -2:], gf.sum(0)

    def one(self, q, T, amp, w, idx, wt):
        with torch.no_grad():
            chi = q @ self.BL; P = torch.complex(self.A * chi.cos(), -self.A * chi.sin())
            F = torch.zeros(N * N, dtype=torch.complex64); F[self.inside] = P
            u = torch.fft.ifft2(F.view(N, N)) * T
            v = torch.fft.fft2(u).flatten()[idx]                                       # 4 neighbours x pixels
            I = ((v.real ** 2 + v.imag ** 2) * wt).sum(0); r = I.clamp(min=1e-6).sqrt(); d = r - amp
            g = torch.where(I > 1e-6, d / r * w, 0.) * 2                               # twice the gradient with respect to the intensity
            G = torch.zeros(N * N, dtype=torch.complex64).index_add_(0, idx.flatten(), (v * (g * wt)).flatten())
            U = torch.fft.ifft2(G.view(N, N), norm="forward")                          # back through the second transform
            D = torch.fft.fft2(U * T.conj(), norm="forward").flatten()[self.inside]    # and through the first
            return (d ** 2 * w).sum(), self.BL @ (D.real * P.imag - D.imag * P.real), U.imag * u.real - U.real * u.imag
