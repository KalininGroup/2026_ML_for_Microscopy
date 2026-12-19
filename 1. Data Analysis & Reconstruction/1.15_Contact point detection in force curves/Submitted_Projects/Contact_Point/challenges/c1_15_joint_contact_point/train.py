"""Trains one member of the joint network on curves drawn during the training: none is seen twice by design of the random stream except for `--reuse` passes over a pool.
Usage: python train.py --seed 0 --out weights/m0.pt --waves waves.npz [--steps 10000] [--colleague .35] [--skip layer,relax,drag] [--families linear,...]"""
import argparse, time, numpy as np, torch
import lever_sim, colleague_curves, leftover, network as net


def mix(n, waves, g, colleague, skip=(), families=None, unknown=.25, left=None):
    """inputs and the two labels; a share `colleague` of his curves; for a quarter of ours the height, the lever and the points are withheld"""
    nj = int(n * colleague); X, T = [], []; dv = waves.device
    if nj: q = colleague_curves.simulate(nj, g, families); X.append(net.prepare(q['x'])); T.append(torch.stack([q['ft'], q['sm']], 1))
    b = lever_sim.batch(n - nj, waves, g, skip=skip); x, ft, sm = b['x'], b['ft'], b['sm']; m = len(x); r = int(torch.randint(-6, 7, (1,), generator=g, device=dv)); P = b['P'] * (1 + .04 * torch.randn(m, 1, generator=g, device=dv)); k = int(m * unknown)
    if left is not None:          # what the simulator cannot explain on real curves, from other pixels than those of the test, at a random place and size
        q = left[torch.randint(0, len(left), (m,), generator=g, device=dv)]; k2 = torch.randint(-12, 13, (1,), generator=g, device=dv).item(); size = (x[:, 60:312] - x[:, 60:312].mean(1, keepdim=True)).std(1, keepdim=True).clamp(max=12); x = x + q.roll(k2, 1) * size * 1.4 * torch.rand(m, 1, generator=g, device=dv) * (torch.rand(m, 1, generator=g, device=dv) < .7)
    x = x.roll(r, 1); ft, sm = [torch.where(v < 0, v, v + r) for v in (ft, sm)]; per = b['period'] * (1 + .02 * torch.randn(m, generator=g, device=dv)); X += [net.prepare(x[:k]), net.prepare(x[k:], P[k:], per[k:], b['raw'][k:])]; T.append(torch.stack([ft, sm], 1))
    X, T = torch.cat(X), torch.cat(T); T = torch.where(T > 314, 314., T); p = torch.randperm(len(X), generator=g, device=dv); return X[p], T[p]


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--seed', type=int, default=0); A('--out', required=True); A('--waves', required=True); A('--steps', type=int, default=10000); A('--batch', type=int, default=1024); A('--colleague', type=float, default=.35); A('--skip', default=''); A('--families', default=''); A('--left', default=''); A('--mem', type=float, default=1.); A('--ch', type=int, default=96); A('--pool', type=int, default=131072); A('--reuse', type=int, default=2); a = ap.parse_args()
    dv = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.manual_seed(a.seed); torch.set_float32_matmul_precision('high'); torch.cuda.set_per_process_memory_fraction(a.mem) if a.mem < 1 and dv == 'cuda' else None; g = torch.Generator(dv).manual_seed(9000 + a.seed); gv = torch.Generator(dv).manual_seed(4242); waves = torch.tensor(np.load(a.waves)['waves'], device=dv)
    kw = dict(colleague=a.colleague, skip=tuple(filter(None, a.skip.split(','))), families=list(filter(None, a.families.split(','))) or None, left=torch.tensor(leftover.load(a.left), device=dv) if a.left else None); V = mix(20000, waves, gv, a.colleague, left=kw['left']); M = net.Net(a.ch).to(dv); E = {k: v.clone() for k, v in M.state_dict().items()}; F = torch.compile(M) if dv == 'cuda' else M; opt = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=1e-4, fused=dv == 'cuda'); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=.1); t0 = time.time(); order = iter(())
    print(vars(a), sum(p.numel() for p in M.parameters()), 'weights', flush=True)
    for step in range(a.steps):
        i = next(order, None)
        if i is None: X, T = mix(a.pool, waves, g, **kw); order = iter([torch.arange(k, k + a.batch, device=dv) for k in range(0, len(X) - a.batch + 1, a.batch)] * a.reuse); i = next(order)
        with torch.autocast(dv, dtype=torch.bfloat16): o = F(X[i])
        y = torch.stack([net.target(T[i, 0]), net.target(T[i, 1])], 1); loss = -(y * torch.log_softmax(o, -1)).sum(-1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); sch.step()
        with torch.no_grad():
            d = min(.999, step / (step + 100.)); [E[k].lerp_(v, 1 - d) for k, v in M.state_dict().items()]
        if step % 1000 == 999 or step == a.steps - 1:
            S = net.Net(a.ch).to(dv); S.load_state_dict(E); S.eval(); m, s, no = net.predict([S], V[0], 2048); c = V[1][:, 0] >= 0; e = (m - V[1]).abs()[c]
            print('  seed %d step %d loss %.3f | validation, error in samples: first touch median %.2f, 90 %% %.1f, above 5 %.3f; minimum %.2f, %.1f, %.3f; no contact found %.2f, false %.3f (%.0f s)' % (a.seed, step + 1, loss.item(), *[v for j in (0, 1) for v in (e[:, j].median(), e[:, j].quantile(.9), (e[:, j] > 5).float().mean())], (no[~c, 0] > .5).float().mean(), (no[c, 0] > .5).float().mean(), time.time() - t0), flush=True)
    torch.save(dict(members=[{k: v.half().cpu() for k, v in E.items()}], ch=a.ch, args=vars(a)), a.out)


if __name__ == '__main__': main()
