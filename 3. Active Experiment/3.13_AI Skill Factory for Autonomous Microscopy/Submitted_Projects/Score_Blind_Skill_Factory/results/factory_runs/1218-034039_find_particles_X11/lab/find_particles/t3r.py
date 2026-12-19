import numpy as np, importlib.util, warnings, time
warnings.filterwarnings("ignore")
BASE = "results/factory_runs/1218-034039_find_particles_X11/"
L = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", BASE + "loop1/find_particles/try3/skill.py")
sk = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk)
z = np.load(L + 't3d_seed2.npz', allow_pickle=True)
a = z['img_-2000'].astype(float)
rng = np.random.default_rng(1)
H = 1024
def shifted(img, dr, dc):
    out = np.full_like(img, np.median(img))
    # B[y] = A[y - d]
    r0, r1 = max(0, dr), H + min(0, dr); c0, c1 = max(0, dc), H + min(0, dc)
    out[r0:r1, c0:c1] = img[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out
noise_sd = np.std(a[100:300, 100:300]) * 0.5
A = sk._prep(a + rng.normal(0, noise_sd, a.shape))
for true, exp in (((-560, 80), (-560, 80)), ((-560, 80), (-420, 20)), ((-300, 560), (-420, 420)), ((-610, 530), (-420, 420)), ((0, -540), (60, -400)), ((300, 300), (-100, -100))):
    B = sk._prep(shifted(a, *true) + rng.normal(0, noise_sd, a.shape))
    t0 = time.time()
    d, q = sk._register(A, B, np.array(exp, float))
    print('true', true, 'expected', exp, '->', None if d is None else np.round(d, 2), 'q %.1f' % q, '%.1fs' % (time.time() - t0))
# a pure-noise pair: what q does a wrong lock give?
B = sk._prep(rng.normal(0, 1, a.shape) * 0 + a[::-1, ::-1] + rng.normal(0, noise_sd, a.shape))
d, q = sk._register(A, B, np.array([-500.0, 100.0]))
print('unrelated image pair ->', d, 'q %.1f' % q)
