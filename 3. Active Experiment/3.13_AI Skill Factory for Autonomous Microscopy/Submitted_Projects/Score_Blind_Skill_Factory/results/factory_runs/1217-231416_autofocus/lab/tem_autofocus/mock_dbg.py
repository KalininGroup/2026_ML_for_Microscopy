import sys
exec(open("<repo>/results/factory_runs/1217-231416_autofocus/lab/tem_autofocus/mock_test.py").read().split("worst = 0")[0])
for z0 in (2.9e-6, 1.5e-6, -0.6e-6):
    m = Mock(0.0, seed=0)
    m.z = z0
    rig = mod._Rig(m)
    s_a = rig.pair(z0)
    s_b = rig.pair(z0 + 1e-6)
    k = (s_b - s_a) / 1e-6
    print(z0, "s_a", s_a, "s_b", s_b, "k", k, mod._aligned(s_a, k), mod._aligned(s_b, k), np.sqrt(k @ k) * 1e-6)
