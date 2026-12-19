import pickle, math, numpy as np
out = pickle.load(open("<repo>/results/factory_runs/1218-022252_find_particles_B/lab/find_particles/exp1.pkl", "rb"))
for seed, params, P, det in out:
    D = np.array([[d[0], d[1]] for d in det])
    P2 = np.array([[p[0], p[1]] for p in P])
    print(seed, "truth x", P2[:, 0].min().round(), P2[:, 0].max().round(), "y", P2[:, 1].min().round(), P2[:, 1].max().round())
    print("  det x", D[:, 0].min().round(), D[:, 0].max().round(), "y", D[:, 1].min().round(), D[:, 1].max().round())
    miss = [p for p in P if not any(math.hypot(p[0] - d[0], p[1] - d[1]) <= 0.5 * p[2] + 5 for d in det)]
    M = np.array([[p[0], p[1]] for p in miss])
    print("  missed any particle", len(miss), "of", len(P))
    print("  hist x", np.histogram(M[:, 0], bins=np.linspace(-4000, 4000, 9))[0], "all", np.histogram(P2[:, 0], bins=np.linspace(-4000, 4000, 9))[0])
    print("  hist y", np.histogram(M[:, 1], bins=np.linspace(-4000, 4000, 9))[0], "all", np.histogram(P2[:, 1], bins=np.linspace(-4000, 4000, 9))[0])
