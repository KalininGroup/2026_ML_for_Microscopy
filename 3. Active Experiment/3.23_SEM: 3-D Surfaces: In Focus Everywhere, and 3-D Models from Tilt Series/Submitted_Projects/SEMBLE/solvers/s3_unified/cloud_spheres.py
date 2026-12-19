"""Sphere fit to a point cloud (scale-free): vote for centres with the normals, least-squares refit."""
import numpy as np, open3d as o3d


def cloud_spheres(P, tau, roi):
    """-> spheres (x, y, z, R), substrate height."""
    h, e = np.histogram(P[:, 2], bins=np.arange(-7.5 * tau, 7.5 * tau, 0.2 * tau)); z0 = e[h.argmax()] + 0.1 * tau          # substrate
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P[P[:, 2] > z0 + 2 * tau])).voxel_down_sample(tau)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=4 * tau, max_nn=60))
    pc.orient_normals_towards_camera_location(np.array([0.0, 0.0, 20 * roi]))
    Q, N = np.asarray(pc.points), np.asarray(pc.normals)
    free = np.ones(len(Q), bool); sph = []
    radii = np.arange(0.045 * roi, 0.17 * roi, 0.005 * roi)
    for it in range(200):
        idx = np.where(free)[0]
        if len(idx) < 80:
            break
        V = np.concatenate([Q[idx] - r * N[idx] for r in radii])
        R = np.repeat(radii, len(idx))
        key = np.column_stack([np.floor(V / (2 * tau)), np.round(R / (0.005 * roi))]).astype(np.int64)
        u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        best = None
        for k in np.argsort(-cnt / (u[:, 3] * 0.005 * roi))[:30]:                    # votes per radius: area-fair
            m = inv.ravel() == k
            c, r = V[m].mean(0), R[m].mean()
            for win in (3 * tau, 2.25 * tau, 1.75 * tau, 1.5 * tau):                             # refit on the supporting points
                d = np.linalg.norm(Q - c, axis=1) - r
                s = free & (np.abs(d) < win)
                if s.sum() < 60:
                    break
                A = np.column_stack([2 * Q[s], np.ones(s.sum())]); b = (Q[s] ** 2).sum(1)
                x = np.linalg.lstsq(A, b, rcond=None)[0]
                c, r = x[:3], np.sqrt(max(x[3] + x[:3] @ x[:3], 1e-6))
            d = np.linalg.norm(Q - c, axis=1) - r
            s = free & (np.abs(d) < 1.5 * tau)
            cover = s.sum() * tau ** 2 / (4 * np.pi * r * r)                  # share of the sphere with data
            if 0.045 * roi < r < 0.17 * roi and c[2] - r > z0 - 7 * tau and cover > 0.12 and (best is None or s.sum() > best[0]):
                best = (s.sum(), c, r)
        if best is None:
            break
        _, c, r = best
        sph.append([*c, r])
        free &= np.linalg.norm(Q - c, axis=1) > r + 1.75 * tau
    return np.array(sph).reshape(-1, 4), float(z0)
