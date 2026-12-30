"""A camera that travels over ground with some detail: focal length, place and direction on every frame.

The background is followed over the whole shot. Most of it lies on one ground, with bumps: that is enough to tell how
the camera moves, how it is tilted and where the ground is, all at once. The world is y up, the ground at 0; its unit
is the height of the camera on the first frame."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def _rot(r):
    th = np.linalg.norm(r, axis=1)[:, None, None] + 1e-12
    k = r[:, :, None] / th
    z = 0 * k[:, 0, 0]
    S = np.stack([np.stack([z, -k[:, 2, 0], k[:, 1, 0]], 1), np.stack([k[:, 2, 0], z, -k[:, 0, 0]], 1), np.stack([-k[:, 1, 0], k[:, 0, 0], z], 1)], 1)
    return np.eye(3) + np.sin(th) * S + (1 - np.cos(th)) * (S @ S)


def tracks(bg, reach=(1, 2, 4, 8, 16, 32), most=420):
    """The same spots of the background on as many frames as possible: (n, 4) track, frame, x, y."""
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for s in reach:
        for a in range(0, bg.T - s, 1 if s < 8 else 2):
            b, l = a + s, bg.link(a, a + s)
            if l is None:
                continue
            m = [x[0] for x in bg.bf.knnMatch(bg.k[a][1], bg.k[b][1], k=2) if len(x) == 2 and x[0].distance < .7 * x[1].distance]
            p, q = np.float64([bg.k[a][0][x.queryIdx].pt for x in m]), np.float64([bg.k[b][0][x.trainIdx].pt for x in m])
            off = np.linalg.norm(cv2.perspectiveTransform(p[:, None], l[0])[:, 0] - q, axis=1)
            for x, e in zip(m, off):  # stones and bumps leave the ground a little
                if e < 3. + .35 * s:
                    parent[find((a, x.queryIdx))] = find((b, x.trainIdx))
    groups = {}
    for a in list(parent):
        groups.setdefault(find(a), []).append(a)
    good = []
    for g in groups.values():
        f = [a[0] for a in g]
        if len(set(f)) == len(f) and len(f) >= min(8, bg.T // 3):  # one spot per frame, or two spots got mixed up
            good.append(g)
    # long ones first, spread over the picture
    good.sort(key=lambda g: -len(g))
    used, out = {}, []
    for g in good:
        x, y = bg.k[g[0][0]][0][g[0][1]].pt
        cell = (g[0][0] // 24, int(x / bg.w * 16), int(y / bg.w * 16))
        if used.get(cell, 0) < 5 and len(out) < most:
            used[cell] = used.get(cell, 0) + 1
            out.append(g)
    return np.array([(k, t, *bg.k[t][0][i].pt) for k, g in enumerate(out) for t, i in g]).reshape(-1, 4)


def solve(bg, shape, log=print, O=None):
    H, W = shape
    T, O = bg.T, tracks(bg) if O is None else O
    if len(O) < 20 * T:
        log("camera: too little detail in the background to follow")
        return None
    def problem(O):
        K = int(O[:, 0].max()) + 1
        k, t, uv = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2:]
        first = np.array([np.nonzero(k == i)[0][0] for i in range(K)])
        n = len(O)

        # x: log f, tilt and roll of the ground, bumps (K), positions on the ground (2 K), rotations and places (6 T)
        def split(x):
            f = np.exp(x[0])
            P = np.c_[x[3 + K:3 + 2 * K], x[3:3 + K], x[3 + 2 * K:3 + 3 * K]]
            c = x[3 + 3 * K:].reshape(T, 6)
            A = _rot(np.array([[x[1], 0, x[2]]]))[0]  # the world to the first camera
            return f, P, _rot(c[:, :3]) @ A, c[:, 3:]

        def off(x):
            f, P, R, C = split(x)
            q = np.einsum("nab,nb->na", R[t], P[k] - C[t])
            z = np.maximum(q[:, 2], 1e-3)
            return np.c_[q[:, 0] / z * f + W / 2 - uv[:, 0], q[:, 1] / z * f + H / 2 - uv[:, 1]]

        def res(x):
            c = x[3 + 3 * K:].reshape(T, 6)
            s = (c[2:] - 2 * c[1:-1] + c[:-2]) * [400, 400, 400, 150, 150, 150]
            return np.r_[off(x).ravel(), s.ravel(), x[3:3 + K] * 12, c[0, :3] * 1e3, (c[0, 3:] - [0, 1, 0]) * 1e3, (x[0] - np.log(1.3 * W)) * 3]
        m = 2 * n + 6 * (T - 2) + K + 7
        S = lil_matrix((m, 3 + 3 * K + 6 * T), dtype=int)
        i = np.arange(n)
        for e in (0, 1):
            S[2 * i + e, 0] = 1; S[2 * i + e, 1] = 1; S[2 * i + e, 2] = 1
            for a in range(3):
                S[2 * i + e, 3 + a * K + k] = 1
            for a in range(6):
                S[2 * i + e, 3 + 3 * K + 6 * t + a] = 1
        for a in range(6):
            for d in range(3):
                S[2 * n + 6 * np.arange(T - 2) + a, 3 + 3 * K + 6 * (np.arange(T - 2) + d) + a] = 1
            S[m - 7 + a, 3 + 3 * K + a] = 1
        S[2 * n + 6 * (T - 2) + np.arange(K), 3 + np.arange(K)] = 1
        S[-1, 0] = 1
        return K, uv, first, split, off, res, S

    # Where to start: a few spots are enough to tell a good guess from a bad one.
    few = np.unique(O[:, 0])[:130]
    K, uv, first, split, off, res, S = problem(O[np.isin(O[:, 0], few)])
    best = None
    for f0 in (1.1 * W, 2. * W):
        for down in (15, 35, 60):
            x = np.zeros(3 + 3 * K + 6 * T)
            x[0], x[1] = np.log(f0), np.pi + np.radians(down)
            A = _rot(np.array([[x[1], 0, 0.]]))[0]
            # spots where the first picture that has them would put them on the ground
            ray = np.c_[(uv[first] - [W / 2, H / 2]) / f0, np.ones(K)] @ A
            hit = np.minimum(ray[:, 1], -.05)
            x[3 + K:3 + 2 * K], x[3 + 2 * K:3 + 3 * K] = -ray[:, 0] / hit, -ray[:, 2] / hit
            x[3 + 3 * K:].reshape(T, 6)[:, 4] = 1
            z = least_squares(res, x, jac_sparsity=S, loss="soft_l1", max_nfev=30, x_scale="jac")
            if best is None or z.cost < best.cost:
                best = z
            log("  start %.0f px, %d deg: cost %.0f, focal %.0f px, looking down %.1f deg" % (f0, down, z.cost, np.exp(z.x[0]), np.degrees(z.x[1]) - 180))
    x0, K0 = best.x, K
    K, uv, first, split, off, res, S = problem(O)
    x = np.zeros(3 + 3 * K + 6 * T)
    x[:3], x[3 + 3 * K:] = x0[:3], x0[3 + 3 * K0:]
    f, _, R, C = split(x)
    at = O[first, 1].astype(int)
    ray = np.einsum("nab,na->nb", R[at], np.c_[(uv[first] - [W / 2, H / 2]) / f, np.ones(K)])
    hit = C[at] - ray * (C[at][:, 1] / np.minimum(ray[:, 1], -.05))[:, None]
    x[3 + K:3 + 2 * K], x[3 + 2 * K:3 + 3 * K] = hit[:, 0], hit[:, 2]
    best = least_squares(res, x, jac_sparsity=S, loss="soft_l1", max_nfev=80, x_scale="jac")
    f, P, R, C = split(best.x)
    e = np.linalg.norm(off(best.x), axis=1)
    log("camera: focal %.0f px, %d spots, %.2f px off (median), travels %.2f of its height, bumps %.3f" % (f, K, np.median(e), np.linalg.norm(np.diff(C, axis=0), axis=1).sum(), np.abs(P[:, 1]).mean()))
    if np.median(e) > 1.5 * W / 1280:
        log("The path of the camera is NOT used: %.2f px off, and %.1f is the most that can be trusted. So nobody knows yet how far the camera looks down." % (np.median(e), 1.5 * W / 1280))
        return None
    # A camera that hardly travels says little about the tilt of the ground: how sure is it?
    from scipy.sparse import csc_matrix, eye
    from scipy.sparse.linalg import splu
    J = csc_matrix(best.jac)
    H_ = splu((J.T @ J + 1e-9 * eye(J.shape[1])).tocsc())
    b = np.zeros((J.shape[1], 2))
    b[1, 0] = b[2, 1] = 1
    doubt = float(np.degrees(np.sqrt(max(H_.solve(b)[[1, 2], [0, 1]].max(), 0)) * max(np.median(e), .1) * 3))
    log("the tilt of the ground is sure to about %.1f degrees" % doubt)
    # Bumps and tilt trade places: the ground is the plane that most spots lie on.
    w = np.ones(K)
    for _ in range(30):
        c = (P * w[:, None]).sum(0) / w.sum()
        up = np.linalg.svd((P - c) * w[:, None] ** .5, full_matrices=False)[2][2]
        far = (P - c) @ up
        w = 1 / np.maximum(np.abs(far), .15 * np.abs(far).mean() + 1e-9)
    up = up * np.sign(up[1])
    v, u = np.cross(up, [0, 1., 0]), up[1]
    X = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    A = np.eye(3) + X + X @ X / (1 + u)
    P, C, R = (P - c) @ A.T, (C - c) @ A.T, R @ A.T
    high = C[0, 1]
    P, C = P / high, C / high
    shift = np.array([C[0, 0], 0, C[0, 2]])
    P, C = P - shift, C - shift
    log("the ground: tilted %.1f degrees against the first guess, bumps of %.3f; the camera looks down %.1f degrees" % (np.degrees(np.arccos(min(1, u))), np.abs(P[:, 1]).mean(), np.degrees(np.arcsin(-R[0][2, 1]))))
    return dict(f=f, R=R, t=-np.einsum("tab,tb->ta", R, C), level=1, spots=P, off=float(np.median(e)), doubt=doubt, bumps=float(np.abs(P[:, 1]).mean()),
                way=float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()))
