"""Draws a mesh the way it is: every triangle, the nearest one in front, smooth light. Only numpy, no graphics card.

A lighter mesh, drawn triangle by triangle, shows holes that the real one does not have, and a good rig looks broken."""
import cv2
import numpy as np


def normals(X, F):
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    N = np.stack([sum(np.bincount(F[:, k], n[:, a], len(X)) for k in range(3)) for a in range(3)], 1)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def seen(q, z, F, h, w):
    """What every pixel shows: (pixels, triangles, where in the triangle). q: corners in pixels, z: how far away."""
    p, d = q[F].astype(np.float32), z[F].astype(np.float32)
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    lo, hi = (np.nan_to_num(v, nan=-9., posinf=-9., neginf=-9.) for v in (np.ceil(p.min(1) - .501), np.floor(p.max(1) - .499)))  # the pixels whose middle can be inside
    ok = (np.abs(area) > 1e-9) & (hi >= 0).all(1) & (hi >= lo).all(1) & (lo[:, 0] < w) & (lo[:, 1] < h) & (d.min(1) > -1e9)
    lo, hi = np.maximum(lo[ok], 0).astype(np.int64), np.minimum(hi[ok], [w - 1, h - 1]).astype(np.int64)
    ids, p, d, area = np.flatnonzero(ok), p[ok], d[ok], area[ok]
    wide = np.maximum(hi[:, 0] - lo[:, 0] + 1, 0)
    many = wide * np.maximum(hi[:, 1] - lo[:, 1] + 1, 0)
    out = [], [], [], []
    cut = np.searchsorted(np.cumsum(many), np.arange(2_000_000, many.sum() + 1, 2_000_000))  # not everything in memory at once
    for part in np.split(np.arange(len(ids)), np.unique(cut)):
        if not len(part):
            continue
        i = np.repeat(part, many[part])
        k = np.arange(len(i)) - np.repeat(np.cumsum(many[part]) - many[part], many[part])
        x, y = lo[i, 0] + k % wide[i], lo[i, 1] + k // wide[i]
        px, py, t = x + np.float32(.5), y + np.float32(.5), p[i]
        a = ((t[:, 1, 0] - px) * (t[:, 2, 1] - py) - (t[:, 2, 0] - px) * (t[:, 1, 1] - py)) / area[i]
        b = ((t[:, 2, 0] - px) * (t[:, 0, 1] - py) - (t[:, 0, 0] - px) * (t[:, 2, 1] - py)) / area[i]
        c = 1 - a - b
        on = (a > -1e-4) & (b > -1e-4) & (c > -1e-4)
        i, bary = i[on], np.stack([a[on], b[on], c[on]], 1)
        out[0].append(y[on] * w + x[on])
        out[1].append(i)
        out[2].append(bary)
        out[3].append((bary * d[i]).sum(1))
    if not out[0]:
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3))
    pixel, i, bary, deep = (np.concatenate(v) for v in out)
    first = np.full(h * w, -1)
    order = np.argsort(-deep, kind="stable")  # the nearest one last: it stays
    first[pixel[order]] = order
    pixel = np.flatnonzero(first >= 0)
    k = first[pixel]
    return pixel, ids[i[k]], bary[k]


def draw(im, q, z, X, F, colour, eye, light, fine=1.5, N=None):
    """The mesh on this picture. X: the corners in space; colour: (corners, 3), blue green red, 0 to 255; eye, light: directions, towards them."""
    h, w = im.shape[:2]
    H, W = int(round(h * fine)), int(round(w * fine))
    N = normals(X, F) if N is None else N
    pixel, tri, bary = seen(q * [W / w, H / h], z, F, H, W)
    big = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR).reshape(-1, 3)
    c = F[tri]
    n = (N[c] * bary[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    n = np.where((n @ eye)[:, None] < 0, -n, n)  # a sheet of skin has two sides
    big[pixel] = np.clip((colour[c] * bary[..., None]).sum(1) * np.clip(.24 + .78 * (n @ (light / np.linalg.norm(light))), .1, 1)[:, None], 0, 255)
    return cv2.resize(big.reshape(H, W, 3), (w, h), interpolation=cv2.INTER_AREA)
