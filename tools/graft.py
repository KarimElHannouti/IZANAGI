"""A good part for a torn one: a head, a foot, a tail. From another animal, or from a model that an AI made from one picture.

Two places on each say everything: the tip of the part (the nose) and where it is cut (the neck). The new part is laid on the
line between them, sized to it, its cut edge is given the shape of the edge that it meets, and the two are joined as solids.
Nothing here knows what a dog is, so it works for any animal."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

from solid import Field, cling, split

UP = np.array([0., 1., 0.])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def frame(u, seen):
    """Axes across a line that goes along u: (side, over, u). A line that stands upright is held by where it was seen from."""
    side = np.cross(UP, u)
    if np.linalg.norm(side) < .35:
        side = np.cross(np.cross(u, seen), u) * np.sign(np.dot(seen, [.3, 0, 1]) or 1)
    side = unit(side)
    return np.stack([side, np.cross(u, side), u])


def section(field, S, o, R, wide):
    """The body cut across at o: its middle there, half its width and height, and how far around it reaches."""
    t = np.linspace(-wide, wide, 121)
    A, B = np.meshgrid(t, t, indexing="ij")
    p = o + A[..., None] * R[0] + B[..., None] * R[1]
    lab, k = ndimage.label(field.at(S, p) < 0)
    if not k:
        raise SystemExit("ERROR: There is nothing where you want to cut. Click on the middle of the neck.")
    m = lab == min((np.hypot(A[lab == q], B[lab == q]).min(), q) for q in range(1, k + 1))[1]
    a, b = A[m], B[m]
    return p[m].mean(0), 2 * np.array([a.std(), b.std()]), np.hypot(a - a.mean(), b - b.mean()).max()


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.stack([np.bincount(F.ravel(), np.repeat(n[:, k], 3), len(V)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def ahead(field, S, tip, o, u, r):
    """The part of the solid S beyond the cut that hangs together with the tip: a leg that reaches as far is another part."""
    lab, k = ndimage.label((S < 0) & (field.beyond(o, u) > 0))
    if not k:
        raise SystemExit("ERROR: There is nothing beyond the cut.")
    at = np.argwhere(lab > 0)
    p = np.stack([field.axes[i][at[:, i]] for i in range(3)], 1)
    return lab == lab[tuple(at[((p - tip) ** 2).sum(1).argmin()])]


def graft(V, F, mine, X, G, its, log=print):
    """(V, F) with a part of (X, G). mine, its: (tip, cut, seen from) on the one and on the other. Also returns which points are new,
    and which points of V are gone."""
    size = np.ptp(V, axis=0).max()
    (tip, o, way), (tip2, q, way2) = [[np.asarray(k, float) for k in line] for line in (mine, its)]
    if min(np.linalg.norm(tip - o) / size, np.linalg.norm(tip2 - q) / np.ptp(X, axis=0).max()) < .02:
        raise SystemExit("ERROR: The tip and the cut are the same place. Click on the end of the part first, then on where it is cut.")
    s = np.linalg.norm(tip - o) / np.linalg.norm(tip2 - q)
    R, P = frame(unit(tip - o), way), frame(unit(tip2 - q), way2)
    Y = s * (X - q) @ (R.T @ P).T + o
    u, h = R[2], size / 260
    near = np.linalg.norm(Y - o, axis=1) < 2.5 * np.linalg.norm(tip - o)  # the rest of the other animal is not needed
    f = Field(np.minimum(V.min(0), Y[near].min(0)) - 6 * h, np.maximum(V.max(0), Y[near].max(0)) + 6 * h, h)
    A = f.mesh(V, F)
    wide = .8 * np.linalg.norm(tip - o)
    c, r, most = section(f, A, o, R, wide)
    c2, r2, most2 = section(f, f.mesh(Y, G), o, R, wide)
    log("the cut: %.0f x %.0f on yours, %.0f x %.0f on the new part (1000 = the whole animal)" % (*(1000 * r / size), *(1000 * r2 / size)))
    # The edge of the new part gets the place and the shape of the edge it meets; towards the tip it keeps its own.
    d = (Y - o) @ u
    k = 1 - smooth(d / min(1.6 * r2.max(), .55 * np.linalg.norm(tip - o)))
    local = (Y - c2) @ R.T
    Z = Y + k[:, None] * ((local * np.r_[r / r2, 1.]) @ R + c - Y)
    B = f.mesh(Z, G)
    gone = ahead(f, A, tip, c, u, most)
    soft = .5 * r.min()
    fresh = ahead(f, B, Z[((Y - tip) ** 2).sum(1).argmin()], c, u, most)
    apart = lambda m: ndimage.distance_transform_edt(~m).astype(np.float32) * h
    S = np.minimum(np.maximum(A, h - apart(gone)), np.maximum(B, apart(fresh) - 1.01 * h))
    # At the cut the one shape turns into the other, a little before it and a little after.
    t = f.beyond(c, u)
    w = smooth(.5 + t / (2 * soft)).astype(np.float32)
    g = np.sqrt(np.maximum((f.X - c[0]) ** 2 + (f.Y - c[1]) ** 2 + (f.Z - c[2]) ** 2 - t * t, 0))
    g = np.where(np.abs(t) < soft, 1 - smooth((g / most - 1.1) / .3), 0).astype(np.float32)
    S += g * ((1 - w) * A + w * B - S)
    M, H = clean(*f.skin(ndimage.gaussian_filter(S, .6)))
    fresh, gone = [ndimage.binary_dilation(m, iterations=2).astype(np.float32) for m in (fresh, gone)]
    # The grid is coarse for a face: its triangles are cut in four and laid on the skin that they were made from.
    M, H = split(M, H, f.at(fresh, M) > .5)
    new = f.at(fresh, M) > .5
    free = smooth((np.abs((M - c) @ u) - soft) / (2 * soft))[:, None]
    free[new & ((M - c) @ u < soft)] = 0
    N, go, sure = normals(M, H), np.zeros_like(M), np.zeros(len(M), bool)
    for part, (P_, Q_) in ((new, (Z, G)), (~new, (V, F))):
        lie, ok = cling(M[part], N[part], P_, Q_, 1.6 * h)
        go[part], sure[part] = lie - M[part], ok
    A = around(H, len(M))
    for i in range(24):  # where there was none, like the skin next to it
        go = np.where(sure[:, None], go, A @ go)
    for i in range(2):
        go = .5 * go + .5 * (A @ go)
    M += free * go
    old = f.at(gone, V) > .5
    log("joined: %d points, %.0f%% of them in the new part" % (len(M), 100 * new.mean()))
    return M, H, new, old, c


def around(H, n):
    """The mean of the points next to a point."""
    e = np.unique(np.sort(np.concatenate([H[:, [0, 1]], H[:, [1, 2]], H[:, [2, 0]]]), 1), axis=0)
    N = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    return diags(1 / np.asarray(N.sum(1)).ravel()) @ N


def clean(M, H, rounds=6):
    """The largest piece, evened out without shrinking."""
    e = np.concatenate([H[:, [0, 1]], H[:, [1, 2]]])
    _, piece = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(M),) * 2), directed=False)
    main = piece == np.bincount(piece).argmax()
    M, H = M[main], (np.cumsum(main) - 1)[H[main[H].all(1)]]
    N = around(H, len(M))
    for k in (.5, -.53) * rounds:
        M = M + k * (N @ M - M)
    return M, H
