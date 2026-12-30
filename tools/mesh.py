"""The mesh before it gets a rig: look at it from all sides, close what is torn, or repair it in ZBrush or Maya.

A torn or melted face is closed skin like the rest, so no program can tell it from a real one: a person has to look, and to
point at it. heal() takes the crumpled skin around that place away and lays a smooth one from edge to edge. part() puts the
head of a good model in the place of a torn one. ActionMesh makes the shape, IZANAGI makes it move. A repaired shape therefore gets the motion of the old one: every spot goes with the old
skin next to it, and a part that was not there before goes with what it grows on.

    python mesh.py look  --mesh animated.glb                                   is_the_mesh_good.jpg, mesh_moves.jpg and mesh_from_all_sides.jpg next to it
    python mesh.py heal  --mesh animated.glb --at 2,310,250 --at 0,400,220     healed.obj next to it, and the picture again. Side of the picture
                                                                               (0 1 above, 2 3 below) and the pixel in it, 640 x 480; one after the other
    python mesh.py smooth --mesh animated.glb --at 2,310,250 --at 3,300,240    smooth.obj: takes a seam, a fold or a hollow away, all places at once. Not for toes or a mouth
    python mesh.py look  --mesh animated.glb --part head.glb                   part_from_all_sides.jpg next to animated.glb
    python mesh.py part  --mesh animated.glb --part head.glb --mine 2,40,230,2,170,200 --its 1,65,235,1,320,260
                                                                               repaired.npz: tip and cut (nose, neck) on the picture of the one and of the other
    python mesh.py save  --mesh animated.glb                                   mesh_to_repair.obj next to it
    python mesh.py use   --mesh animated.glb --repaired mesh_to_repair.obj     repaired.npz next to it, takes the place of animated.glb
    python mesh.py fit   --mesh animated.glb --clean sample.glb                the same, with a clean model that an AI made from first_frame.png:
                                                                               it is turned, sized and bent until it lies on the old one"""
import argparse
import os
import sys

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from izanagi.solver.glb import load_animated_glb
from izanagi.solver.volume import weld


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.zeros_like(V)
    for k in range(3):
        np.add.at(out, F[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)


def _seen_from(V, way, w, h, up=np.array([0., 1., 0.])):
    """The axes of the picture, the mesh along them, and its place in a picture of w x h."""
    way = way / np.linalg.norm(way)
    right = np.cross(up, way)
    right /= np.linalg.norm(right)
    axes = np.stack([right, np.cross(way, right), way])
    x = V @ axes.T
    low, high = x[:, :2].min(0), x[:, :2].max(0)
    s = min(w * .9 / (high[0] - low[0]), h * .9 / (high[1] - low[1]))
    return axes, x, np.stack([w / 2 + (x[:, 0] - (low + high)[0] / 2) * s, h / 2 - (x[:, 1] - (low + high)[1] / 2) * s], 1)


def whole(X, G):
    """A model from a picture has scraps that float around it: they go."""
    A = coo_matrix((np.ones(2 * len(G)), (G[:, [0, 1]].ravel(), G[:, [1, 2]].ravel())), shape=(len(X),) * 2)
    own = connected_components(A, directed=False)[1]
    keep = np.isin(own, np.flatnonzero(np.bincount(own) > .02 * len(X)))
    return X[keep], (np.cumsum(keep) - 1)[G[keep[G].all(1)]]


def picture(V, F, N, way, w, h):
    """The mesh in grey clay, seen by somebody who stands at `way` and looks at its middle."""
    axes, x, p = _seen_from(V, way, w * 2, h * 2)
    n = N @ axes.T
    a, b = np.array([-.45, .65, .6]), np.array([.8, .1, .35])
    light = .16 + .72 * np.clip(n @ (a / np.linalg.norm(a)), 0, 1) + .22 * np.clip(n @ (b / np.linalg.norm(b)), 0, 1)
    tone = (np.clip(light[F].mean(1), 0, 1)[:, None] * [205, 214, 222]).astype(int)
    im = np.full((h * 2, w * 2, 3), 36, np.uint8)
    q = np.round(p[F] * 8).astype(np.int32)
    order = np.argsort(x[F, 2].mean(1))
    front = np.cross(x[F[:, 1]] - x[F[:, 0]], x[F[:, 2]] - x[F[:, 0]])[:, 2] > 0
    for i in order[front[order]]:
        cv2.fillConvexPoly(im, q[i], tone[i].tolist(), cv2.LINE_8, 3)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def load(path):
    """The first pose, without seams, its skin looking outwards. An OBJ too: what heal or smooth wrote, for the next round."""
    if path.lower().endswith(".obj"):
        V, F = read_obj(path)
        V, F, _ = weld(np.asarray(V, float), np.asarray(F))
    else:
        anim = load_animated_glb(path, still=1)
        V, F, _ = weld(np.asarray(anim.rest, float), np.asarray(anim.faces))
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    a, b, c = (V[F[:, k]] - V.mean(0) for k in range(3))
    return V, F[:, [0, 2, 1]] if (np.cross(a, b) * c).sum() < 0 else F


def sides(V):
    """From where the four pictures are taken: a body is long one way, and its face is at one of the two ends."""
    flat = V[:, [0, 2]] - V[:, [0, 2]].mean(0)
    long = np.linalg.eigh(flat.T @ flat)[1][:, 1]
    long, lift = np.array([long[0], 0, long[1]]), np.array([0, .18, 0])
    side = np.cross([0, 1., 0], long)
    return [d + lift for d in (long, -long, side, -side)]


WIDE, HIGH = 640, 480


def draw(V, F, ways, out):
    N = normals(V, F)
    tiles = [picture(V, F, N, d, WIDE, HIGH) for d in ways]
    im = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    im[HIGH - 1:HIGH + 1], im[:, WIDE - 1:WIDE + 1] = 70, 70
    cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("The mesh from all sides: %s" % out, flush=True)


def look(path, out, kind="auto", short=False):
    V, F = load(path)
    draw(V, F, sides(V), out)
    if short:
        return
    import portrait
    for line in faults(V, F):
        print(line, flush=True)
    try:
        for line in portrait.sheets(path, picture, normals, crumpled, kind):
            print(line, flush=True)
    except ValueError as e:  # a model that stands still: the picture from all sides is all there is
        print(e, flush=True)


def faults(V, F):
    """What can be counted. A melted face is closed skin and cannot: that takes eyes."""
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    e, n = np.unique(E, axis=0, return_counts=True)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2)
    count = np.bincount(connected_components(A, directed=False)[1])
    rim = e[n == 1]
    holes = connected_components(coo_matrix((np.ones(len(rim)), (rim[:, 0], rim[:, 1])), shape=(len(V),) * 2), directed=False)[1][np.unique(rim)] if len(rim) else []
    out = ["Counted: %d points, %d holes in the skin, %d loose pieces" % (len(V), len(np.unique(holes)), (count > 3).sum() - 1)]
    return out


def crumpled(V, F):
    """How crumpled the skin is at every point: how much it looks another way than the skin right next to it."""
    A = _graph(V, F)
    step = np.median(A.data) / np.ptp(V, axis=0).max()
    A.data[:] = 1
    A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    S = normals(V, F)
    for _ in range(max(4, int((.010 / step) ** 2))):
        S = A @ S
    c = 1 - np.linalg.norm(S, axis=1)
    for _ in range(min(400, max(4, int((.028 / step) ** 2)))):
        c = A @ c
    return c


def _reach(V, F, d, size):
    """How far from the place the skin goes. A small circle; but a stump goes down to its root, or a thorn would stay. On open
    skin a circle is as long as its radius says; around a stump it is much shorter, until it comes out on the body."""
    known = np.isfinite(d[F]).all(1)
    a, b = d[F[known]], V[F[known]]
    radii, share = np.arange(.05, .175, .01) * size, []
    for r in radii:
        length, ends = 0., []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            on = (a[:, i] < r) != (a[:, j] < r)
            u = np.where(on, (r - a[:, i]) / np.where(on, a[:, j] - a[:, i], 1.), 0.)[:, None]
            ends.append((on, b[:, i] + u * (b[:, j] - b[:, i])))
        for (p, x), (q, y) in ((ends[0], ends[1]), (ends[1], ends[2]), (ends[2], ends[0])):
            length += np.linalg.norm((x - y)[p & q], axis=1).sum()
        share.append(length / (2 * np.pi * r))
    k = int(np.argmin(share))
    out = [r for r, q in zip(radii[k:], share[k:]) if q > 1.5 * share[k]]
    return out[0] if share[k] < .4 and out else radii[0]


def heal(V, F, spot, log=print):
    """V with smooth skin around the point `spot`. The crumpled skin there goes, as far as it reaches; what is left holds the new one,
    which leaves its edge the way the old skin did and bends as little as it can."""
    size, graph, c = np.ptp(V, axis=0).max(), _graph(V, F), crumpled(V, F)
    far = np.linalg.norm(V - V[spot], axis=1)
    hot = np.flatnonzero((c > max(.10, np.percentile(c, 90))) & (far < .16 * size))
    d = dijkstra(graph, indices=spot, limit=.18 * size)
    gone = d < _reach(V, F, d, size)
    if len(hot):
        _, part = connected_components(graph[hot][:, hot], directed=False)
        close = hot[far[hot] < .04 * size]
        if len(close):
            mine = hot[np.isin(part, np.unique(part[np.searchsorted(hot, close)]))]
            gone |= dijkstra(graph, indices=mine, min_only=True, limit=.05 * size) < np.inf
    rest = np.flatnonzero(~gone)
    _, part = connected_components(graph[rest][:, rest], directed=False)
    for k in range(part.max() + 1):  # what hung on it alone goes too, but never a leg
        piece = rest[part == k]
        if np.ptp(V[piece], axis=0).max() < .16 * size:
            gone[piece] = True
    A = graph.copy()
    A.data[:] = 1
    L = diags(np.asarray(A.sum(1)).ravel()) - A
    Q = (L @ L).tocsr()
    i, b = np.flatnonzero(gone), np.flatnonzero(~gone)
    X = V.copy()
    X[i] = splu(Q[i][:, i].tocsc()).solve(-(Q[i][:, b] @ V[b]))
    log("closed a place of %.0f%% of the size of the body" % (100 * np.ptp(V[i], axis=0).max() / size))
    return X


def clicked(V, way, x, y):
    """The point of the skin under a click on the picture."""
    _, depth, p = _seen_from(V, way, WIDE, HIGH)
    off = np.linalg.norm(p - [x, y], axis=1)
    near = np.flatnonzero(off < max(5., off.min() + 2))
    if off.min() > 25:
        raise SystemExit("ERROR: There is no skin at that place.")
    return int(near[depth[near, 2].argmax()])


def smoothed(V, F, spots, reach, strength=1.):
    """V without the seams, folds and hollows around these points: like a T-shirt that ActionMesh put on the dog. A low-pass on
    the skin that keeps the volume (Taubin); it fades out towards the edge, so no new seam comes. Toes, mouth and eyes are
    detail too: they stay only when no spot is near them."""
    size, n = np.ptp(V, axis=0).max(), len(V)
    e = np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    far = dijkstra(_graph(V, F), directed=False, indices=list(spots), limit=2 * reach * size, min_only=True)  # along the skin, not through the body
    w = np.clip((reach * size - far) / (.45 * reach * size), 0, 1)
    w = (w * w * (3 - 2 * w))[:, None]
    step = np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)) / size
    X, lam, times = V.copy(), .6, int(np.clip(120 * strength * (.006 / step) ** 2, 20, 1500))
    mu = 1 / (.03 - 1 / lam)
    for _ in range(times):
        X = X + w * lam * (L @ X - X)
        X = X + w * mu * (L @ X - X)
    return X


def even(path, places, reach, strength, out, image):
    """Several places on the pictures, each with its own look at the mesh that is there: python mesh.py smooth"""
    V, F = load(path)
    ways, spots = sides(V), []
    for side, x, y in places:
        spots.append(clicked(V, ways[int(side)], x, y))
    X = smoothed(V, F, spots, reach, strength)
    d = np.linalg.norm(X - V, axis=1) / np.ptp(V, axis=0).max() * 100
    write_obj(X, F, out)
    print("Smoothed around %d places: the skin moved by %.1f%% of the size at most. %s" % (len(spots), d.max(), out), flush=True)
    draw(X, F, ways, image)


def mend(path, places, out, image):
    """The places are clicks on the picture, one after the other: each one is meant for the mesh as the ones before left it."""
    V, F = load(path)
    ways = sides(V)
    for side, x, y in places:
        V = heal(V, F, clicked(V, ways[int(side)], x, y), lambda m: print(m, flush=True))
    write_obj(V, F, out)
    draw(V, F, ways, image)


def save(path, out):
    """The first pose, as a file every 3D program opens."""
    write_obj(*load(path), out)
    print("Saved for repair: %s" % out, flush=True)


def write_obj(V, F, out):
    with open(out, "w") as f:
        f.write("# IZANAGI: repair the shape, leave it where it is and as large as it is, and save it as OBJ\n")
        f.write("".join("v %.6f %.6f %.6f\n" % tuple(v) for v in V))
        f.write("".join("f %d %d %d\n" % tuple(t) for t in F + 1))


def read_obj(path):
    V, F = [], []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                k = [int(x.split("/")[0]) for x in line.split()[1:]]
                k = [i - 1 if i > 0 else len(V) + i for i in k]
                F += [(k[0], k[i], k[i + 1]) for i in range(1, len(k) - 1)]
    if not F:
        raise SystemExit("ERROR: This file holds no mesh.")
    return np.array(V, float), np.array(F, int)


def _graph(V, F):
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    d = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-9)
    return coo_matrix((np.r_[d, d], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(V),) * 2).tocsr()


def _spread(V, F, n, seed=0):
    """n places spread evenly over the skin, and which way the skin looks there."""
    rng = np.random.default_rng(seed)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(c, axis=1)
    k = rng.choice(len(F), n, p=a / a.sum())
    u, v = rng.random((2, n))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    return V[F[k, 0]] + u[:, None] * (V[F[k, 1]] - V[F[k, 0]]) + v[:, None] * (V[F[k, 2]] - V[F[k, 0]]), c[k] / np.maximum(a[k, None], 1e-20)


def _apart(P, Q, tree, part=.9):
    """How far two clouds are from each other, both ways, without the worst tenth: a torn part has nothing to lie on."""
    a, b = tree.query(P)[0], cKDTree(P).query(Q)[0]
    return .5 * (np.sort(a)[: int(part * len(a))].mean() + np.sort(b)[: int(part * len(b))].mean())


def turned(V, F, X, G, log=print):
    """X turned, sized and moved onto V. Nothing is known about how the other program places its models: all sides are tried."""
    P, _ = _spread(X, G, 2500)
    Q, _ = _spread(V, F, 2500)
    big = np.sqrt(((Q - Q.mean(0)) ** 2).sum(1).mean())
    P0, tree = P - P.mean(0), cKDTree(Q)
    small = big / np.sqrt((P0 ** 2).sum(1).mean())
    few = np.arange(0, 2500, 4)
    near = cKDTree(Q[few])

    def closer(R, s, t, rounds, P, Q, tree, lean):
        for i in range(rounds):
            Y = s * P @ R.T + t
            a, b = tree.query(Y)[1], cKDTree(Y).query(Q)[1]
            A, B = np.r_[P, P[b]], np.r_[Q[a], Q]
            d = np.linalg.norm(np.r_[Y, Y[b]] - B, axis=1)
            w = (d <= np.percentile(d, 90)).astype(float)[:, None]
            ma, mb = (w * A).sum(0) / w.sum(), (w * B).sum(0) / w.sum()
            H = (w * (B - mb)).T @ (A - ma)
            u, e, v = np.linalg.svd(H)
            k = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
            R = (u * k) @ v
            s = float((e * k).sum() / (w * (A - ma) ** 2).sum()) if lean else s
            t = mb - s * R @ ma
        return R, s, t
    tries = []
    for stand in (np.eye(3), np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])):  # y is up, or z is
        for turn in np.radians(np.arange(0, 360, 15)):
            c, q = np.cos(turn), np.sin(turn)
            R = np.array([[c, 0, q], [0, 1, 0], [-q, 0, c]]) @ stand
            R, s, t = closer(R, small, Q.mean(0) - small * R @ P0.mean(0), 8, P0[few], Q[few], near, False)
            tries.append((_apart(s * P0[few] @ R.T + t, Q[few], near), len(tries), R, s, t))
    tries.sort(key=lambda a: a[:2])
    ends = []
    for _, i, R, s, t in tries[:6]:
        R, s, t = closer(R, s, t, 40, P0, Q, tree, True)
        ends.append((_apart(s * P0 @ R.T + t, Q, tree), i, R, s, t))
    off, _, R, s, t = min(ends, key=lambda a: a[:2])
    size = np.ptp(V, axis=0).max()
    log("the clean model lies on the old one: %.1f%% of its size apart" % (100 * off / size))
    if off > .03 * size:
        raise SystemExit("ERROR: The clean model does not look like the old mesh (%.0f%% apart). It has to be made from first_frame.png, the first picture of the same clip." % (100 * off / size))
    return s * (X - P.mean(0)) @ R.T + t


def bent(V, F, X, G, log=print):
    """X bent onto V, softly at first. Returns (its shape in the pose of V, with its own details; the same laid close on V, to find
    out what goes with what)."""
    size = np.ptp(V, axis=0).max()
    N = normals(X, G)
    pick = np.unique(np.linspace(0, len(X) - 1, 9000).astype(int)) if len(X) > 9000 else np.arange(len(X))
    # A coarse net over the skin of X: points joined along the skin, not through the air.
    graph = _graph(X, G)
    step = 0.02 * size
    cell = np.unique(np.floor(X / step).astype(int), axis=0, return_index=True)[1]
    links, best = [], np.full(len(X), np.inf)
    owner = np.zeros(len(X), int)
    lot = max(20, int(1e7 / len(X)))
    for k in range(0, len(cell), lot):
        d = dijkstra(graph, indices=cell[k:k + lot], limit=2.5 * step)
        j = d.argmin(0)
        m = d[j, np.arange(len(X))]
        closer = m < best
        best[closer], owner[closer] = m[closer], j[closer] + k
        a, b = np.nonzero(np.isfinite(d[:, cell]) & (d[:, cell] > 0))
        links.append(np.stack([a + k, b], 1))
    links = np.concatenate(links)
    n = len(cell)
    L = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n)).tocsr()
    L = ((L + L.T) > 0).astype(float)
    L = diags(np.asarray(L.sum(1)).ravel()) - L
    # Every point takes the move of the net points around it.
    w, at = cKDTree(X[cell]).query(X, k=min(8, n))
    ok = np.linalg.norm(X[cell][at] - X[cell][owner][:, None], axis=2) < 2.6 * step
    ok &= (N[cell][at] * N[:, None]).sum(2) > -.2
    w = np.exp(-(w / step) ** 2) * ok + 1e-9
    w /= w.sum(1, keepdims=True)
    B = csr_matrix((w.ravel(), (np.repeat(np.arange(len(X)), w.shape[1]), at.ravel())), shape=(len(X), n))
    Bp = B[pick]
    Q, nq = _spread(V, F, 9000, 1)
    tree = cKDTree(np.c_[Q, .06 * size * nq])  # a place that looks the same way: the two sides of a thin leg are not the same
    move, soft = np.zeros((n, 3)), None
    stiff = np.geomspace(60, .6, 26)
    for i, k in enumerate(stiff):
        Y = X[pick] + Bp @ move
        d, a = tree.query(np.c_[Y, .06 * size * N[pick]])
        back = cKDTree(np.c_[Y, .06 * size * N[pick]]).query(np.c_[Q, .06 * size * nq])[1]
        want = np.r_[Q[a], Q] - np.r_[X[pick], X[pick][back]]
        far = np.linalg.norm(want - np.r_[Bp @ move, (Bp @ move)[back]], axis=1)
        sure = 1 / (1 + (far / (.03 * size)) ** 2)
        A = csr_matrix(diags(np.sqrt(sure)) @ _stack(Bp, Bp[back]))
        S = (A.T @ A / len(want) * n + k * L + 1e-6 * diags(np.ones(n))).tocsc()
        move = splu(S).solve(A.T @ (np.sqrt(sure)[:, None] * want) / len(want) * n)
        if soft is None and k < 6:
            soft = move.copy()
    shape, close = X + B @ soft, X + B @ move
    log("bent to its pose: %.1f%% of its size apart, by up to %.0f%%" % (100 * np.median(cKDTree(Q).query(close[pick])[0]) / size, 100 * np.linalg.norm(B @ soft, axis=1).max() / size))
    return shape, close


def _stack(a, b):
    from scipy.sparse import vstack
    return vstack([a, b]).tocsr()


def carry(V, F, X, G, frames, spots=700, close=None, changed=None, log=print):
    """The shape X, G moving as V, F does. frames: (T, len(V), 3). Yields (len(X), 3) for every frame. close: where every point
    of X lies on V, for a shape that is not the old one with a few changes but another one."""
    size = np.ptp(V, axis=0).max()
    used = np.unique(F)
    # Spots spread over the old skin, each with the skin around it: how a spot turns says how what is on it turns.
    step = np.sqrt((np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum() / 2) / spots)
    cell = np.unique(np.floor(V[used] / step).astype(int), axis=0, return_index=True)[1]
    spot = used[cell]
    graph = _graph(V, F)
    rows, cols, vals = [], [], []
    for k in range(0, len(spot), 100):  # along the skin: the other leg is far away, however close it stands
        d = dijkstra(graph, indices=spot[k:k + 100], limit=2.6 * step)
        a, b = np.nonzero(np.isfinite(d))
        rows.append(b)
        cols.append(a + k)
        vals.append(np.exp(-(d[a, b] / step) ** 2))
    W = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(V), len(spot)))
    near = W.T.tocsr()  # (spots, V)
    near = near.multiply(1 / np.maximum(near.sum(1), 1e-12)).tocsr()
    W = W.multiply(1 / np.maximum(W.sum(1), 1e-12)).tocsr()

    if close is None:
        far, at = cKDTree(V[used]).query(X)
    else:  # the skin that looks the same way: a thin leg has two sides, and the other leg is near
        far, at = cKDTree(np.c_[V, .05 * size * normals(V, F)][used]).query(np.c_[close, .05 * size * normals(close, G)])
    at = used[at]
    moved = np.median(far) / size
    if moved > .03 and close is None:
        raise SystemExit("ERROR: The repaired mesh is not in the same place, or not as large as before (%.0f%% off). Leave it where it is and save it again." % (100 * moved))
    U = W[at]
    new = far > (.004 if close is None else .02) * size  # what was built anew goes with what it grows on, all of it together
    if changed is not None:
        new, at, far = changed, np.where(changed, at, np.arange(len(X))), np.where(changed, size, 0.)
    hold = np.exp(-(far / (.01 * size)) ** 2)[:, None]  # where the skin is the old one, it moves exactly like the old one
    log("repaired: %d points, %.0f%% of them new or moved" % (len(X), 100 * new.mean()))
    if new.any():
        A = _graph(X, G)
        A.data[:] = 1
        piece, own = connected_components(A, directed=False)
        for i in np.flatnonzero(np.bincount(own, new, piece) > .5 * np.bincount(own, minlength=piece)):
            if (own == i).mean() < .3:  # an eye, a tooth, a horn: a piece of its own goes with the spot where it sits, and stays as it is
                on = np.flatnonzero(own == i)
                foot = on[far[on] <= np.percentile(far[on], 15) + 1e-12]
                mean = csr_matrix(U[foot].mean(0))
                M = csr_matrix((np.ones(len(on)), (on, np.zeros(len(on), int))), shape=(len(X), 1))
                U = (csr_matrix((np.where(own == i, 0., 1.), (range(len(X)), range(len(X)))), shape=(len(X),) * 2) @ U + M @ mean).tocsr()
                hold[on] = 0
                new[on] = False
        A = A.multiply(1 / np.maximum(A.sum(1), 1)).tocsr()
        keep = csr_matrix((np.where(new, 0., 1.), (range(len(X)), range(len(X)))), shape=(len(X),) * 2)
        free = csr_matrix((np.where(new, 1., 0.), (range(len(X)), range(len(X)))), shape=(len(X),) * 2)
        first = keep @ U
        inner = np.flatnonzero(new)
        if len(inner) < .15 * len(X):  # a patch: from its edge inwards, evenly; what the torn skin below it did does not count
            Lp = diags(np.ones(len(inner))) - A[inner][:, inner] + 1e-9 * diags(np.ones(len(inner)))
            edge = A[inner] @ first
            cols = np.unique(edge.indices)
            if len(cols):
                filled = splu(Lp.tocsc()).solve(edge[:, cols].toarray())
                filled[filled < 1e-4] = 0
                row, col = np.nonzero(filled)
                U = (first + csr_matrix((filled[row, col], (inner[row], cols[col])), shape=U.shape)).tocsr()
        for _ in range(0 if len(inner) < .15 * len(X) else 25):
            U = (first + free @ (.5 * U + .5 * (A @ U))).tocsr()
            U.data[U.data < 1e-4] = 0
            U.eliminate_zeros()
        U = U.multiply(1 / np.maximum(U.sum(1), 1e-12)).tocsr()
    if close is not None:
        hold[:] = 0  # its own shape all over
        A = _graph(X, G)
        A.data[:] = 1
        A = A.multiply(1 / np.maximum(A.sum(1), 1)).tocsr()
        for _ in range(12):
            U = (.5 * U + .5 * (A @ U)).tocsr()
            U.data[U.data < 1e-4] = 0
            U.eliminate_zeros()
        U = U.multiply(1 / np.maximum(U.sum(1), 1e-12)).tocsr()
    c0 = near @ V
    order = near.tocoo()

    def place(M, Y, turn, c):
        """Y carried by the spots with the weights M."""
        q = np.einsum("nij,nj->ni", (M @ turn.reshape(len(turn), 9)).reshape(-1, 3, 3), Y)
        return q + M @ (c - np.einsum("nij,nj->ni", turn, c0))

    Y = V[order.col] - c0[order.row]
    for x in frames:
        c = near @ x
        H = np.zeros((len(spot), 9))
        parts = order.data[:, None] * ((x[order.col] - c[order.row])[:, :, None] * Y[:, None, :]).reshape(-1, 9)
        for k in range(9):
            H[:, k] = np.bincount(order.row, parts[:, k], len(spot))
        u, _, v = np.linalg.svd(H.reshape(-1, 3, 3) + 1e-12 * np.eye(3))
        u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]
        turn = u @ v
        yield place(U, X, turn, c) + hold * (x[at] - place(W[at], V[at], turn, c))


def spot_on(V, F, way, x, y):
    """What is under a click: the middle of the body there, half way between the skin that is seen and the skin behind it."""
    axes, X, p = _seen_from(V, way, WIDE, HIGH)
    a, b, c = p[F[:, 0]] - [x, y], p[F[:, 1]] - [x, y], p[F[:, 2]] - [x, y]
    area = lambda q, r: q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]
    u, v, w = area(b, c), area(c, a), area(a, b)
    hit = np.flatnonzero(((u >= 0) & (v >= 0) & (w >= 0)) | ((u <= 0) & (v <= 0) & (w <= 0)))
    if len(hit):
        k = np.stack([u, v, w], 1)[hit]
        k = k / np.where(np.abs(k.sum(1, keepdims=True)) < 1e-12, 1, k.sum(1, keepdims=True))
        P = (k[:, :, None] * X[F[hit]]).sum(1)
        P = P[np.argsort(-P[:, 2])]
        depth = P[:2, 2].mean() if len(P) > 1 else P[0, 2]  # the first body that is met, not the leg behind it
        return np.r_[P[0, :2], depth] @ axes
    off = np.linalg.norm(p - [x, y], axis=1)
    if off.min() > 30:
        raise SystemExit("ERROR: There is no skin at that place.")
    near = off < off.min() + 4  # beside it: the end of a nose
    return X[near].mean(0) @ axes


def turns(old, frames, size):
    """How the old part moved as one stiff piece: (turns, middles, its first middle), or None when it bends, like a tail does."""
    a = old.mean(0)
    R, C, off = [], [], []
    for x in frames:
        c = x.mean(0)
        u, _, v = np.linalg.svd((x - c).T @ (old - a))
        r = (u * [1, 1, np.sign(np.linalg.det(u @ v))]) @ v
        R.append(r)
        C.append(c)
        off.append(np.median(np.linalg.norm((old - a) @ r.T + c - x, axis=1)))
    if np.percentile(off, 80) > .025 * size:
        return None
    from scipy.ndimage import gaussian_filter1d
    u, _, v = np.linalg.svd(gaussian_filter1d(np.array(R), 1., axis=0, mode="nearest"))
    return u @ v, gaussian_filter1d(np.array(C), .7, axis=0, mode="nearest"), a


def good(path):
    """The model that the new part comes from."""
    X, G = read_obj(path) if path.lower().endswith(".obj") else load(path)
    return whole(*weld(X, G, 1e-5)[:2])


def part(path, new, mine, its, out, image):
    """A good part for a torn one: where its tip and its cut are, on the pictures of the two (side,x,y,side,x,y)."""
    from graft import graft, smooth
    say = lambda m: print(m, flush=True)
    anim = load_animated_glb(path)
    V, F = load(path)
    _, _, seam = weld(np.asarray(anim.rest, float), np.asarray(anim.faces))
    first = np.unique(seam, return_index=True)[1]
    X, G = good(new)
    line = lambda P, Q, c: (spot_on(P, Q, sides(P)[int(c[0])], c[1], c[2]), spot_on(P, Q, sides(P)[int(c[3])], c[4], c[5]), sides(P)[int(c[0])])
    one, two = line(V, F, mine), line(X, G, its)
    M, H, fresh, gone, cut = graft(V, F, one, X, G, two, say)
    size, T = np.ptp(V, axis=0).max(), anim.num_frames
    source = lambda: (np.asarray(anim.frames([t], first), float).reshape(-1, 3) for t in range(T))
    stiff = turns(V[gone], (x[gone] for x in source()), size)
    say("the new part moves as one piece, like the old one did" if stiff else "the new part bends like the old one did")
    d = (M - cut) @ ((one[0] - cut) / np.linalg.norm(one[0] - cut))
    hold = (smooth(d / (.05 * size)) * fresh)[:, None]
    moving = np.zeros((T, len(M), 3), np.float32)
    for t, x in enumerate(carry(V, F, M, H, source(), log=say)):
        moving[t] = x if stiff is None else x + hold * ((M - stiff[2]) @ stiff[0][t].T + stiff[1][t] - x)
        if t % 20 == 19:
            print("moving the repaired mesh %d/%d" % (t + 1, T), flush=True)
    np.savez(out, rest=M.astype(np.float32), faces=H, fps=anim.fps, frames=moving)
    draw(M, H, sides(V), image)
    print("The repaired mesh moves: %s" % out, flush=True)


def finer(X, G, least=12000):
    """Some programs give back a few thousand triangles: they are cut in four, and the corners between them made round."""
    while len(X) < least:
        e = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1)
        u, i = np.unique(e, axis=0, return_inverse=True)
        n, i = len(G), i.ravel() + len(X)
        a, b, c = i[:n], i[n:2 * n], i[2 * n:]
        X = np.concatenate([X, X[u].mean(1)])
        G = np.concatenate([np.stack(k, 1) for k in ((G[:, 0], a, c), (a, G[:, 1], b), (c, b, G[:, 2]), (a, b, c))])
        A = _graph(X, G)
        A.data[:] = 1
        A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for k in (.5, -.52, .5, -.52, .5, -.52):  # round, without getting thinner
            X = X + k * (A @ X - X)
    return X, G


def missing(V, F, close, size, log=print):
    """A leg that the old mesh has and the clean model has not: nothing would carry its motion."""
    P, _ = _spread(V, F, 6000, 2)
    lost = P[cKDTree(close).query(P)[0] > .045 * size]
    if len(lost) < 30:
        return
    A = coo_matrix((np.ones(len(p := cKDTree(lost).query_pairs(.04 * size, output_type="ndarray"))), (p[:, 0], p[:, 1])), shape=(len(lost),) * 2)
    parts = np.bincount(connected_components(A, directed=False)[1])
    long = [np.ptp(lost[connected_components(A, directed=False)[1] == k], axis=0).max() / size for k in np.flatnonzero(parts > 25)]
    if long and max(long) > .25:
        log("LOOK: the clean model lacks a part that the old mesh has (%d%% of its size long). Count the legs" % (100 * max(long)))


def read(path):
    if path.lower().endswith(".obj"):
        return read_obj(path)
    still = load_animated_glb(path, still=1)
    return np.asarray(still.rest, float), np.asarray(still.faces)


def limbs(names):
    """A number for every joint: which leg, arm or tail it is in, 0 for the trunk and the head."""
    end = ("hip", "knee", "hock", "paw", "ankle", "ball", "toe")
    side = lambda n: {"L_": 1, "R_": 2}.get(n[:2], 0)
    return np.array([5 if n.startswith("tail_") else side(n) if n[2:].startswith(("front_", "elbow", "wrist", "hand")) else side(n) and 2 + side(n) if n[2:].startswith(end) else 0 for n in names])


def lighter(X, G, most=60000, kin=None):
    """Models of a million triangles come out of these programs: points that lie close together become one. kin: a number for
    every point; two points that differ stay apart, and instead of new places come the points that stand for the others. (A tail
    that touches a leg on the first frame would hang on it like a web.)"""
    if len(X) <= most:
        return (X if kin is None else np.arange(len(X))), G
    size, low, high, first = np.ptp(X, axis=0).max(), 1e-4, .05, X
    cells = lambda c: np.unique(np.floor((X - X.min(0)) / (c * size)).astype(np.int64) @ [1, 1 << 20, 1 << 40], return_inverse=True)[1].ravel()
    for _ in range(18):
        mid = (low + high) / 2
        low, high = (mid, high) if cells(mid).max() + 1 > most else (low, mid)
    own = cells(high)
    if kin is not None:
        own = np.unique(own.astype(np.int64) * 64 + kin, return_inverse=True)[1].ravel()
    count = np.bincount(own)
    X = np.stack([np.bincount(own, X[:, k]) / count for k in range(3)], 1)
    G = own[G]
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]
    if kin is not None:  # of every little group the point that is closest to its middle
        order = np.lexsort((((first - X[own]) ** 2).sum(1), own))
        X = order[np.unique(own[order], return_index=True)[1]]
    return X, G[np.unique(np.sort(G, 1), axis=0, return_index=True)[1]]


def held(V, F, X, G, stiff, frames, size):
    """New points that are one hard piece (a shield, jaws, a horn): how they go as one, by most of the old skin around them, and how much
    each of them does. What wavers there, a torn feeler, has no say."""
    from scipy.ndimage import gaussian_filter1d
    far, at = cKDTree(V).query(X[stiff])
    base = np.unique(at[far < .05 * size])
    x = np.stack([q[base] for q in frames()])
    keep = np.ones(len(base), bool)
    for _ in range(4):
        a, R, C = V[base][keep].mean(0), [], []
        for q in x:
            c = q[keep].mean(0)
            u, _, v = np.linalg.svd((q[keep] - c).T @ (V[base][keep] - a))
            R.append((u * [1, 1, np.sign(np.linalg.det(u @ v))]) @ v)
            C.append(c)
        off = np.sqrt((((V[base] - a) @ np.array(R).transpose(0, 2, 1) + np.array(C)[:, None] - x) ** 2).sum(2)).max(0)
        keep = off <= np.percentile(off, 60)
    u, _, v = np.linalg.svd(gaussian_filter1d(np.array(R), 1., axis=0, mode="nearest"))
    A = _graph(X, G)
    A.data[:] = 1
    A = A.multiply(1 / np.maximum(A.sum(1), 1)).tocsr()
    w = stiff.astype(float)
    for _ in range(14):
        w = np.maximum(.5 * w + .5 * (A @ w), 0)
    return u @ v, gaussian_filter1d(np.array(C), .7, axis=0, mode="nearest"), a, w[:, None]


def use(path, repaired, out, fit=False, stiff=None):
    anim = load_animated_glb(path)
    V, F, _seam = weld(np.asarray(anim.rest, float), np.asarray(anim.faces))
    _, first = np.unique(_seam, return_index=True)
    X, G = read(repaired)
    same = len(X) == len(V) and G.shape == F.shape  # the old points, some of them moved: what heal() makes
    changed = np.linalg.norm(X - V, axis=1) > 1e-4 * np.ptp(V, axis=0).max() if same else None
    hard = None
    if stiff:
        hard = np.zeros(len(X), bool)
        hard[np.loadtxt(stiff, int, ndmin=1)] = True
    if not same:
        n = len(X)
        X, G, own = weld(X, G, 1e-5)
        if hard is not None:
            hard = np.bincount(np.asarray(own).ravel()[:n], hard, len(X)) > 0
    close, say = None, lambda m: print(m, flush=True)
    if fit:
        X, G = finer(*lighter(X, G))
        a, b, c = (X[G[:, k]] - X.mean(0) for k in range(3))
        if (np.cross(a, b) * c).sum() < 0:
            G = G[:, [0, 2, 1]]
        X = turned(V, F, X, G, say)
        X, close = bent(V, F, X, G, say)
        missing(V, F, close, np.ptp(V, axis=0).max(), say)
    T = anim.num_frames
    moving = np.zeros((T, len(X), 3), np.float32)
    source = lambda: (np.asarray(anim.frames([t], first), float).reshape(-1, 3) for t in range(T))
    if hard is not None:
        R, C, a, w = held(V, F, X, G, hard, source, np.ptp(V, axis=0).max())
        say("%d points move as one hard piece" % hard.sum())
    for t, x in enumerate(carry(V, F, X, G, source(), close=close, changed=changed, log=say)):
        moving[t] = x if hard is None else x + w * ((X - a) @ R[t].T + C[t] - x)
        if t % 20 == 19:
            print("moving the repaired mesh %d/%d" % (t + 1, T), flush=True)
    np.savez(out, rest=X.astype(np.float32), faces=G, fps=anim.fps, frames=moving)
    print("The repaired mesh moves: %s" % out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("look", "heal", "smooth", "save", "use", "fit", "part"))
    ap.add_argument("--at", action="append", default=[], help="for heal and smooth: a place on the picture, side,x,y")
    ap.add_argument("--reach", type=float, default=.12, help="for smooth: how far around each place, in parts of the length of the animal")
    ap.add_argument("--strength", type=float, default=1.6, help="for smooth: 0.5 is gentle, 2 also takes wide hollows")
    ap.add_argument("--picture", help="for heal: where the new picture goes")
    ap.add_argument("--mesh", required=True, help="animated.glb from ActionMesh V2")
    ap.add_argument("--repaired", help="the OBJ that you repaired")
    ap.add_argument("--stiff", help="for use: a text file with the numbers of the points (from 0) that are one hard piece, like jaws or a shield")
    ap.add_argument("--clean", help="for fit: a model that an AI made from first_frame.png, GLB or OBJ")
    ap.add_argument("--part", help="for part: the model that the good part comes from, GLB or OBJ. For look: draw this one")
    ap.add_argument("--mine", help="for part: the tip of the torn part and where to cut it, side,x,y,side,x,y")
    ap.add_argument("--its", help="for part: the same two places on the picture of the good one")
    ap.add_argument("--type", default="auto", help="for look: the body type, like for the rig (quadruped, biped, bird, dinosaur...)")
    ap.add_argument("--short", action="store_true", help="for look: only the picture from all sides")
    ap.add_argument("--out")
    args = ap.parse_args()
    folder = os.path.dirname(os.path.abspath(args.mesh))
    if args.what == "look":
        if args.part:
            X, G = good(args.part)
            draw(X, G, sides(X), args.out or os.path.join(folder, "part_from_all_sides.jpg"))
        else:
            look(args.mesh, args.out or os.path.join(folder, "mesh_from_all_sides.jpg"), args.type, args.short)
    elif args.what == "part":
        if not (args.part and args.mine and args.its):
            ap.error("part needs --part, --mine and --its")
        part(args.mesh, args.part, *([float(v) for v in a.split(",")] for a in (args.mine, args.its)),
             args.out or os.path.join(folder, "repaired.npz"), args.picture or os.path.join(folder, "mesh_from_all_sides.jpg"))
    elif args.what == "heal":
        mend(args.mesh, [[float(v) for v in a.split(",")] for a in args.at], args.out or os.path.join(folder, "healed.obj"),
             args.picture or os.path.join(folder, "mesh_from_all_sides.jpg"))
    elif args.what == "smooth":
        if not args.at:
            ap.error("smooth needs --at: where? side,x,y on mesh_from_all_sides.jpg")
        even(args.mesh, [[float(v) for v in a.split(",")] for a in args.at], args.reach, args.strength,
             args.out or os.path.join(folder, "smooth.obj"), args.picture or os.path.join(folder, "mesh_from_all_sides.jpg"))
    elif args.what == "save":
        save(args.mesh, args.out or os.path.join(folder, "mesh_to_repair.obj"))
    else:
        other = args.clean if args.what == "fit" else args.repaired
        if not other:
            ap.error("--clean: which file?" if args.what == "fit" else "--repaired: which file?")
        use(args.mesh, other, args.out or os.path.join(folder, "repaired.npz"), args.what == "fit", args.stiff)
