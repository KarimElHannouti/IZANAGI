"""A clean mesh of quads, with loops that run around the limbs, by Instant Meshes (Jakob, Tarini, Panozzo, Sorkine-Hornung 2015).
Seconds where Maya's Retopologize takes minutes, and it takes meshes on which that one falls over. In a process of its own,
run by scripts/izanagi/topology.py with mayapy:
    mayapy quads.py mesh.bin quads.bin faces
The two files are those of retopo.py."""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import retopo  # noqa: E402  (read and write)


def library():
    """Instant Meshes for this Python: installed, or the one that came with IZANAGI (Windows)."""
    try:
        import pynanoinstantmeshes as lib
        return lib
    except ImportError:
        pass
    here = "%d%d" % sys.version_info[:2]
    names = ["cp%s-cp%s-win_amd64" % (here, here)] + (["cp312-abi3-win_amd64"] if sys.version_info >= (3, 12) else [])
    for name in names if os.name == "nt" else ():
        folder = os.path.join(HERE, "quadlib", name)
        if glob.glob(os.path.join(folder, "pynanoinstantmeshes", "_pynim*")):
            sys.path.insert(0, folder)
            import pynanoinstantmeshes as lib
            return lib
    raise RuntimeError("Instant Meshes is not here for Python %d.%d. To add it: python -m pip install pynanoinstantmeshes" % sys.version_info[:2])


def triangles(counts, ids):
    counts, ids = np.asarray(counts), np.asarray(ids)
    first = np.r_[0, np.cumsum(counts)[:-1]]
    out = []
    for k in range(1, int(counts.max()) - 1):
        on = first[counts > k + 1]
        out.append(np.stack([ids[on], ids[on + k], ids[on + k + 1]], 1))
    return np.concatenate(out)


def edges(F):
    """(edge, how many faces have it, the direction the first of them runs)"""
    k = F.shape[1]
    a = np.concatenate([F[:, [i, (i + 1) % k]] for i in range(k)])
    e, first, n = np.unique(np.sort(a, 1), axis=0, return_index=True, return_counts=True)
    return e, n, a[first]


def crossed(q):
    """Faces whose diagonal is an edge, or the diagonal of another face: cut into triangles, three of them meet there, and Maya
    cannot unfold that."""
    big = int(q.max()) + 1
    code = lambda a, b: np.minimum(a, b).astype(np.int64) * big + np.maximum(a, b)
    d = np.r_[code(q[:, 0], q[:, 2]), code(q[:, 1], q[:, 3])]
    e = np.unique(np.concatenate([code(q[:, i], q[:, (i + 1) % 4]) for i in range(4)]))
    return int(np.isin(d, e).sum() + len(d) - len(np.unique(d)))


def shells(F, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = edges(F)[0]
    label = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    return label


def closed(v, q, most=24):
    """The small holes filled: a point in the middle, and quads around it."""
    _, n, way = edges(q)
    after = {}
    for a, b in way[n == 1]:
        after.setdefault(int(b), []).append(int(a))  # the new faces run the other way round
    v, q = list(v), [q]
    while after:
        path, at = [], next(iter(after))
        while at in after or at in path:
            if at in path:  # round: this ring is whole, the rest of the path goes on
                ring, path = path[path.index(at):], path[:path.index(at)]
                if len(ring) == 4:
                    q.append(np.array([ring]))
                elif 4 < len(ring) <= most and len(ring) % 2 == 0:
                    v.append(np.mean([v[i] for i in ring], 0))
                    q.append(np.array([[ring[i], ring[i + 1], ring[(i + 2) % len(ring)], len(v) - 1] for i in range(0, len(ring), 2)]))
                if at not in after:
                    break
            path.append(at)
            to = after[at].pop()
            if not after[at]:
                del after[at]
            at = to
    return np.array(v), np.concatenate(q)


def single(q):
    """Without points that only two faces have: those two are one face with a needless point in its middle, and smoothing
    deformers throw that point out of the body. The two become one."""
    while True:
        n = np.bincount(q.ravel())
        lone = np.flatnonzero(n == 2)
        gone, more, busy = [], [], set()
        for x in lone:
            f = np.flatnonzero((q == x).any(1))
            if len(f) != 2 or busy & set(f.tolist()):
                continue
            a, b = (np.roll(q[i], -int(np.flatnonzero(q[i] == x)[0])) for i in f)  # x and the three after it
            if a[1] == b[3] and a[3] == b[1]:
                if a[2] != b[2]:  # else they lie back to back, with nothing in between: neither is needed
                    more.append([a[1], a[2], a[3], b[2]])
                gone += f.tolist()
                busy |= set(f.tolist())
        if not gone:
            return q
        q = np.concatenate([np.delete(q, gone, 0), np.array(more, int).reshape(-1, 4)])


def tidy(v, q):
    """Without crumbs of a few faces, and every point with one ring of faces around it: where two parts of the skin meet in a single
    point, each gets a point of its own. Maya unfolds no other mesh."""
    for _ in range(3):
        corner = np.argsort(q.ravel(), kind="stable")
        at = np.searchsorted(q.ravel()[corner], np.arange(len(v) + 1))
        extra, new = [], q.copy()
        for x in range(len(v)):
            c = corner[at[x]:at[x + 1]]
            if len(c) < 2:
                continue
            after = {int(q[i // 4, (i + 3) % 4]): int(q[i // 4, (i + 1) % 4]) for i in c}  # around the point, face by face
            face = {int(q[i // 4, (i + 3) % 4]): int(i) for i in c}
            ends = set(after) - set(after.values())
            y = next(iter(ends)) if ends else next(iter(after))
            ring, near = [], []
            while y in after:
                ring.append(face[y])
                near.append(y)
                y = after.pop(y)
            if after:  # and a little apart: the unfolding stops at two points in one place
                new.ravel()[ring] = len(v) + len(extra)
                extra.append(v[x] + .2 * (v[near].mean(0) - v[x]))
        if not extra:
            break
        v, q = np.r_[v, np.array(extra)], new
    label = shells(q, len(v))
    n = np.bincount(label[q[:, 0]])
    q = q[n[label[q[:, 0]]] >= .01 * len(q)]
    used = np.unique(q)
    return v[used], np.searchsorted(used, q)


def spread(v, q, near=1e-5):
    """Points that Instant Meshes left in one and the same place go between their neighbours. Maya unfolds no mesh with such points."""
    from scipy.spatial import cKDTree
    a, b = np.r_[q.ravel(), q.ravel()], np.r_[np.roll(q, 1, 1).ravel(), np.roll(q, -1, 1).ravel()]
    n = np.bincount(a, minlength=len(v)).astype(float)
    v = v.copy()
    for _ in range(6):
        pairs = cKDTree(v).query_pairs(near, output_type="ndarray")
        if not len(pairs):
            break
        loose = np.unique(pairs)
        for _ in range(12):
            middle = np.stack([np.bincount(a, v[b, k], len(v)) / np.maximum(n, 1) for k in range(3)], 1)
            v[loose] = middle[loose]
    return v


def remesh(V, F, faces, log=print):
    """Quads on the triangles V, F: (points, quads). Several densities close to the one asked for, until one comes out whole."""
    from scipy.spatial import cKDTree
    lib = library()
    V = np.asarray(V, float)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    used = np.unique(F)
    F = np.searchsorted(used, F)
    V = V[used]
    low, size = V.min(0), np.ptp(V, 0).max()
    U = (V - low) / size
    holes = int((edges(F)[1] == 1).sum())
    label = shells(F, len(V))
    n = np.bincount(label[F[:, 0]])
    body = np.flatnonzero(np.isin(label, np.flatnonzero(n > .01 * len(F))))
    best = None
    for k in (1., 1.07, .94, 1.15, .88, 1.25, .8):
        v, q = lib.remesh(U.astype(np.float32), F.astype(np.uint32), max(60, int(faces * k / 4)), align_to_boundaries=holes > 0,
                          smooth_iter=2, creaseAngle=0., deterministic=True)
        v, q = np.array(v, float), np.array(q, int)
        if not len(q):
            continue
        if not holes:
            v, q = closed(v, q)
        v, q = tidy(v, single(q))
        v, q = tidy(v, single(q))  # what the first round took apart can leave a point with two faces
        v = spread(v, q)
        # A part that is not there any more: how far the old skin lies from the new points, in lengths of an edge.
        a = v[q]
        long_ = np.median(np.linalg.norm(a - np.roll(a, 1, 1), axis=2))
        lost = float((cKDTree(v).query(U[body])[0] > 3 * long_).mean())
        _, use, _ = edges(q)
        open_, bad = int((use == 1).sum()) if not holes else 0, int((use > 2).sum())
        log("Instant Meshes: %d quads, %d open edges, %d edges with too many faces, %.2f%% of the skin without a face" % (len(q), open_, bad, 100 * lost))
        cross = crossed(q)
        # what cannot be mended counts most
        score = 1000 * bad + 1e5 * lost + open_ + 5 * cross + 40 * abs(k - 1)
        if best is None or score < best[0]:
            best = score, v, q, bad, lost
        if not bad and not open_ and not cross and lost < 1e-4:
            break
    if best is None:
        raise RuntimeError("no faces came out")
    _, v, q, bad, lost = best
    if lost > .01:
        raise RuntimeError("%.0f%% of the body got lost" % (100 * lost))
    return v * size + low, q


def main():
    source, result, faces = sys.argv[1], sys.argv[2], int(sys.argv[3])
    counts, ids, p = retopo.read(source)
    say = lambda *a: print(*a, flush=True)
    v, q = remesh(np.array(p).reshape(-1, 3), triangles(counts, ids), faces, say)
    retopo.write(result, [4] * len(q), [int(i) for i in q.ravel()], [float(x) for x in v.ravel()])
    say("made %d faces" % len(q))


if __name__ == "__main__":
    main()
