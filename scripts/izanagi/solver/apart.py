"""Parts that touch are not one piece: a hand on the belly, two feet side by side.

A generated model is one closed skin, so where a finger rests on the body the two are glued together, and the belly
follows the hand. Here such bridges are cut and both sides closed; and the body gets a pose in which nothing touches,
for tools that would glue it again."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def _links(faces, n):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a = csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    a.data[:] = 1
    return a


def _loops(faces):
    """The open borders of a triangle mesh, as closed rows of vertices, against the way the faces turn."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    have = set(map(tuple, e.tolist()))
    after = {}
    for a, b in have:
        if (b, a) not in have:
            after.setdefault(b, []).append(a)
    out = []
    while after:
        start = next(iter(after))
        row, at = [start], start
        while True:
            nexts = after.get(at)
            if not nexts:
                break
            b = nexts.pop()
            if not nexts:
                del after[at]
            if b in row:
                out.append(row[row.index(b):])
                row = row[:row.index(b) + 1]
                if len(row) == 1:
                    break
            else:
                row.append(b)
            at = b
    return [r for r in out if len(r) > 2]


def _cap(row, verts, have):
    """Triangles that close a border: always the corner that makes the shortest new edge. have: the edges there are."""
    row, out = list(row), []
    while len(row) > 3:
        p = verts[row]
        for k in np.argsort(np.linalg.norm(np.roll(p, -1, 0) - np.roll(p, 1, 0), axis=1)):
            k = int(k)
            a, b, c = row[k - 1], row[k], row[(k + 1) % len(row)]
            if (min(a, c), max(a, c)) not in have:
                break
        have.add((min(a, c), max(a, c)))
        out.append((a, b, c))
        del row[k]
    return out + [tuple(row)]


def _faulty(faces):
    """Vertices where the skin is not one sheet: an edge with three faces, or two sheets that meet in a point."""
    way = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, first, many = np.unique(way, axis=0, return_index=True, return_counts=True)
    bad = set(way[first[many > 1]].ravel().tolist())
    around = {}
    for t in faces.tolist():
        for k in range(3):
            around.setdefault(t[k], []).append((t[(k + 1) % 3], t[(k + 2) % 3]))
    for v, ring in around.items():
        after = dict(ring)
        x, k = ring[0][0], 0
        while x in after and k < len(ring):
            x, k = after[x], k + 1
            if x == ring[0][0]:
                break
        if k != len(ring):
            bad.add(v)
    return bad


def unglue(verts, faces, part, root):
    """Cuts everything that ties `part` (a mask) to the rest of the body, but not the joint at `root` (a point).
    Returns (faces, the vertices around the closed holes), the same vertices, or (faces, None) without a bridge."""
    n = len(verts)
    links = _links(faces, n)
    part = part.copy()
    for _ in range(4):  # an even border
        part = (links @ part.astype(float)) / np.maximum(np.asarray(links.sum(1)).ravel(), 1) + .02 * (part - .5) > .5
    mixed = part[faces].any(1) & ~part[faces].all(1)
    ids = np.unique(faces[mixed])
    if not len(ids):
        return faces, None
    _, label = connected_components(_links(faces[mixed], n)[ids][:, ids], directed=False)
    at = [np.linalg.norm(verts[ids[label == k]].mean(0) - root) for k in range(label.max() + 1)]
    keep = int(np.argmin(at))
    if len(at) < 2:
        return faces, None
    glued = np.zeros(n, bool)
    glued[ids[label != keep]] = True
    before = {tuple(r) for r in map(sorted, _loops(faces))}
    drop, known = mixed & glued[faces].all(1), _faulty(faces)
    for _ in range(12):
        left = faces[~drop]
        have = {(min(a, b), max(a, b)) for t in left.tolist() for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
        new = [t for r in _loops(left) if tuple(sorted(r)) not in before for t in _cap(r, verts, have)]
        out = np.concatenate([left, np.array(new, left.dtype).reshape(-1, 3)])
        bad = _faulty(out) - known
        if not bad:
            _, piece = connected_components(_links(out, n), directed=False)  # a crumb of the bridge is no part of the body
            many = np.bincount(piece[out[:, 0]])
            return out[many[piece[out[:, 0]]] > .01 * len(out)], np.flatnonzero(glued)
        drop = drop | np.isin(faces, list(bad)).any(1)  # a little more of the bridge
    return faces, None


def _turn(degrees):
    a = np.radians(degrees)  # around the way the body looks (+Z): the left side goes out and up
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])


def _below(parent, j):
    out = {j}
    for i, p in enumerate(parent):
        if p in out:
            out.add(i)
    return sorted(out)


def spread(names, parent, rot, pos, limb, degrees, flat=None):
    """A limb turned outwards at its first joint. flat: the joint (a foot) from where on it keeps its direction."""
    rot, pos = rot.copy(), pos.copy()
    root = limb[0]
    M = _turn(degrees if names[root].startswith("L_") else -degrees)
    level = set(_below(parent, flat)) if flat is not None else set()
    for j in _below(parent, root):
        if j in level and j != flat:
            pos[j] = pos[j] + lift
            continue
        old = pos[j].copy()
        pos[j] = pos[root] + M @ (pos[j] - pos[root])
        if j == flat:
            lift = pos[j] - old
        if j not in level:
            rot[j] = M @ rot[j]
    return rot, pos


def overlap(mesh, left, right, cell):
    """How far two legs stand in each other, sideways: along the lines of sight that cross both."""
    a, b = (np.round(mesh[m][:, 1:] / cell).astype(int) for m in (left, right))
    lo = np.minimum(a.min(0), b.min(0))
    size = np.maximum(a.max(0), b.max(0)) - lo + 1
    key = lambda q: (q[:, 0] - lo[0]) * size[1] + q[:, 1] - lo[1]
    inner, outer = np.full(size.prod(), np.inf), np.full(size.prod(), -np.inf)
    np.minimum.at(inner, key(a), mesh[left][:, 0])
    np.maximum.at(outer, key(b), mesh[right][:, 0])
    both = np.isfinite(inner) & np.isfinite(outer)
    return float((outer - inner)[both].max()) if both.any() else -np.inf
