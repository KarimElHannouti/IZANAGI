"""Solid voxelisation and centre-line tree of a character (numpy + scipy)."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree


def weld(verts, faces, tolerance=1e-3):
    """Merge UV-seam duplicates and hairline cracks. Returns (verts, faces, map old->new)."""
    size = np.ptp(verts, axis=0).max()
    pairs = cKDTree(verts).query_pairs(tolerance * size, output_type="ndarray")
    n = len(verts)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    _, first = np.unique(labels, return_index=True)
    f = labels[faces]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    return verts[first], f, labels


def densify(faces, count, target=7000):
    """Midpoint subdivision of a coarse mesh until it has enough points to measure motion.
    Returns (faces, matrix): the new vertices are matrix @ vertices, the original ones first."""
    from scipy.sparse import csr_matrix, identity, vstack
    matrix = identity(count, format="csr")
    while matrix.shape[0] < target:
        n = matrix.shape[0]
        e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        pairs, index = np.unique(e, axis=0, return_inverse=True)
        a, b, c = (n + index.reshape(3, -1))
        half = csr_matrix((np.full(2 * len(pairs), .5), (np.repeat(np.arange(len(pairs)), 2), pairs.ravel())), shape=(len(pairs), n))
        matrix = vstack([identity(n, format="csr"), half]).tocsr() @ matrix
        v0, v1, v2 = faces.T
        faces = np.concatenate([np.stack(t, 1) for t in ((v0, a, c), (a, v1, b), (c, b, v2), (a, b, c))])
    return faces, matrix


class Volume:
    """Solid voxels of a mesh as a 26-connected graph."""

    def __init__(self, verts, faces, resolution=140):
        self.h = np.ptp(verts, axis=0).max() / resolution
        self.origin = verts.min(0) - 2.5 * self.h
        shape = np.ceil((verts.max(0) - self.origin) / self.h).astype(int) + 3
        grid = np.zeros(shape, bool)
        normal, count = np.zeros((grid.size, 3)), np.zeros(grid.size)
        for points, normals in self._surface(verts, faces):
            i = np.floor((points - self.origin) / self.h).astype(int)
            grid[i[:, 0], i[:, 1], i[:, 2]] = True
            flat = np.ravel_multi_index(i.T, shape)
            for c in range(3):
                normal[:, c] += np.bincount(flat, normals[:, c], grid.size)
            count += np.bincount(flat, minlength=grid.size)
        normal /= np.maximum(count, 1)[:, None]
        solid = self._fill(grid)
        # One-voxel gaps between shells become solid, so that every part is reachable.
        labels, count = ndimage.label(solid, np.ones((3, 3, 3)))
        if count > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            solid = labels == sizes.argmax()
        self.solid = solid
        self.dt_grid = ndimage.distance_transform_edt(solid)
        self.cells = np.argwhere(solid)
        self.points = self.origin + (self.cells + .5) * self.h
        self.radius = self.dt_grid[solid] * self.h
        self.index = -np.ones(solid.shape, int)
        self.index[solid] = np.arange(len(self.cells))
        self.normal = normal[np.flatnonzero(solid.ravel())]
        self._edges()
        self.tree = cKDTree(self.points)

    @staticmethod
    def _fill(surface):
        """Surface voxels plus what they enclose, also for meshes with holes."""
        def enclosed(shell):
            labels, _ = ndimage.label(~shell)
            return labels != labels[0, 0, 0]
        solid = enclosed(surface)
        pad = 4
        for grow in (1, 2, 3):
            closed = enclosed(np.pad(ndimage.binary_dilation(np.pad(surface, pad), iterations=grow), 1))[1:-1, 1:-1, 1:-1]
            # The deep core of the closed shape, grown back up to the real surface: holes
            # are plugged without gluing neighbouring limbs together.
            core = ndimage.binary_erosion(closed, iterations=grow + 2)[pad:-pad, pad:-pad, pad:-pad]
            core &= ~solid
            if core.any() and core.sum() > .02 * solid.sum():
                solid = solid | ndimage.binary_dilation(core, iterations=grow + 2, mask=~surface)
        return solid

    def _surface(self, verts, faces):
        tri = verts[faces]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        longest = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(1)
        steps = np.clip(np.ceil(longest / (.6 * self.h)).astype(int), 1, 400)
        for n in np.unique(steps):
            i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
            keep = i + j <= n
            a, b = i[keep] / n, j[keep] / n
            bary = np.stack([a, b, 1 - a - b], 1)
            for ids in np.array_split(np.nonzero(steps == n)[0], max(1, (steps == n).sum() * len(bary) // 2000000)):
                yield np.einsum("pk,fkc->fpc", bary, tri[ids]).reshape(-1, 3), np.repeat(normals[ids], len(bary), 0)

    def _edges(self):
        src, dst, length = [], [], []
        for d in np.ndindex(3, 3, 3):
            d = np.array(d) - 1
            if tuple(d) <= (0, 0, 0):
                continue
            j = self.cells + d
            k = self.index[j[:, 0], j[:, 1], j[:, 2]]
            ok = k >= 0
            # Two limbs in contact: the step leaves one surface and enters another.
            unit = d / np.linalg.norm(d)
            ok &= ~((self.normal @ unit > .45) & (self.normal[k] @ unit < -.45))
            src.append(np.nonzero(ok)[0])
            dst.append(k[ok])
            length.append(np.full(ok.sum(), np.linalg.norm(d) * self.h))
        self.src, self.dst, self.length = map(np.concatenate, (src, dst, length))
        # Paths of low cost run along the medial axis.
        r = np.minimum(self.radius[self.src], self.radius[self.dst]) / self.h
        n = len(self.cells)
        self.graph = coo_matrix((self.length, (self.src, self.dst)), shape=(n, n)).tocsr()
        self.central = coo_matrix((self.length / r ** 2.5, (self.src, self.dst)), shape=(n, n)).tocsr()

    def nearest(self, points):
        return self.tree.query(points)[1]

    def distances(self, sources, limit=np.inf):
        """Geodesic distance inside the solid, from the nearest of the sources."""
        return dijkstra(self.graph, directed=False, indices=np.unique(sources), min_only=True, limit=limit)


class Branch:
    """A centre line from its attachment on the tree (index 0) to a tip."""

    def __init__(self, cells, parent, at, protrusion):
        self.cells, self.parent, self.at, self.protrusion = cells, parent, at, protrusion


def centre_tree(vol, min_protrusion=.07, max_branches=24, slenderness=4.5):
    """Branches of the solid, longest first; each attaches to an earlier branch."""
    size = np.ptp(vol.points, axis=0).max()
    start = int(vol.radius.argmax())
    tip = int(np.argmax(vol.distances([start])))
    first = dijkstra(vol.central, directed=False, indices=tip, return_predecessors=True)
    end_dist = vol.distances([tip])
    other = int(np.argmax(end_dist))
    path = _walk(first[1], other, tip)
    branches = [Branch(np.array(path), -1, 0, end_dist[other])]
    owner = {c: (0, i) for i, c in enumerate(path)}
    for _ in range(30):
        if len(branches) >= max_branches:
            break
        on_tree = np.array(list(owner))
        dist, _, source = dijkstra(vol.graph, directed=False, indices=on_tree, min_only=True, return_predecessors=True)
        reach = np.where(np.isfinite(dist), dist, 0) - 1.15 * vol.radius[np.maximum(source, 0)]
        tip = int(reach.argmax())
        if reach[tip] < min_protrusion * size:
            break
        _, pred, src = dijkstra(vol.central, directed=False, indices=on_tree, min_only=True, return_predecessors=True)
        path = _walk(pred, tip, src[tip])[::-1]
        parent, at = owner[path[0]]
        steps = np.linalg.norm(np.diff(vol.points[path], axis=0), axis=1).sum()
        if steps < slenderness * vol.radius[path].mean():
            # A bulge of the body rather than a limb: covered, but not a branch.
            for c in path[1:]:
                owner[c] = (parent, at)
            continue
        k = len(branches)
        branches.append(Branch(np.array(path), parent, at, reach[tip]))
        for i, c in enumerate(path[1:], 1):
            owner[c] = (k, i)
    return branches


def _walk(pred, node, stop):
    out = [int(node)]
    while out[-1] != stop and pred[out[-1]] >= 0:
        out.append(int(pred[out[-1]]))
    return out
