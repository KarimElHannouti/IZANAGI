"""Solids as a distance on a grid: parts that are joined and cut with soft edges, and the skin around what comes out."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


class Field:
    """A solid as a distance on a grid: below zero is inside. The parts are joined and cut with soft edges."""

    def __init__(self, low, high, h):
        self.h, self.axes = h, [np.arange(low[i], high[i], h, dtype=np.float32) for i in range(3)]
        self.X, self.Y, self.Z = np.meshgrid(*self.axes, indexing="ij", sparse=True)
        self.shape = tuple(len(a) for a in self.axes)

    def ball(self, c, r, along=(1, 0, 0)):
        a = np.array(along, float)
        a /= np.linalg.norm(a)
        s = np.cross(a, [0, 1, 0])
        s /= np.linalg.norm(s)
        R = np.stack([a, np.cross(s, a), s])
        d = self.X - c[0], self.Y - c[1], self.Z - c[2]
        k = [R[i, 0] * d[0] + R[i, 1] * d[1] + R[i, 2] * d[2] for i in range(3)]
        a = np.sqrt(sum((k[i] / r[i]) ** 2 for i in range(3)))
        b = np.sqrt(sum((k[i] / r[i] ** 2) ** 2 for i in range(3)))
        return (a * (a - 1) / np.maximum(b, 1e-6)).astype(np.float32)

    def tube(self, a, b, r0, r1):
        a, b = np.array(a, float), np.array(b, float)
        v = b - a
        t = (((self.X - a[0]) * v[0] + (self.Y - a[1]) * v[1] + (self.Z - a[2]) * v[2]) / (v @ v)).clip(0, 1)
        return (np.sqrt((self.X - a[0] - t * v[0]) ** 2 + (self.Y - a[1] - t * v[1]) ** 2 + (self.Z - a[2] - t * v[2]) ** 2) - (r0 + (r1 - r0) * t)).astype(np.float32)

    def beyond(self, c, u):
        return ((self.X - c[0]) * u[0] + (self.Y - c[1]) * u[1] + (self.Z - c[2]) * u[2]).astype(np.float32)

    def near(self, c, r):
        return (self.X - c[0]) ** 2 + (self.Y - c[1]) ** 2 + (self.Z - c[2]) ** 2 < r * r

    def mesh(self, V, F):
        """The distance to a closed mesh."""
        P, t = dense(V, F, .7 * self.h)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20))[t]
        at = np.round((P - [x[0] for x in self.axes]) / self.h).astype(int)
        ok = ((at >= 0) & (at < self.shape)).all(1)
        full = np.zeros(self.shape, bool)
        full[tuple(at[ok].T)] = True
        far = ndimage.distance_transform_edt(~full) * self.h
        # Far from the skin: what cannot be reached from outside. The skin counts as thick there, or a small hole would let the outside in.
        rooms, _ = ndimage.label(far > 2 * self.h)
        out = np.unique(np.concatenate([rooms[tuple(slice(None) if i != k else e for i in range(3))].ravel() for k in range(3) for e in (0, -1)]))
        inside = (rooms > 0) & ~np.isin(rooms, out)
        out = np.where(inside, -far, far).astype(np.float32)
        close = np.argwhere(far < 3 * self.h)
        p = np.stack([self.axes[i][close[:, i]] for i in range(3)], 1)
        d, i = cKDTree(P).query(p, k=4)
        sign = np.sign(np.einsum("nki,nki->n", p[:, None] - P[i], N[i]))
        known = tuple(close.T)
        sure = far[known] > 2 * self.h
        out[known] = d[:, 0] * np.where(sure, np.where(inside[known], -1, 1), np.where(sign == 0, 1, sign))
        return out

    def at(self, S, p):
        return ndimage.map_coordinates(S, [(p[..., i] - self.axes[i][0]) / self.h for i in range(3)], order=1, mode="nearest")

    def skin(self, S):
        """The surface S = 0 as triangles: one point in every cell that it crosses (surface nets), made even afterwards."""
        s = S < 0
        corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        cut = lambda c: tuple(slice(o, n - 1 + o) for o, n in zip(c, self.shape))
        count = sum(s[cut(c)].astype(np.int8) for c in corners)
        cells = np.argwhere((count > 0) & (count < 8))
        value = np.stack([S[tuple((cells + c).T)] for c in corners], 1)
        total, hits = np.zeros((len(cells), 3)), np.zeros(len(cells))
        for a in range(8):
            for b in range(a + 1, 8):
                d = np.subtract(corners[b], corners[a])
                if np.abs(d).sum() != 1:
                    continue
                on = (value[:, a] < 0) != (value[:, b] < 0)
                t = value[on, a] / (value[on, a] - value[on, b])
                total[on] += np.array(corners[a]) + t[:, None] * d
                hits[on] += 1
        V = (cells + total / hits[:, None]) * self.h + [x[0] for x in self.axes]
        index = np.full([n - 1 for n in self.shape], -1, np.int64)
        index[tuple(cells.T)] = np.arange(len(cells))
        F = []
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            lo, hi = [slice(None)] * 3, [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            change = np.argwhere(s[tuple(lo)] != s[tuple(hi)])
            ok = (change[:, u] > 0) & (change[:, v] > 0) & (change[:, u] < self.shape[u] - 1) & (change[:, v] < self.shape[v] - 1)
            change = change[ok]
            step = lambda du, dv: index[tuple((change - np.eye(3, dtype=int)[u] * du - np.eye(3, dtype=int)[v] * dv).T)]
            q = np.stack([step(1, 1), step(0, 1), step(0, 0), step(1, 0)], 1)
            flip = ~s[tuple(change.T)]
            q[flip] = q[flip][:, ::-1]
            F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        return V, np.concatenate(F)


def join(a, b, k):
    q = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - q * q * k * .25


def cut(a, b, k):
    return -join(-a, -b, k)


def dense(V, F, step):
    """Places all over the skin, no further than `step` from each other, and the triangle that each one is on."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    many = np.ceil(np.maximum(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)), np.linalg.norm(c - b, axis=1)) / step).astype(int).clip(1, 60)
    P, T = [], []
    for k in np.unique(many):
        t = np.flatnonzero(many == k)
        for i in range(k + 1):
            for j in range(k + 1 - i):
                P.append(a[t] + i / k * (b[t] - a[t]) + j / k * (c[t] - a[t]))
                T.append(t)
    return np.concatenate(P), np.concatenate(T)


def split(X, G, on):
    """The triangles between the points `on` cut in four; their neighbours in two or three, so that nothing gapes."""
    e = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1)
    pairs, back = np.unique(e, axis=0, return_inverse=True)
    cut_ = on[pairs].all(1)
    name = np.where(cut_, len(X) + np.cumsum(cut_) - 1, -1)
    m = name[back.ravel()].reshape(3, -1).T
    X = np.concatenate([X, X[pairs[cut_]].mean(1)])
    out, many = [], (m >= 0).sum(1)
    out.append(G[many == 0])
    q, k = G[many == 3], m[many == 3]
    out += [np.stack(t, 1) for t in ((q[:, 0], k[:, 0], k[:, 2]), (q[:, 1], k[:, 1], k[:, 0]), (q[:, 2], k[:, 2], k[:, 1]), (k[:, 0], k[:, 1], k[:, 2]))]
    for i in range(3):
        j, l = (i + 1) % 3, (i + 2) % 3
        t = (many == 1) & (m[:, i] >= 0)
        out += [np.stack([G[t, i], m[t, i], G[t, l]], 1), np.stack([m[t, i], G[t, j], G[t, l]], 1)]
        t = (many == 2) & (m[:, i] < 0)  # the edge i to j is whole
        out += [np.stack([G[t, l], m[t, l], m[t, j]], 1), np.stack([G[t, i], G[t, j], m[t, j]], 1), np.stack([G[t, i], m[t, j], m[t, l]], 1)]
    return X, np.concatenate(out)


def cling(P, N, V, F, limit):
    """Every point laid on the skin V, F that is next to it and looks the same way: (where, whether there was one)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    X, own = dense(V, F, .7 * limit)
    near = own[cKDTree(X).query(P, k=8)[1]]
    best, where = np.full(len(P), np.inf), P.copy()
    for k in range(near.shape[1]):
        t = near[:, k]
        q = _on(P, a[t], b[t], c[t])
        d = np.linalg.norm(q - P, axis=1)
        d = np.where((n[t] * N).sum(1) > .2, d, np.inf)
        w = d < best
        best[w], where[w] = d[w], q[w]
    ok = best < limit
    return np.where(ok[:, None], where, P), ok


def _on(p, a, b, c):
    """The point of the triangle a b c that is closest to p."""
    ab, ac, n = b - a, c - a, np.cross(b - a, c - a)
    nn = np.maximum((n * n).sum(1), 1e-30)
    w = p - a
    v = (np.cross(ab, w) * n).sum(1) / nn
    u = (np.cross(w, ac) * n).sum(1) / nn
    q = a + u[:, None] * ab + v[:, None] * ac
    out = (u < 0) | (v < 0) | (u + v > 1)
    best = np.full(len(p), np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        g = e - s
        t = np.clip(((p - s) * g).sum(1) / np.maximum((g * g).sum(1), 1e-30), 0, 1)
        r = s + t[:, None] * g
        d = ((r - p) ** 2).sum(1)
        w = out & (d < best)
        best[w], q[w] = d[w], r[w]
    return q
