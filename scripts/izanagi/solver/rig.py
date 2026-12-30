"""Skeleton -> joint axes, skin weights, animation and control curves.

Matrices act on column vectors here; R_j(t) is the world rotation of a joint from the rest
pose, O_j its rest axes (columns), P_j(t) its position.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .skeleton import UP, rigid, unit
from .volume import Volume

LIMBS = [  # name, type, joints (the last one carries the IK control)
    ("leg", "leg", ["hip", "knee", "ankle"]),
    ("leg", "leg", ["hip", "knee", "hock", "paw"]),
    ("arm", "arm", ["shoulder", "elbow", "wrist"]),
    ("wing", "arm", ["wing_shoulder", "wing_elbow", "wing_wrist"]),
    ("mid_leg", "leg", ["mid_hip", "mid_knee", "mid_foot"]),
    ("mid2_leg", "leg", ["mid2_hip", "mid2_knee", "mid2_foot"]),
    ("mid3_leg", "leg", ["mid3_hip", "mid3_knee", "mid3_foot"]),
    ("front_leg", "front_leg", ["front_shoulder", "front_elbow", "front_wrist", "front_paw"]),
] + [("leg%d" % i, "leg", ["leg%d_%s" % (i, n) for n in ("hip", "knee", "hock", "paw")]) for i in (1, 2, 3, 4)]  # a spider, an insect


def exp_map(v):
    """(..., 3) rotation vectors -> (..., 3, 3)."""
    a = np.linalg.norm(v, axis=-1)[..., None, None]
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    s = np.where(a < 1e-6, 1 - a ** 2 / 6, np.sin(a) / np.maximum(a, 1e-12))
    c = np.where(a < 1e-6, .5 - a ** 2 / 24, (1 - np.cos(a)) / np.maximum(a, 1e-12) ** 2)
    return np.eye(3) + s * K + c * (K @ K)


def log_map(R):
    """(..., 3, 3) -> (..., 3) rotation vectors, by quaternions (stable near pi)."""
    m = R
    q = np.stack([
        np.stack([1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2], m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1),
        np.stack([m[..., 2, 1] - m[..., 1, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0]], -1),
        np.stack([m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] + m[..., 0, 1], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], m[..., 2, 1] + m[..., 1, 2]], -1),
        np.stack([m[..., 1, 0] - m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)], -2)
    best = np.linalg.norm(q, axis=-1).argmax(-1)
    q = np.take_along_axis(q, best[..., None, None], -2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    return q[..., 1:] * np.where(n < 1e-9, 2., 2 * np.arctan2(n, q[..., :1]) / np.maximum(n, 1e-12))


def euler_xyz(R):
    """(T, 3, 3) -> (T, 3) degrees for Maya's rotate order xyz (R = Rz Ry Rx), without flips."""
    b = np.arcsin(np.clip(-R[:, 2, 0], -1, 1))
    a = np.arctan2(R[:, 2, 1], R[:, 2, 2])
    c = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    lock = np.abs(R[:, 2, 0]) > 1 - 1e-9
    a[lock], c[lock] = np.arctan2(-R[lock, 1, 2], R[lock, 1, 1]), 0
    e = np.stack([a, b, c], 1)
    prev = np.zeros(3)
    for t in range(len(e)):
        options = [e[t], np.array([e[t, 0] + np.pi, np.pi - e[t, 1], e[t, 2] + np.pi])]
        options = [o - 2 * np.pi * np.round((o - prev) / (2 * np.pi)) for o in options]
        e[t] = prev = min(options, key=lambda o: np.abs(o - prev).sum())
    return np.degrees(e)


def euler_matrix(e):
    a, b, c = np.moveaxis(np.radians(e), -1, 0)
    z = np.zeros_like(a)
    return exp_map(np.stack([z, z, c], -1)) @ exp_map(np.stack([z, b, z], -1)) @ exp_map(np.stack([a, z, z], -1))


class Rig:
    def __init__(self, names, parents, positions):
        order, seen = [], set()
        remaining = list(range(len(names)))
        while remaining:  # parents first
            ready = [i for i in remaining if parents[i] is None or parents[i] in seen]
            if not ready:
                raise ValueError("The skeleton has a loop or a joint whose parent is missing.")
            for i in ready:
                order.append(i)
                seen.add(names[i])
            remaining = [i for i in remaining if i not in ready]
        self.names = [names[i] for i in order]
        if len(set(names)) != len(names):
            raise ValueError("Two joints share the same name.")
        if sum(parents[i] is None for i in order) != 1:
            raise ValueError("The skeleton must have exactly one root joint.")
        self.parent = [-1 if parents[i] is None else self.names.index(parents[i]) for i in order]
        self.pos = np.array([positions[i] for i in order], float)
        n = len(self.names)
        self.children = [[c for c in range(n) if self.parent[c] == j] for j in range(n)]
        self.deform = np.array([not (self.names[j].endswith("_end") and not self.children[j]) for j in range(n)])
        self.desc = np.zeros((n, n), bool)  # desc[k, j]: j is k or below
        for j in range(n):
            k = j
            while k >= 0:
                self.desc[k, j] = True
                k = self.parent[k]
        self.limbs = []
        for side in ("L", "R", "M"):
            for name, kind, parts in LIMBS:
                ids = [side + "_" + p for p in parts]
                if all(i in self.names for i in ids):
                    ids = [self.names.index(i) for i in ids]
                    if all(self.parent[b] == a for a, b in zip(ids, ids[1:])):
                        self.limbs.append(dict(name=side + "_" + name, type=kind, side=side, joints=ids))
        for name in self.names:  # legs of any other creature
            if name.startswith("leg") and name.endswith("_01"):
                ids = [name[:-1] + d for d in "123"]
                if all(i in self.names for i in ids):
                    ids = [self.names.index(i) for i in ids]
                    if all(self.parent[b] == a for a, b in zip(ids, ids[1:])):
                        self.limbs.append(dict(name=name[:-3], type="leg", side="M", joints=ids))
        self.hinge = np.full((n, 3), np.nan)
        self.left = np.array([1., 0, 0])
        for part in ("wing_shoulder", "hip", "front_shoulder", "shoulder", "leg2_hip"):
            if "L_" + part in self.names and "R_" + part in self.names:
                d = (self.pos[self.names.index("L_" + part)] - self.pos[self.names.index("R_" + part)]) * [1, 0, 1]
                if np.linalg.norm(d) > 1e-6:
                    self.left = unit(d)
                    break
        self.front = np.cross(self.left, UP)

    # -------------------------------------------------------------- axes

    def main_child(self, j):
        kids = self.children[j]
        if not kids:
            return None
        for name in ("spine_01", "spine_02", "chest", "neck", "neck_01", "head"):
            for c in kids:
                if self.names[c] == name:
                    return c
        return max(kids, key=lambda c: np.linalg.norm(self.pos[c] - self.pos[j]))

    def set_hinges(self, R=None):
        """Bending plane of every limb. The middle joint is a one-axis hinge, so that the IK
        solver and the FK controls describe the same poses. Rz > 0 bends it, on both sides."""
        for limb in self.limbs:
            a, b, c = limb["joints"][:3]
            A, B, C = self.pos[[a, b, c]]
            chord = C - A
            length = np.linalg.norm(B - A) + np.linalg.norm(C - B)
            normal = np.cross(unit(B - A), unit(C - B))
            bend = np.degrees(np.arcsin(min(1., np.linalg.norm(normal))))
            backwards = any(n.endswith("wing_shoulder") for n in self.names)  # what shows of a bird's leg bends at the heel
            default = -self.front if limb["type"] == "leg" and not backwards else self.front
            aside = (B - A) - unit(chord) * ((B - A) @ unit(chord))
            if limb["type"] in ("leg", "front_leg") and np.linalg.norm(aside) > .1 * length and abs(unit(aside) @ self.front) < .6:
                default = -unit(aside)  # a lizard's knees and elbows point outwards and up
            axis = np.cross(unit(chord), default)
            moved = None
            if R is not None:
                rel = log_map(np.swapaxes(R[:, a], -1, -2) @ R[:, b])  # in the rest frame
                H = rel.T @ rel / len(rel)
                w, V = np.linalg.eigh(H)
                if np.degrees(np.sqrt(w[-1])) > 6:
                    moved = V[:, -1]
                    side = (rel @ moved)
                    moved = moved * np.sign(side[np.abs(side).argmax()])
            if bend > 12:
                axis = normal
            elif moved is not None:
                axis = moved
            elif bend > 3:
                axis = normal
            axis = axis - unit(chord) * (axis @ unit(chord))
            if np.linalg.norm(axis) < 1e-6:
                axis = self.left
            axis = unit(axis)
            if limb["type"] in ("leg", "front_leg"):  # knees point forward, elbows backward
                if np.cross(axis, unit(chord)) @ default < 0:
                    axis = -axis
            # The middle joint, moved into the bending plane and always slightly bent.
            along = A + unit(chord) * ((B - A) @ unit(chord))
            out = -np.cross(axis, unit(chord))
            self.pos[b] = along + out * max((B - along) @ out, .012 * length)
            limb["axis"] = axis
            self.hinge[b] = axis

    def orient(self):
        n = len(self.names)
        self.O = np.zeros((n, 3, 3))
        hint = {}
        for limb in self.limbs:
            for j in limb["joints"]:
                hint[j] = limb["axis"]
        for j in range(n):
            c = self.main_child(j)
            if c is None or np.linalg.norm(self.pos[c] - self.pos[j]) < 1e-9:
                self.O[j] = self.O[self.parent[j]] if self.parent[j] >= 0 else np.eye(3)
                continue
            x = unit(self.pos[c] - self.pos[j])
            z = hint.get(j)
            if z is None and self.parent[j] in hint and len(self.children[self.parent[j]]) == 1:
                z = hint[j] = hint[self.parent[j]]
            if z is None:
                z = self.left if abs(x @ self.left) < .85 else np.cross(x, UP if abs(x @ UP) < .85 else self.front)
            z = unit(z - x * (z @ x))
            if self.names[j].startswith("R_"):
                x = -x  # mirrored behaviour: equal values give mirrored poses
            self.O[j] = np.stack([x, np.cross(z, x), z], 1)

    # -------------------------------------------------------------- pose

    def forward(self, Q, root):
        """Relative world rotations Q (T, J, 3, 3), root positions -> R (T, J, 3, 3), P (T, J, 3)."""
        R, P = np.empty_like(Q), np.empty(Q.shape[:3])
        for j, p in enumerate(self.parent):
            if p < 0:
                R[:, j], P[:, j] = Q[:, j], root
            else:
                R[:, j] = Q[:, j] @ R[:, p]
                P[:, j] = P[:, p] + R[:, p] @ (self.pos[j] - self.pos[p])
        return R, P

    def solve_pose(self, x, W, target, Q=None, root=None, iterations=10, hinges=True, relax=2e-4):
        """Poses whose skinned vertices x (weights W) best match target (T, V, 3)."""
        T, J, size = len(target), len(self.names), np.ptp(x, axis=0).max()
        if Q is None:
            R, t = rigid(x, target, (W ** 2).T + 1e-9)
            for j in range(J):
                if W[:, j].sum() < 1e-3 * len(x) / J and self.parent[j] >= 0:
                    R[:, j] = R[:, self.parent[j]]
            Q = R.copy()
            for j, p in enumerate(self.parent):
                if p >= 0:
                    Q[:, j] = R[:, j] @ np.swapaxes(R[:, p], -1, -2)
            root = R[:, 0] @ self.pos[0] + t[:, 0]
        mu = relax * len(x) * size ** 2

        def run(ids, Q0, root0, steps):
            out_Q, out_root, cost = np.empty_like(Q0), np.empty_like(root0), np.empty(len(ids))
            for a in range(0, len(ids), 24):
                sl = slice(a, a + 24)
                out_Q[sl], out_root[sl], cost[sl] = self._solve_chunk(x, W, target[ids[sl]], Q0[sl].copy(), root0[sl].copy(), steps, hinges, mu)
            return out_Q, out_root, cost
        every = np.arange(T)
        Q, root, cost = run(every, Q, root, iterations)
        # Fast motion: a frame stuck in a wrong pose starts again from the poses around it.
        for reach in (1, -1, 2, -2, 1, -1, 4, -4, 1, -1):
            limit = 1.5 * np.median(cost) + (.004 * size) ** 2 * len(x)
            source = every + reach
            ids = every[(source >= 0) & (source < T)]
            ids = ids[(cost[ids] > limit) & (cost[ids + reach] < cost[ids])]
            if not len(ids):
                continue
            shift = np.median(target[ids] - target[ids + reach], axis=1)
            q, r, c = run(ids, Q[ids + reach], root[ids + reach] + shift, max(iterations, 10))
            better = c < cost[ids]
            Q[ids[better]], root[ids[better]], cost[ids[better]] = q[better], r[better], c[better]
        self.pose_cost = cost
        return Q, root

    def _project(self, Q, hinges):
        """Hinges keep their axis and stay bent."""
        if not hinges:
            return Q
        R, _ = self.forward(Q, np.zeros((len(Q), 3)))
        for j in np.nonzero(np.isfinite(self.hinge[:, 0]))[0]:
            p, c = self.parent[j], self.main_child(j)
            axis = R[:, p] @ self.hinge[j]
            theta = np.einsum("ta,ta->t", log_map(Q[:, j]), axis)
            rest = np.arccos(np.clip(unit(self.pos[j] - self.pos[p]) @ unit(self.pos[c] - self.pos[j]), -1, 1))
            theta = np.clip(theta, np.radians(1.2) - rest, np.radians(165) - rest)
            Q[:, j] = exp_map(axis * theta[:, None])
        return Q

    def _solve_chunk(self, x, W, target, Q, root, iterations, hinges, mu):
        """Gauss-Newton on some frames; those that have converged are left out as it goes."""
        Q = self._project(Q, hinges)
        cost, live = np.full(len(Q), np.inf), np.arange(len(Q))
        for _ in range(iterations):
            before = cost[live]
            Q[live], root[live], cost[live] = self._step(x, W, target[live], Q[live], root[live], hinges, mu)
            live = live[~(before - cost[live] < 2e-4 * before)]
            if not len(live):
                break
        return Q, root, cost

    def _step(self, x, W, target, Q, root, hinges, mu):
        T, J, N = len(Q), len(self.names), len(x)
        active = [j for j in range(J) if self.deform[j]]
        hinge = np.isfinite(self.hinge[:, 0]) & hinges
        cols = [(j, None) for j in active if not hinge[j] for _ in range(3)]
        Wd = W @ self.desc.T.astype(float)  # weight of each joint and everything below
        def energy(Q, root):
            R, P = self.forward(Q, root)
            r = target - skin(x, W, self.pos, R, P)
            local = np.stack([log_map(Q[:, j]) for j in active if self.parent[j] >= 0], 1)
            return (r ** 2).sum((1, 2)) + mu * .01 * (local ** 2).sum((1, 2))
        cost = energy(Q, root)
        R, P = self.forward(Q, root)
        S = np.einsum("tjab,vjb->tvja", R, x[:, None] - self.pos[None]) + P[:, None]
        S = S * W[None, :, :, None]
        residual = target - S.sum(2)
        A, prior, spans, k = [np.broadcast_to(np.eye(3), (T, N, 3, 3))], [np.zeros((T, 3))], {}, 3
        Sd = np.einsum("tvja,kj->tvka", S, self.desc.astype(float))
        for j in active:
            arm = Sd[:, :, j] - Wd[None, :, j, None] * P[:, None, j]
            o = np.zeros(arm.shape[:2])
            a, b, c = np.moveaxis(arm, -1, 0)
            cross = np.stack([np.stack([o, c, -b], -1), np.stack([-c, o, a], -1), np.stack([b, -a, o], -1)], -2)
            rel = log_map(Q[:, j])
            if hinge[j]:
                axis = R[:, self.parent[j]] @ self.hinge[j]
                A.append(np.einsum("tvab,tb->tva", cross, axis)[..., None])
                prior.append(np.einsum("ta,ta->t", rel, axis)[:, None])
                spans[j] = (k, 1, axis)
                k += 1
            else:
                A.append(cross)
                prior.append(rel)
                spans[j] = (k, 3, None)
                k += 3
        A = np.concatenate(A, -1).reshape(T, N * 3, k)
        prior = np.concatenate(prior, 1)
        AtA = np.swapaxes(A, 1, 2) @ A
        Atb = np.einsum("tnk,tn->tk", A, residual.reshape(T, -1))
        reg = np.full(k, mu * .01)
        reg[:3] = 0
        Atb -= reg * prior
        AtA[:, np.arange(k), np.arange(k)] += reg + 1e-6 * N
        step = np.linalg.solve(AtA, Atb[..., None])[..., 0]
        step = np.clip(step, -.6, .6)
        # Per frame, the largest fraction of the step that improves the fit.
        todo, scale = np.ones(T, bool), np.ones(T)
        for _ in range(4):
            f = scale[:, None] * step
            new_root, new_Q = root + f[:, :3], Q.copy()
            for j, (s, w, axis) in spans.items():
                v = f[:, s:s + 3] if w == 3 else axis * f[:, s:s + 1]
                new_Q[:, j] = exp_map(v) @ Q[:, j]
            new_Q = self._project(new_Q, hinges)
            new_cost = energy(new_Q, new_root)
            good = todo & (new_cost < cost)
            Q[good], root[good], cost[good] = new_Q[good], new_root[good], new_cost[good]
            todo &= ~good
            if not todo.any():
                break
            scale[todo] *= .35
        return Q, root, cost


# ------------------------------------------------------------------ skin weights

def bone_distances(rig, vol, verts):
    """(V, J) distance inside the body from every vertex to every bone."""
    cells = vol.nearest(verts)
    offset = np.linalg.norm(vol.points[cells] - verts, axis=1)
    out = np.full((len(verts), len(rig.names)), 1e6)
    for j in np.nonzero(rig.deform)[0]:
        points = [rig.pos[j][None]]
        kids = rig.children[j]
        for c in kids:
            n = max(2, int(np.linalg.norm(rig.pos[c] - rig.pos[j]) / vol.h) + 1)
            points.append(rig.pos[j] + np.linspace(0, 1, n)[:, None] * (rig.pos[c] - rig.pos[j]))
        sources = vol.nearest(np.concatenate(points))
        d = dijkstra(vol.graph, directed=False, indices=np.unique(sources), min_only=True)
        out[:, j] = np.minimum(d[cells], 1e5) + offset
        # Straight-line distance where it is the same path: free of the grid's steps.
        for c in kids or [j]:
            a, b = rig.pos[j], rig.pos[c]
            t = np.clip(((verts - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            e = np.linalg.norm(verts - a - t[:, None] * (b - a), axis=1)
            same = out[:, j] < 1.12 * e + 2.5 * vol.h
            out[same, j] = np.minimum(out[same, j], e[same])
    return out


def _edges(faces):
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.concatenate([e, e[:, ::-1]])


def drop_islands(rig, dist, faces, rounds=5):
    """Body parts in contact (a heel against a tail) are one solid, but not one surface. The
    region that a bone influences must be in one piece on the surface: patches cut off from
    the bulk of it are taken from the bone."""
    e, dist = _edges(faces), dist.copy()
    n = len(dist)
    whole = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
    size = np.bincount(whole)
    for _ in range(rounds):
        W, changed = prior_weights(rig, dist), False
        owner = W.argmax(1)
        for j in np.nonzero(rig.deform)[0]:
            region = W[:, j] > .004
            mine = region & (owner == j)
            if not mine.any():
                continue
            keep = region[e[:, 0]] & region[e[:, 1]]
            label = connected_components(coo_matrix((np.ones(keep.sum()), (e[keep, 0], e[keep, 1])), shape=(n, n)), directed=False)[1]
            bulk = np.bincount(label[mine]).argmax()
            # A separate shell (an eye, a buckle) wholly inside the region keeps its bone.
            full = np.bincount(label)[label] == size[whole]
            cut = region & (label != bulk) & ~full
            if cut.any():
                dist[cut, j] = 1e5
                changed = True
        if not changed:
            break
    return dist


def prior_weights(rig, dist, softness=.16):
    nearest = dist.min(1, keepdims=True)
    w = np.exp(-(dist - nearest) / (softness * nearest + 1e-9))
    w[:, ~rig.deform] = 0
    return w / w.sum(1, keepdims=True)


def simplex(v):
    """Projection of the rows on {w >= 0, sum w = 1}."""
    u = -np.sort(-v, axis=1)
    c = np.cumsum(u, 1) - 1
    k = np.arange(1, v.shape[1] + 1)
    rho = (u - c / k > 0).sum(1)
    return np.maximum(v - (c[np.arange(len(v)), rho - 1] / rho)[:, None], 0)


def fit_weights(rig, verts, targets, R, P, prior, strength, influences=6, iterations=120):
    """Weights that reproduce the motion, falling back to the prior where it does not tell."""
    out = np.zeros_like(prior)
    scale = (.012 * np.ptp(verts, axis=0).max()) ** 2 * len(targets) / strength
    for ids in np.array_split(np.arange(len(verts)), max(1, len(verts) // 4000)):
        pick = np.argsort(-prior[ids], 1)[:, :influences]
        w0 = np.take_along_axis(prior[ids], pick, 1)
        # A bone far from the vertex cannot take it over, whatever the motion suggests.
        allowed = w0 > 1e-4
        moved = np.einsum("tvkab,vkb->tvka", R[:, pick], verts[ids][:, None] - rig.pos[pick]) + P[:, pick]
        d = moved - targets[:, ids][:, :, None]
        H = np.einsum("tvka,tvla->vkl", d, d) / scale
        H[:, np.arange(influences), np.arange(influences)] += 1.
        L = np.trace(H, axis1=1, axis2=2)[:, None]
        w, y, m = w0.copy(), w0.copy(), 1.
        for _ in range(iterations):
            g = np.einsum("vkl,vl->vk", H, y) - w0
            new = simplex(np.where(allowed, y - g / L, -1e3))
            m2 = (1 + np.sqrt(1 + 4 * m * m)) / 2
            y, w, m = new + (m - 1) / m2 * (new - w), new, m2
        rows = np.zeros((len(ids), prior.shape[1]))
        np.put_along_axis(rows, pick, w, 1)
        out[ids] = rows
    return out


def smooth_weights(W, faces, iterations=4, amount=.5):
    n = len(W)
    e = _edges(faces)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1
    degree = np.asarray(A.sum(1)).ravel()
    for _ in range(iterations):
        W = np.where(degree[:, None] > 0, (1 - amount) * W + amount * (A @ W) / np.maximum(degree, 1)[:, None], W)
    return W


def diffuse(W, verts, faces, radius):
    """Smooths over a distance on the surface, not over a number of edges: the same softness on
    a mesh of 5,000 or 100,000 triangles."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import splu
    n, e = len(W), _edges(faces)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)
    step = np.mean(np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1))
    amount = 2. * (radius / step) ** 2 / 2.
    D = diags(d)
    return splu((D + amount * (D - A)).tocsc()).solve(D @ np.asarray(W, float))


def limit_influences(W, count=4, floor=.01):
    keep = -np.sort(-W, axis=1)[:, count - 1][:, None]
    W = np.where((W >= keep) & (W > floor), W, 0)
    # Ties can leave more than `count`.
    over = np.nonzero((W > 0).sum(1) > count)[0]
    for v in over:
        W[v, np.argsort(-W[v])[count:]] = 0
    return W / W.sum(1, keepdims=True)


def skin(x, W, pos, R, P):
    out = np.zeros((len(R), len(x), 3))
    for j in np.nonzero(W.any(0))[0]:
        v = np.nonzero(W[:, j])[0]
        out[:, v] += W[v, j][None, :, None] * (np.einsum("tab,vb->tva", R[:, j], x[v] - pos[j]) + P[:, j][:, None])
    return out


# ------------------------------------------------------------------ everything together

def solve(names, parents, positions, verts, faces, key_frames, sampler, num_frames, influences=8, log=print):
    """Rig of the welded rest mesh.

    key_frames: (K, V, 3) distinct poses of all vertices, for the weights.
    sampler(vertex_ids) -> (T, n, 3): every frame of some vertices, for the animation.
    """
    rig = Rig(names, parents, positions)
    vol = Volume(verts, faces)
    log("Skin weights from the body volume")
    dist = drop_islands(rig, bone_distances(rig, vol, verts), faces)
    prior = smooth_weights(prior_weights(rig, dist), faces, 3)
    rng = np.random.default_rng(0)
    # As many vertices for a small bone as for a large one.
    owner = prior.argmax(1)
    share = 1. / np.bincount(owner, minlength=len(rig.names))[owner]
    subset = rng.choice(len(verts), min(1500, len(verts)), replace=False, p=share / share.sum())
    subset.sort()
    x, target = verts[subset], key_frames[:, subset].astype(float)

    softness = .032 * np.ptp(verts, axis=0).max()
    log("Bending axes")
    Q, root = rig.solve_pose(x, prior[subset], target, iterations=5, hinges=False)
    R, P = rig.forward(Q, root)
    rig.set_hinges(R)
    prior = smooth_weights(prior_weights(rig, drop_islands(rig, bone_distances(rig, vol, verts), faces)), faces, 3)
    W = prior
    Q = root = None
    for k in range(3):
        log("Pose and weights, pass %d/3" % (k + 1))
        Q, root = rig.solve_pose(x, W[subset], target, Q, root, iterations=8 if k == 0 else 4)
        R, P = rig.forward(Q, root)
        W = fit_weights(rig, verts, key_frames, R, P, prior, strength=1.)
        W = limit_influences(diffuse(smooth_weights(W, faces, 3), verts, faces, softness), influences, .0005)
    log("Animation: %d frames" % num_frames)
    Q, root = rig.solve_pose(x, W[subset], sampler(subset).astype(float), iterations=12)
    # The rest pose is exact: the character is bound in it.
    rig.orient()
    rig.weights, rig.Q, rig.root = W, Q, root
    rig.R, rig.P = rig.forward(Q, root)
    return rig


def control_curves(rig):
    """Animation of the controls: {control: {"t": (T, 3) or None, "r": (T, 3)}}, in the space
    of each control's offset group."""
    T = lambda m: np.swapaxes(m, -1, -2)
    R, P, O = rig.R, rig.P, rig.O
    A = R @ O[None]
    out = {"cog": dict(t=P[:, 0] - rig.pos[0], r=euler_xyz(R[:, 0]))}
    for j, p in enumerate(rig.parent):
        if p < 0 or not rig.deform[j]:
            continue
        rest = O[p].T @ O[j]
        out["fk:" + rig.names[j]] = dict(t=None, r=euler_xyz(rest.T @ T(A[:, p]) @ A[:, j]))
    for limb in rig.limbs:
        a, b, c = limb["joints"][:3]
        end = limb["joints"][-1]
        out["ik:" + limb["name"]] = dict(t=P[:, end] - rig.pos[end], r=euler_xyz(R[:, end]))
        if end != c:
            out["heel:" + limb["name"]] = dict(t=None, r=euler_xyz(T(R[:, end]) @ R[:, c]))
        reach = np.linalg.norm(rig.pos[b] - rig.pos[a]) + np.linalg.norm(rig.pos[c] - rig.pos[b])
        rest = _pole(rig.pos[a], rig.pos[b], rig.pos[c], limb["axis"], reach)
        limb["pole"] = rest
        moving = getattr(rig, "pole_paths", {}).get(limb["name"])
        if moving is None or len(moving) != len(P):
            moving = _pole(P[:, a], P[:, b], P[:, c], R[:, a] @ limb["axis"], reach)
        out["pole:" + limb["name"]] = dict(t=moving - rest, r=None)
    return out


def calm(rig, log=None, quiet=30., wild=55., reach=3, skip=()):
    """A joint does not turn 90 degrees from one frame to the next: where the source motion makes it do so
    (ActionMesh flips a tail, a wrist or a spine now and then) the turn is spread over the frames around it.
    Everything slower than `quiet` degrees a frame is left exactly as it is."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from scipy.spatial.transform import Rotation
    R, P, count = rig.R.copy(), rig.P.copy(), 0
    if len(R) < 8:
        return
    for j, p in enumerate(rig.parent):  # parents come first
        if p < 0:
            continue
        local = np.swapaxes(rig.R[:, p], 1, 2) @ rig.R[:, j]
        if skip and rig.names[j].startswith(tuple(skip)):
            R[:, j] = rig.R[:, j]
            P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
            continue
        q = Rotation.from_matrix(local).as_quat()
        for t in range(1, len(q)):
            if q[t] @ q[t - 1] < 0:
                q[t] = -q[t]
        turning = lambda q: np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1)))
        count += int((turning(q) > wild).sum())
        for _ in range(4):
            speed = turning(q)
            if speed.max() <= (quiet if _ == 0 else wild):
                break
            jump = np.maximum(np.r_[speed, 0], np.r_[0, speed])
            w = gaussian_filter1d(maximum_filter1d(np.clip((jump - quiet) / (wild - quiet), 0, 1), 2 * reach + 1), 1.)[:, None]
            q = q * (1 - w) + gaussian_filter1d(q, 1.8, axis=0, mode="nearest") * w
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            local = Rotation.from_quat(q).as_matrix()
        R[:, j] = R[:, p] @ local
        P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
    if count and log:
        log("Calmed %d turns of more than %d degrees in a single frame" % (count, wild))
    rig.R, rig.P = R, P


CORE = ("spine", "chest", "neck", "head")


def steady_path(q, trust, stiff, limit, rounds=8):
    """Unit quaternions (T, 4) on a smooth path: shake faster than a few frames goes, and a frame that is
    more than about `limit` degrees off its neighbours' path loses its say. trust: (T,), 1 where it was seen well."""
    q = q.copy()
    for t in range(1, len(q)):
        if q[t] @ q[t - 1] < 0:
            q[t] = -q[t]
    D = np.diff(np.eye(len(q)), 3, axis=0)
    H, x, say = stiff * D.T @ D, q, trust
    for _ in range(rounds):
        x = np.linalg.solve(H + np.diag(say + 1e-4), q * (say + 1e-4)[:, None])
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        off = np.degrees(2 * np.arccos(np.clip(np.abs((x * q).sum(1)), 0, 1)))
        say = trust / (1 + (off / limit) ** 2) ** 2
    return x, off


def steady(rig, seen=None, log=None, root=False):
    """Holds the body together where the source motion pops or shakes. The trunk, neck and head are heavy:
    their direction in the world follows a smooth path. Limbs only lose what is far off their own path.
    seen: (T, J) how well the camera saw every joint; what it did not see follows the rig, not the source."""
    from scipy.spatial.transform import Rotation
    R, P, T, pops = rig.R.copy(), rig.P.copy(), len(rig.R), {}
    if T < 12:
        return
    for j, p in enumerate(rig.parent):  # parents come first
        if p < 0:
            if root:  # only before the feet are put on the ground
                q, _ = steady_path(Rotation.from_matrix(rig.R[:, j]).as_quat(), np.ones(T), 1.5, 6.)
                R[:, j] = Rotation.from_quat(q).as_matrix()
                D = np.diff(np.eye(T), 3, axis=0)
                P[:, j] = np.linalg.solve(np.eye(T) + .3 * D.T @ D, rig.P[:, j])
            continue
        name, trust = rig.names[j], np.ones(T) if seen is None else .1 + .9 * np.clip(seen[:, j], 0, 1)
        core = name.startswith(CORE) and not name.endswith("_end")
        turn = rig.R[:, j] if core else np.swapaxes(rig.R[:, p], 1, 2) @ rig.R[:, j]
        q, off = steady_path(Rotation.from_matrix(turn).as_quat(), trust, *((1.5, 4.) if core else (.15, 12.)))
        turn = Rotation.from_quat(q).as_matrix()
        R[:, j] = turn if core else R[:, p] @ turn
        P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
        if core and off.max() > 8:
            pops[name] = int((off > 8).sum())
    if pops and log:
        log("Held steady where the source motion pops: %s" % ", ".join("%s on %d frames" % x for x in pops.items()))
    rig.R, rig.P = R, P


def _path(x, trust, stiff):
    """A smooth path (T, k) close to x where it is trusted."""
    D = np.diff(np.eye(len(x)), 3, axis=0)
    return np.linalg.solve(stiff * D.T @ D + np.diag(trust + 1e-4), x * (trust + 1e-4)[:, None])


def stand(rig, contacts, camera, size, natural, log=None):
    """One camera sees where a paw is in the picture, not how far away it is. A paw that stands on the ground has
    only one place, though: where the line of sight meets the ground. Every planted paw goes there, the trunk moves
    and turns a little to stay above its legs, and between two steps the change fades along the line of sight, so
    that the picture stays the same. natural: for each paw, how far to the left of the body it stands at rest, and how high
    its joint is over the ground then."""
    from scipy.spatial.transform import Rotation
    T, up = len(rig.R), np.array([0, 1., 0])
    legs = [l for l in rig.limbs if l["type"] in ("leg", "front_leg") and len(l["joints"]) > 2]
    if T < 12 or not legs or not len(contacts):
        return []
    R, P, Rc, tc = rig.R.copy(), rig.P.copy(), np.asarray(camera[0], float), np.asarray(camera[1], float)
    eye = -np.einsum("tba,tb->ta", Rc, tc)
    flat = lambda x: (x * [1, 0, 1]) / np.maximum(np.linalg.norm(x * [1, 0, 1], axis=-1, keepdims=True), 1e-9)
    chest = next((rig.names.index(n) for n in ("chest", "spine_02", "spine_01") if n in rig.names), None)
    if chest is None:
        return []
    root = P[:, 0]
    ahead = flat(P[:, chest] - root)
    left = np.cross(up, ahead)
    look = flat(root - eye)
    long = np.linalg.norm(rig.pos[chest] - rig.pos[0]) * 1.5
    steps = []
    for a, b, j in np.asarray(contacts, int):
        leg = next((l for l in legs if _under(rig.parent, j, l["joints"][2])), None)
        if leg is None or j not in natural:
            continue
        t = np.arange(a, min(b + 1, T))
        side, high = natural[j]
        paw = P[t, j]
        ray = paw - eye[t]
        dip = -ray[:, 1] / np.linalg.norm(ray, axis=1)
        if np.median(dip) < .035:  # the camera is as low as the paws: no telling
            continue
        at = np.median(eye[t] + ray * ((eye[t, 1] - high) / -ray[:, 1])[:, None], 0)
        if np.linalg.norm(at - np.median(paw, 0)) > .6 * size:
            continue
        steps.append(dict(t=t, j=int(j), leg=leg["name"], paw=paw, at=at, dip=np.median(dip), side=side))
    if not steps:
        return []
    # The trunk (away from the camera, and round itself) and the paws (away from the camera), all at once.
    n, N = len(steps), 2 * T + len(steps)
    trust = [np.ones(len(s["t"])) for s in steps]
    for _ in range(8):
        A, y = [], []

        def row(entries, value, sigma):
            r = np.zeros(N)
            for i, v in entries:
                r[i] += v / sigma
            A.append(r)
            y.append(value / sigma)
        for i, s in enumerate(steps):
            for t, w in zip(s["t"], trust[i]):
                d = s["at"] - root[t]
                row([(2 * T + i, look[t] @ left[t]), (t, -look[t] @ left[t]), (T + t, np.cross(up, left[t]) @ d)], s["side"] - left[t] @ d, .05 * size / w)
                row([(2 * T + i, s["dip"])], 0, .008 * size)
        for t in range(T):
            row([(t, 1.)], 0, .25 * size)
            row([(T + t, max(abs(ahead[t] @ look[t]), .2) * long)], 0, .012 * size)
        for t in range(1, T - 1):
            row([(t - 1, 1.), (t, -2.), (t + 1, 1.)], 0, .0012 * size)
            row([(T + t - 1, 1.), (T + t, -2.), (T + t + 1, 1.)], 0, .0015)
        x = np.linalg.lstsq(np.array(A), np.array(y), rcond=None)[0]
        for i, s in enumerate(steps):
            off = [left[t] @ (s["at"] + x[2 * T + i] * look[t] - root[t] - x[t] * look[t]) + x[T + t] * np.cross(up, left[t]) @ (s["at"] - root[t]) - s["side"] for t in s["t"]]
            trust[i] = np.sqrt(1 / (1 + (np.array(off) / (.1 * size)) ** 2))
    away, turn = x[:T], x[T:2 * T]
    spin = Rotation.from_rotvec(turn[:, None] * up).as_matrix()
    R1 = np.einsum("tab,tjbc->tjac", spin, R)
    P1 = np.einsum("tab,tjb->tja", spin, P - root[:, None]) + (root + away[:, None] * look)[:, None]
    moved = []
    for l in legs:
        a, b, c = l["joints"][:3]
        ray = P[:, c] - eye
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        carried = P1[:, c] - P[:, c]
        want, sure = np.c_[(carried * ray).sum(1), np.zeros((T, 3))], np.full(T, .004)
        for i, s in enumerate(steps):
            if s["leg"] != l["name"]:
                continue
            go = s["at"] + x[2 * T + i] * np.median(look[s["t"]], 0) - s["paw"]
            far = (go * ray[s["t"]]).sum(1)
            want[s["t"], 0], want[s["t"], 1:], sure[s["t"]] = far, go - far[:, None] * ray[s["t"]], 1.
            moved.append(np.linalg.norm(go, axis=1).mean())
            s["moved"] = moved[-1] / size
        path = _path(want, sure, 1.)
        go = path[:, :1] * ray + path[:, 1:]
        lower = [j for j in range(len(rig.pos)) if _under(rig.parent, j, c)]
        P1[:, lower] = P[:, lower] + go[:, None]
        R1[:, lower] = R[:, lower]
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        q = _least_turn(unit(P[:, c] - P[:, a]), unit(P1[:, c] - P1[:, a]))
        P1[:, b] = P1[:, a] + np.einsum("tab,tb->ta", q, P[:, b] - P[:, a])
        for j in (a, b):
            R1[:, j] = np.einsum("tab,tbc->tac", q, R[:, j])
    rig.R, rig.P = R1, P1
    if log:
        log("Paws on the ground where the picture shows them: %d steps, moved %.1f%% of the size on average and %.1f%% at most; the body turned up to %.1f degrees"
            % (n, 100 * np.mean(moved) / size, 100 * np.max(moved) / size, np.degrees(np.abs(turn).max())))
    return steps


def clean(rig, contacts=(), log=None):
    """The motion as an animator would hand it over: the trunk, neck and head on a smooth path, every leg solved
    again from the hip to a smooth path of its foot, with a knee that turns with the body and never pops."""
    from scipy.spatial.transform import Rotation
    T, unit = len(rig.R), lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    if T < 12:
        return
    R0, P0, R, P = rig.R, rig.P, rig.R.copy(), rig.P.copy()
    quat = lambda m: Rotation.from_matrix(m).as_quat()
    even = np.ones(T)
    legs = [l for l in rig.limbs if l["type"] in ("leg", "front_leg", "arm") and len(l["joints"]) > 2]
    own = {j for l in legs for j in l["joints"]}
    for j, p in enumerate(rig.parent):  # parents come first
        if p < 0:
            R[:, j] = Rotation.from_quat(steady_path(quat(R0[:, j]), even, .8, 14.)[0]).as_matrix()
            P[:, j] = _path(P0[:, j], even, .4)
            continue
        P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
        if j in own:
            continue
        name = rig.names[j]
        if name.startswith("tail"):  # it has its own solve
            # and a hip that moves a little does not swing all of it; no more than a breath of smoothing: a tail is quick
            q = Rotation.from_matrix(R0[:, j]).as_quat()
            for t in range(1, len(q)):
                q[t] *= np.sign(q[t] @ q[t - 1]) or 1.
            q = np.pad(q, ((2, 2), (0, 0)), mode="edge")
            q = sum(w * q[i:len(q) - 4 + i] for i, w in enumerate((.06, .24, .4, .24, .06)))
            R[:, j] = Rotation.from_quat(q / np.linalg.norm(q, axis=1, keepdims=True)).as_matrix()
        elif name.startswith(CORE) and not name.endswith("_end"):
            R[:, j] = Rotation.from_quat(steady_path(quat(R0[:, j]), even, .8, 14.)[0]).as_matrix()
        else:
            R[:, j] = R[:, p] @ Rotation.from_quat(steady_path(quat(np.swapaxes(R0[:, p], 1, 2) @ R0[:, j]), even, .5, 8.)[0]).as_matrix()
    turned, poles = 1., {}
    for l in legs:
        a, b, c = l["joints"][:3]
        top = rig.parent[a]
        lower = [j for j in range(len(rig.pos)) if _under(rig.parent, j, c)]
        stand = even.copy()
        for t0, t1, j in contacts:
            if j in lower:
                stand[int(t0):int(t1) + 1] = 6.
        P[:, a] = P[:, top] + np.einsum("tab,b->ta", R[:, top], rig.pos[a] - rig.pos[top])
        goal = _path(P0[:, c], stand, .12)
        if len(l["joints"]) > 3 and l["type"] != "arm" and stand.max() > 1:
            # Hock and wrist: the bone below them turns calmly over a foot that stands, however much the mesh trembles there.
            d = l["joints"][3]
            long, foot = np.linalg.norm(rig.pos[d] - rig.pos[c]), _path(P0[:, d], stand, .12)
            lean = unit(_path(unit(P0[:, c] - P0[:, d]), even, 6.))
            w = _path((stand > 1).astype(float)[:, None], even, .5)
            goal = goal + np.clip(w, 0, 1) * (foot + long * lean - goal)
        # the pole vector: in front of the knee, on a calm path in the frame of the body that carries the leg
        reach = np.linalg.norm(rig.pos[b] - rig.pos[a]) + np.linalg.norm(rig.pos[c] - rig.pos[b])
        base = _root(rig, a)
        pole = _pole(P0[:, a], P0[:, b], P0[:, c], R0[:, a] @ l["axis"], reach) - P0[:, a]
        pole = np.einsum("tba,tb->ta", R0[:, base], pole)
        along = unit(P0[:, c] - P0[:, a])
        out = (P0[:, b] - P0[:, a]) - ((P0[:, b] - P0[:, a]) * along).sum(1, keepdims=True) * along
        trust = .05 + np.clip(np.linalg.norm(out, axis=1) / reach / .2, 0, 1) ** 2
        calm = _path(pole, trust, 14.)
        shake = lambda q: np.linalg.norm(q[2:] - 2 * q[1:-1] + q[:-2], axis=1).max()
        turned = max(turned, shake(pole) / max(shake(calm), 1e-9))
        side = np.einsum("tab,tb->ta", R[:, base], calm)
        poles[l["name"]] = P[:, a] + side
        # two bones to the foot's path
        l1, l2 = np.linalg.norm(rig.pos[b] - rig.pos[a]), np.linalg.norm(rig.pos[c] - rig.pos[b])
        v = goal - P[:, a]
        far = np.linalg.norm(v, axis=1)
        d = np.clip(far, abs(l1 - l2) * 1.02, .998 * (l1 + l2))
        u = v / far[:, None]
        n = unit(side - (side * u).sum(1, keepdims=True) * u)
        x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
        knee = P[:, a] + x[:, None] * u + np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0))[:, None] * n
        foot = P[:, a] + d[:, None] * u
        for j, end, at, now in ((a, b, P[:, a], knee - P[:, a]), (b, c, knee, foot - knee)):
            before = R0[:, j]
            was = unit(np.einsum("tab,b->ta", before, rig.pos[end] - rig.pos[j]))
            R[:, j] = _least_turn(was, unit(now)) @ before
            P[:, j] = at
        P[:, c] = foot
        # turns about the length of a bone only shake the skin
        for j in (a, b):
            q, bone = np.swapaxes(R[:, rig.parent[j]], 1, 2) @ R[:, j], unit(rig.pos[{a: b, b: c}[j]] - rig.pos[j])
            soft = Rotation.from_quat(steady_path(quat(q), even, 1.5, 6.)[0]).as_matrix()
            want = np.einsum("tab,b->ta", q, bone)
            R[:, j] = R[:, rig.parent[j]] @ _least_turn(np.einsum("tab,b->ta", soft, bone), want) @ soft
        for j in lower:
            p = rig.parent[j]
            if j != c:
                P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
            R[:, j] = Rotation.from_quat(steady_path(quat(R0[:, j]), stand, .15, 14.)[0]).as_matrix()
    if log:
        log("Motion cleaned: body and feet on smooth paths, pole vectors up to %.0f times calmer" % turned)
    rig.R, rig.P, rig.pole_paths = R, P, poles


def _under(parent, j, top):
    while j >= 0:
        if j == top:
            return True
        j = parent[j]
    return False


def _root(rig, j):
    """The part of the trunk that carries a leg."""
    p = rig.parent[j]
    while p >= 0 and not rig.names[p].startswith(CORE) and rig.parent[p] >= 0:
        p = rig.parent[p]
    return p


def _least_turn(a, b):
    """(T, 3, 3): the smallest turn from directions a to directions b."""
    v, c = np.cross(a, b), (a * b).sum(1)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-6)[:, None, None]


def _pole(a, b, c, axis, reach):
    """In front of the knee, in the plane of the leg, so that IK bends it exactly as solved. A leg that is
    almost straight has no such plane: there the hinge of the knee tells the direction."""
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    d = unit(-np.cross(axis, c - a))
    along = unit(c - a)
    out = (b - a) - ((b - a) * along).sum(-1, keepdims=True) * along  # from the line hip to ankle, to the knee
    bent = np.clip((np.linalg.norm(out, axis=-1, keepdims=True) / reach - .01) / .04, 0, 1)
    out = unit(out)
    bent = bent * np.clip(((out * d).sum(-1, keepdims=True) - .1) / .3, 0, 1)  # never behind the knee
    return b + .7 * reach * unit(d * (1 - bent) + out * bent)
