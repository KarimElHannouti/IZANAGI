"""The animation of ActionMesh as it is, on a clean model.

ActionMesh gives a mesh that moves well and looks poor; a 360 video, a scan or a sculpt gives one that looks good and stands still.
Here the good one gets the motion of the other, and nothing is made up, evened or corrected on the way:

  1. the mesh of the footage is put in front of the camera, one rigid move a frame. Its animation is not touched
  2. the clean skin is laid on that mesh in its rest pose: a smooth deformation, part by part, that keeps its details
  3. every point of the clean skin then rides on the footage mesh. This is the animation that the rig has to give back
  4. weights: even ones, in wide soft rings along the legs, so that a wrist or a hock bends in a curve and not at an edge
  5. the joints are read straight from those points, frame by frame. Where ActionMesh makes a leg shorter for a moment, the elbow
     folds and the wrist does not. The head turns exactly as it turned there

    python retarget.py --onto izanagi_animated --clean dog.body.npz --out izanagi_new_body

For animals on four legs. body.py --onto calls it; every other body goes the old way there."""
import argparse
import json
import os
import pickle
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
import body as B

say = lambda m: print(m, flush=True)
FRONT, HIND = ("front_shoulder", "front_elbow", "front_wrist", "front_paw"), ("hip", "knee", "hock", "paw")


def _turns(v):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(v).as_matrix()


def _angle(M):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(M).as_rotvec()


def _normals(V, F):
    n, N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), np.zeros_like(V)
    for k in range(3):
        for a in range(3):
            N[:, a] += np.bincount(F[:, k], n[:, a], len(V))
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _best_turn(a, b, w=None):
    """The turn that takes the points a (around their middle) to b."""
    u, _, v = np.linalg.svd((b if w is None else w * b).T @ a)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v


def _soft(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ------------------------------------------------------------------ 1: the footage mesh in front of the camera
class Footage:
    """The mesh of ActionMesh on every frame, its rig, and the shot."""

    def __init__(self, project):
        from izanagi.solver.__main__ import _load, _source
        info = json.load(open(os.path.join(project, "mesh.json")))
        anim, V, F, _, sample, _, _ = _load(_source(project, info["source"]), info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
        move = lambda x: (np.asarray(x, float) + np.asarray(info["offset"])) * info["scale"]
        self.rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
        known = np.load(os.path.join(project, "match.npz"))
        self.fps, self.V, self.F = info["fps"], move(V), np.asarray(F)
        self.R, self.P, self.cam_R, self.cam_t, self.f = known["R"], known["P"], known["cam_R"], known["cam_t"], float(known["f"])
        W, H = (int(v) for v in known["size"])
        masks = np.unpackbits(np.load(os.path.join(project, "cut.npz"))["bits"], axis=1)[:, :H * W].reshape(-1, H, W)
        T = self.T = min(len(self.R), len(self.cam_R), len(masks))
        self.masks, self.W, self.H = masks[:T], W, H
        n = min(T, anim.num_frames, len(self.rig.R))
        self.raw = np.zeros((T,) + self.V.shape)
        for t in range(0, n, 16):  # what ActionMesh made, not what the rig made of it
            self.raw[t:min(t + 16, n)] = move(sample(list(range(t, min(t + 16, n)))))
        # where ActionMesh lets the animal pop over for some frames, the solver held the rig steady: the rig speaks there
        trunk = np.flatnonzero(self.rig.weights[:, [j for j, q in enumerate(self.rig.names) if q.startswith(("pelvis", "spine", "chest"))]].sum(1) > .5)
        popped = []
        for t in range(n):
            held = self.skin(t, self.rig.R[t], self.rig.P[t])
            a, b = (x[trunk] - x[trunk].mean(0) for x in (held, self.raw[t]))
            if len(trunk) > 50 and np.degrees(np.linalg.norm(_angle(_best_turn(a, b)))) > 18:
                self.raw[t] = held
                popped.append(t + 1)
        if popped:
            say("the mesh of the footage falls over on frame %s: the rig held it there" % ", ".join(map(str, popped)))
        self.own = n  # past its last frame there is only the rig, as it was matched

    def skin(self, t, R, P):
        rig, out = self.rig, np.zeros_like(self.V)
        for j in np.flatnonzero(rig.weights.max(0) > 1e-4):
            k = rig.weights[:, j] > 1e-4
            out[k] += rig.weights[k, j:j + 1] * ((self.V[k] - rig.pos[j]) @ R[j].T + P[j])
        return out

    def place(self):
        """(R, P, points, scale): the same motion in the world of the shot, only moved and turned as one piece."""
        from scipy.ndimage import gaussian_filter1d
        from scipy.optimize import minimize
        from scipy.spatial.transform import Rotation
        rig, names, n = self.rig, list(self.rig.names), self.own
        trunk = [names.index(q) for q in ("pelvis", "spine_01", "spine_02", "chest", "neck_01", "head", "tail_03", "tail_06") if q in names]
        body = trunk + [names.index(q) for q in ("L_hip", "R_hip", "L_scapula", "R_scapula", "L_front_shoulder", "R_front_shoulder") if q in names]  # a straight back alone does not say which side is up
        spread = lambda x: np.linalg.norm(x - x.mean(0))
        scale = float(np.median([spread(self.P[t][trunk]) / spread(rig.P[t][trunk]) for t in range(n)]))
        # the outline is drawn with points: every point of the mesh and the middle of every triangle, so close that a small brush closes the gaps
        k = 384. / max(self.W, self.H)
        r = np.random.default_rng(0)
        faces = self.F if len(self.F) < 60000 else self.F[r.choice(len(self.F), 60000, replace=False)]
        dots = lambda X: np.concatenate([X, X[faces].mean(1)])
        small = [cv2.resize(m * 255, (int(self.W * k), int(self.H * k)), interpolation=cv2.INTER_AREA) > 127 for m in self.masks]
        brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        def off(t, q):
            h, w = small[t].shape
            z = np.maximum(q[:, 2], 1e-6)
            x, y = ((q[:, 0] / z * self.f + self.W / 2) * k).astype(int), ((q[:, 1] / z * self.f + self.H / 2) * k).astype(int)
            on, fine = np.zeros((h, w), np.uint8), (x >= 0) & (y >= 0) & (x < w) & (y < h)
            on[y[fine], x[fine]] = 1
            on = cv2.morphologyEx(on, cv2.MORPH_CLOSE, brush) > 0
            return 1 - (on & small[t]).sum() / max(1, (on | small[t]).sum())
        turn, middle, x = [], [], np.zeros(6)
        start = []
        for t in range(n):
            a, b = rig.P[t][body], self.P[t][body]
            wide = np.where(np.arange(len(body)) < len(trunk), 1., 6.)[:, None]
            G = self.cam_R[t] @ _best_turn(a - a.mean(0), b - b.mean(0), wide) * scale
            c = self.cam_R[t] @ b.mean(0) + self.cam_t[t] - G @ a.mean(0) + G @ self.raw[t].mean(0)  # the middle of the skin, seen by the camera
            shape = dots(self.raw[t] - self.raw[t].mean(0))
            local = (shape @ G.T).astype(np.float32)

            last = x[:3].copy()

            def cost(x):
                return off(t, local @ _turns(x[:3]).T.astype(np.float32) + (c * np.exp(x[5]) + np.array([x[3], x[4], 0]) * c[2]).astype(np.float32)) + .15 * np.sum(x[:3] ** 2) + 4 * max(0, np.linalg.norm(x[:3]) - .35) ** 2 + .1 * np.sum((x[:3] - last) ** 2)
            best = min((minimize(cost, s, method="Nelder-Mead", options=dict(initial_simplex=np.r_[s[None], s + np.diag([.08, .08, .06, .02, .02, .04])], maxfev=200, xatol=1e-4, fatol=1e-5))
                        for s in ([.8 * x, np.zeros(6)] if t else [np.zeros(6)])), key=lambda r: r.fun)
            x = best.x
            start.append(1 - off(t, local @ _turns(x[:3]).T.astype(np.float32) + (c * np.exp(x[5]) + np.array([x[3], x[4], 0]) * c[2]).astype(np.float32)))
            turn.append(self.cam_R[t].T @ _turns(x[:3]) @ G / scale)
            middle.append(c * np.exp(x[5]) + np.array([x[3], x[4], 0]) * c[2])
        q = Rotation.from_matrix(turn).as_quat()
        for t in range(1, n):
            q[t] *= np.sign((q[t] * q[t - 1]).sum()) or 1
        turn = Rotation.from_quat(gaussian_filter1d(q, 1.1, axis=0, mode="nearest")).as_matrix()
        middle = np.array(middle)
        depth = np.exp(gaussian_filter1d(np.log(np.maximum(middle[:, 2], 1e-6)), 2.6, mode="nearest"))  # how far away says the outline only roughly
        world = np.zeros((n, 3))
        for t in range(n):
            local = (dots(self.raw[t] - self.raw[t].mean(0)) @ (self.cam_R[t] @ turn[t] * scale).T).astype(np.float32)
            s = middle[t, :2] / middle[t, 2]
            r = minimize(lambda x: off(t, local + np.array([x[0], x[1], 1], np.float32) * np.float32(depth[t])), s, method="Nelder-Mead", options=dict(initial_simplex=np.r_[s[None], s + np.diag([.02, .02])], maxfev=70))
            world[t] = self.cam_R[t].T @ (np.r_[r.x, 1] * depth[t] - self.cam_t[t])
        world = gaussian_filter1d(world, .6, axis=0, mode="nearest")
        say("the mesh of the footage lies on the picture by %.0f%%, with its own animation" % (100 * np.mean(start)))
        R, P, points = self.R[:self.T].copy(), self.P[:self.T].copy(), np.zeros_like(self.raw)
        for t in range(n):
            go = world[t] - self.raw[t].mean(0) @ (turn[t] * scale).T
            R[t], P[t], points[t] = turn[t] @ rig.R[t], rig.P[t] @ (turn[t] * scale).T + go, self.raw[t] @ (turn[t] * scale).T + go
        for t in range(n, self.T):  # scale 1 there: the matched rig is of the size of its rest pose
            points[t] = self.skin(t, R[t], P[t])
        return R, P, points, scale


# ------------------------------------------------------------------ 2 and 3: the clean skin on it
def _parts(b):
    """(V, 7): head, trunk, tail and the four legs, how much a point belongs to each."""
    group = []
    for j, n in enumerate(b.names):
        if "head" in b.at and B._under(b, j, b.at["head"]):
            group.append(0)
        elif n.startswith("tail"):
            group.append(2)
        elif n[:2] in ("L_", "R_") and any(q in n for q in HIND + ("shoulder", "elbow", "wrist", "ankle", "foot")):
            group.append(3 + (n[0] == "R") + 2 * ("front" in n))
        else:
            group.append(1)
    group = np.array(group)
    return np.stack([b.weights[:, group == k].sum(1) for k in range(7)], 1)


def lay(old, new, start, J0, seed=0):
    """(points, joints): the skin `new` (now at `start`, its joints at J0) on the skin `old`. An affine move for each of 420 places on the skin,
    neighbours alike; soft in the end, stiff in the beginning."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
    r, size = np.random.default_rng(seed), np.ptp(old.V, 0).max()
    Wo, Wn = _parts(old), _parts(new)
    So, Sn, No = Wo.argmax(1), Wn.argmax(1), _normals(old.V, old.F)
    n = len(start)
    pick = r.choice(n, min(n, 12000), replace=False)
    X, node = new.V[pick], [0]
    d = np.linalg.norm(X - X[0], axis=1)
    for _ in range(min(420, len(pick)) - 1):
        node.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(X - X[node[-1]], axis=1))
    node = pick[node]
    e = np.r_[new.F[:, [0, 1]], new.F[:, [1, 2]], new.F[:, [2, 0]]]
    # who is near whom over the skin, in the pose in which nothing touches
    D = dijkstra(sp.csr_matrix((np.linalg.norm(new.V[e[:, 0]] - new.V[e[:, 1]], axis=1) + 1e-9, (e[:, 0], e[:, 1])), (n, n)), False, node, limit=float(np.ptp(new.V, 0).max() * .25))
    D[~np.isfinite(D)] = 1e9
    K, near = 5, np.argsort(D, 0)[:6]
    dist = np.take_along_axis(D, near, 0)
    w = np.maximum(1 - dist[:K] / np.maximum(dist[K], 1e-9), 0) ** 2 + 1e-9
    w, near, lost = w / w.sum(0), near[:K], dist[0] > 1e8
    if lost.any():  # a loose piece
        near[:, lost], w[:, lost] = cKDTree(new.V[node]).query(new.V[lost], k=K)[1].T, 1 / K
    m, c0 = len(node), start[node]
    pairs = np.unique(np.sort(np.array([(i, j) for i in range(m) for j in np.argsort(D[i, node])[1:9] if D[i, node[j]] < 1e8]), 1), axis=0)

    def rows(X, near, w):
        q, k = len(X), len(near)
        v = w.T[:, :, None] * np.concatenate([X[:, None] - c0[near.T], np.ones((q, k, 1))], 2)
        return sp.csr_matrix((v.reshape(-1), (np.repeat(np.arange(q), 4 * k), (near.T[:, :, None] * 4 + np.arange(4)).reshape(-1))), (q, 4 * m)), np.einsum("kq,kqc->qc", w, c0[near])
    sel = r.choice(n, min(n, 14000), replace=False)
    Bs, cs = rows(start[sel], near[:, sel], w[:, sel])
    Ba, ca = rows(start, near, w)
    # the joints ride along, and those that both have should meet
    both = [j for j, q in enumerate(new.names) if q in old.at]
    jn, jw = [], []
    for j in both:
        family = [j, *new.children[j]] + ([new.parent[j]] if new.parent[j] >= 0 else [])
        d = np.linalg.norm(start[node] - J0[j], axis=1) + 1e3 * (new.weights[node][:, family].sum(1) <= .3)
        k = np.argsort(d)[:8]
        jn.append(k)
        jw.append(1 / np.maximum(d[k], .003 * size))
    jn, jw = np.array(jn).T, np.array(jw).T
    Bj, cj = rows(J0[both], jn, jw / jw.sum(0))
    joints = np.array([old.pos[old.at[new.names[j]]] for j in both])
    trust = 4 * np.array([.4 if "scapula" in new.names[j] or "end" in new.names[j] else 1. for j in both])
    a, b = pairs.T
    q, hard, L = len(pairs), np.where((Sn[node[a]] == 0) & (Sn[node[b]] == 0), 6., 1.), np.linalg.norm(c0[a] - c0[b], axis=1).mean() if len(pairs) else 1.
    half, i, j, v = (c0[a] + c0[b]) / 2, [], [], []
    for c in range(3):
        i, j, v = i + [np.arange(q) + c * q] * 2, j + [4 * a + c, 4 * b + c], v + [hard * L * 1.6, -hard * L * 1.6]
        i, j, v = i + [np.arange(q) + 3 * q] * 2, j + [4 * a + c, 4 * b + c], v + [hard * (half - c0[a])[:, c], -hard * (half - c0[b])[:, c]]
    i, j, v = i + [np.arange(q) + 3 * q] * 2, j + [4 * a + 3, 4 * b + 3], v + [hard, -hard]
    S, right = sp.csr_matrix((np.concatenate(v), (np.concatenate(i), np.concatenate(j))), (4 * q, 4 * m)), np.zeros((4 * q, 3))
    right[3 * q:] = hard[:, None] * (c0[b] - c0[a])
    Z = np.tile(np.eye(4)[:, :3], (m, 1))
    Z0 = Z.copy()
    ids = [np.flatnonzero(Wo[:, k] > .3) for k in range(7)]
    trees = [cKDTree(old.V[k]) if len(k) > 6 else None for k in ids]
    back = r.choice(len(old.V), min(len(old.V), 9000), replace=False)
    for stiff in np.geomspace(30, 1.2, 36):
        x = Ba @ Z + ca
        N = _normals(x, new.F)[sel]
        x, goal, trusted = x[sel], np.zeros((len(sel), 3)), np.zeros(len(sel))
        far = lambda d: np.minimum(1, .03 * size / np.maximum(d, 1e-9))
        Bi, Bt, Bw = [], [], []
        for k in range(7):
            on = np.flatnonzero(Sn[sel] == k)
            if trees[k] is None or not len(on):
                continue
            d, t = trees[k].query(x[on], k=6)
            t = ids[k][t]
            same = (No[t] * N[on][:, None]).sum(2)
            s = (d + .03 * size * (1 - same)).argmin(1)
            t, same, go = t[np.arange(len(on)), s], same[np.arange(len(on)), s], None
            go = old.V[t] - x[on]
            goal[on] = x[on] + .75 * (go * No[t]).sum(1, keepdims=True) * No[t] + .25 * go
            trusted[on] = (same > .25) * far(np.linalg.norm(go, axis=1))
            there, mine = back[So[back] == k], np.flatnonzero(Wn[sel][:, k] > .3)  # and every place of the old skin wants some of the new one
            if len(there) and len(mine):
                d, t = cKDTree(x[mine]).query(old.V[there])
                t = mine[t]
                Bi.append(t), Bt.append(old.V[there]), Bw.append(.6 * ((No[there] * N[t]).sum(1) > .25) * far(d))
        Bi, Bt, Bw = np.concatenate(Bi), np.concatenate(Bt), np.concatenate(Bw)
        A = sp.vstack([sp.diags(trusted) @ Bs, sp.diags(Bw) @ Bs[Bi], sp.diags(trust) @ Bj, stiff * 2.2 * S]).tocsr()
        rhs = np.r_[trusted[:, None] * (goal - cs), Bw[:, None] * (Bt - cs[Bi]), trust[:, None] * (joints - cj), stiff * 2.2 * right]
        Z = spsolve((A.T @ A + 1e-4 * sp.eye(4 * m)).tocsc(), A.T @ rhs + 1e-4 * Z0)
    x = Ba @ Z + ca
    say("the clean skin lies on it: %.2f%% of the length apart" % (100 * cKDTree(old.V).query(x[::5])[0].mean() / size))
    return x


class Ride:
    """Every point of the clean skin, carried by the patch of the footage mesh that it lies on."""

    def __init__(self, old, V, F, parts, points):
        from scipy.spatial import cKDTree
        size, theirs, mine = np.ptp(old.V, 0).max(), _parts(old), parts.argmax(1)
        No, N = _normals(old.V, old.F), _normals(V, F)
        self.V, self.old, self.points, self.id = V, old.V, points, np.zeros((len(V), 14), int)
        for k in range(7):
            on, there = np.flatnonzero(mine == k), np.flatnonzero(theirs[:, k] > .25)
            if len(there) < 14:
                there = np.arange(len(old.V))
            if len(on):
                self.id[on] = there[cKDTree(np.c_[old.V[there], No[there] * .025 * size]).query(np.c_[V[on], N[on] * .025 * size], k=14)[1]]
        self.w = np.exp(-(np.linalg.norm(old.V[self.id] - V[:, None], axis=2) / (.03 * size)) ** 2) + 1e-6
        self.w /= self.w.sum(1, keepdims=True)

    def __call__(self, t, on=slice(None)):
        a, b, w = self.old[self.id[on]], self.points[t][self.id[on]], self.w[on][:, :, None]
        ma, mb = (w * a).sum(1), (w * b).sum(1)
        u, _, v = np.linalg.svd(np.einsum("vkc,vkd->vcd", w * (b - mb[:, None]), a - ma[:, None]))
        u[:, :, 2] *= np.sign(np.linalg.det(u @ v))[:, None]
        return np.einsum("vab,vb->va", u @ v, self.V[on] - ma) + mb


# ------------------------------------------------------------------ 4: weights
class Skin:
    def __init__(self, b):
        import scipy.sparse as sp
        self.b, self.at = b, b.at
        e = np.r_[b.F[:, [0, 1]], b.F[:, [1, 2]], b.F[:, [2, 0]]]
        A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(b.V),) * 2)
        A.data[:] = 1
        self.A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        long = np.linalg.norm(b.V[e[:, 0]] - b.V[e[:, 1]], axis=1).mean() / np.ptp(b.V, 0).max()
        self.more = float(np.clip((.0033 / long) ** 2, .05, 4))  # the same width on a fine mesh and on a coarse one

    def even(self, X, rounds):
        for _ in range(max(1, int(round(rounds * self.more)))):
            X = .3 * X + .7 * (self.A @ X)
        return X

    def weights(self, V, pos):
        W = self.even(self.b.weights, 110)
        W /= W.sum(1, keepdims=True)
        for line in (FRONT, HIND):
            for side in "LR":
                j = [self.at[side + "_" + q] for q in line if side + "_" + q in self.at]
                if len(j) == len(line):
                    W = self._rings(W, V, pos, j + [self.at[q] for q in (side + "_" + line[-1] + "_end",) if q in self.at])
        W = self.even(W, 70) ** 1.35
        W = np.maximum(W / W.sum(1, keepdims=True) - .006, 0)  # the strong joints a little stronger, the crumbs away, no edge anywhere
        W /= W.sum(1, keepdims=True)
        # the head is one hard piece
        top = self.at["head"]
        mine = [k for k in range(len(self.b.names)) if B._under(self.b, k, top)]
        hard = _soft((self.even(self.b.weights[:, mine].sum(1), 21) - .12) / .62)
        rest = W.copy()
        rest[:, mine] = 0
        own = W[:, mine] + 1e-9 * (np.array(mine) == top)
        W = rest / np.maximum(rest.sum(1, keepdims=True), 1e-9) * (1 - hard[:, None])
        W[:, mine] = own / own.sum(1, keepdims=True) * hard[:, None]
        return W / W.sum(1, keepdims=True)

    def _rings(self, W, V, pos, j, wide=.55):
        """Along a leg the weights go from joint to joint in wide soft rings. Only on the leg itself: chest and belly keep their own."""
        W, m = W.copy(), W[:, j].sum(1)
        on = np.flatnonzero(m > .02)
        on_leg = _soft((W[on][:, j[1:]].sum(1) / np.maximum(m[on], 1e-9) - .1) / .3) * _soft((m[on] - .55) / .35)
        L = pos[j]
        seg = np.diff(L, axis=0)
        long = np.maximum(np.linalg.norm(seg, axis=1), 1e-9)
        at = np.r_[0, np.cumsum(long)]
        best, u = np.full(len(on), 1e9), np.zeros(len(on))
        for i in range(len(seg)):
            x = V[on] - L[i]
            a = np.clip(x @ seg[i] / long[i] ** 2, -9 if i == 0 else 0, 9 if i == len(seg) - 1 else 1)
            d = np.linalg.norm(x - np.clip(a, 0, 1)[:, None] * seg[i], axis=1)
            q = d < best
            best[q], u[q] = d[q], (at[i] + a * long[i])[q]
        full, here = np.zeros(len(V)), np.zeros(len(V))
        full[on], here[on] = u, 1
        share = np.maximum(self.A @ here, 1e-9)
        for _ in range(max(1, int(round(220 * self.more)))):
            full[on] = .4 * full[on] + .6 * (self.A @ full / share)[on]
        X = np.zeros((len(on), len(j)))
        X[:, 0] = 1
        last = len(j) - 1 if self.b.names[j[-1]].endswith("_end") else len(j)
        for i in range(1, last):
            b = _soft((full[on] - at[i]) / (2 * wide * min(long[i - 1], long[min(i, len(long) - 1)])) + .5)
            X[:, i], X[:, i - 1] = X[:, i - 1] * b, X[:, i - 1] * (1 - b)
        W[np.ix_(on, j)] = on_leg[:, None] * X * m[on, None] + (1 - on_leg[:, None]) * W[np.ix_(on, j)]
        return W


# ------------------------------------------------------------------ 5: the joints
class Reader:
    """The turn of every joint, read from where the points of the skin are."""

    def __init__(self, b, W, V, pos, Q, ride, seed=1):
        self.b, self.V, self.pos, self.Q, self.ride = b, V, pos, Q, ride
        J = self.J = len(b.names)
        r = np.random.default_rng(seed)
        p = (W / np.maximum(W.sum(0), 1)).sum(1)
        self.on = np.sort(r.choice(len(V), min(len(V), 9000), replace=False, p=p / p.sum()))
        self.Ws, self.Vs = W[self.on], V[self.on]
        self.sub = np.array([[B._under(b, k, j) for k in range(J)] for j in range(J)])
        self.up = [[k for k in range(J) if self.sub[k, j]] for j in range(J)]
        self.root = b.parent.index(-1)
        self.scale = .025 * np.ptp(V, 0).max()
        share = lambda *q: self.Ws[:, [i for i, x in enumerate(b.names) if any(x[2:].startswith(y) and x[1] == "_" for y in q)]].sum(1)
        # a front leg: less by where it is, more by which way each piece of it lies
        self.trust = np.clip(1 - .85 * share("front_elbow") - .6 * share("front_shoulder", "front_wrist") - .45 * share("front_paw"), .1, 2)
        self.pieces = []
        for q, much in (("front_shoulder", .4), ("front_elbow", 7.), ("front_wrist", 5.), ("front_paw", 4.), ("knee", .6), ("hock", 1.), ("paw", 2.), ("head", 40.)):
            for n in ([q] if q == "head" else ["L_" + q, "R_" + q]):
                if n in b.at:
                    j = b.at[n]
                    own = W[:, j] + (W[:, b.at[n + "_end"]] if n + "_end" in b.at else 0)
                    k = np.flatnonzero(own > (.9 if q == "head" else .55))
                    if len(k) > 20:
                        k = k if len(k) <= 500 else r.choice(k, 500, replace=False)
                        self.pieces.append((j, k, np.sqrt(much * len(self.on) * .03 / len(k))))
        unit = (np.ptp(V, 0).max() / 100) ** 2
        firm = [("L_front_elbow", "L_front_wrist", 5000.), ("L_front_wrist", "L_front_paw", 6000.), ("chest", "L_scapula", 20000.), ("L_hock", "L_paw", 1500.)]
        firm += [tuple("R" + n[1:] if n.startswith("L_") else n for n in f[:2]) + f[2:] for f in firm]
        spine = [n for n in ("pelvis", "spine_01", "spine_02", "chest", "neck_01", "neck_02", "head") if n in b.at]
        firm += [(p, q, 1500. if "neck" in q or q == "head" else 14000.) for p, q in zip(spine, spine[1:])]  # a back bends all along, not at one place
        self.firm = [(b.at[p], b.at[q], k * unit) for p, q, k in firm if p in b.at and q in b.at]

    def chain(self, R, root):
        P = np.zeros((self.J, 3))
        for j, p in enumerate(self.b.parent):
            P[j] = root if p < 0 else P[p] + R[p] @ (self.pos[j] - self.pos[p])
        return P

    def frame(self, t, R, root, rounds):
        goal, whole = self.ride(t, self.on), []
        for j, k, f in self.pieces:
            y = self.ride(t, k)
            whole.append((j, (self.V[k] - self.V[k].mean(0)) * f, (y - y.mean(0)) * f))
        J, Ws, n, s2 = self.J, self.Ws, 3 * self.J + 3, self.scale ** 2
        bent = lambda R, p, q: _angle((R[q] @ self.Q[q]) @ (R[p] @ self.Q[p]).T)  # none is the pose in which the skin was laid on

        def pose(R, root):
            P = self.chain(R, root)
            x = np.einsum("jab,vjb->vja", R, self.Vs[:, None] - self.pos) + P
            e = goal - (Ws[:, :, None] * x).sum(1)
            cost = (self.trust * s2 * (np.sqrt(1 + (e ** 2).sum(1) / s2) - 1)).sum()
            cost += .5 * sum(((b - a @ R[j].T) ** 2).sum() for j, a, b in whole) + .5 * sum(k * (bent(R, p, q) ** 2).sum() for p, q, k in self.firm)
            return P, x, e, cost

        def turn(q, M, j):
            M[:, 0, 3 * j + 1], M[:, 0, 3 * j + 2], M[:, 1, 3 * j] = q[:, 2], -q[:, 1], -q[:, 2]
            M[:, 1, 3 * j + 2], M[:, 2, 3 * j], M[:, 2, 3 * j + 1] = q[:, 0], q[:, 1], -q[:, 0]
        P, x, e, cost = pose(R, root)
        slow = 1.
        for _ in range(rounds):
            M = np.zeros((len(goal), 3, n))
            for j in range(J):
                k = np.flatnonzero(self.sub[j])
                turn((Ws[:, k, None] * (x[:, k] - P[j])).sum(1), M, j)
            M[:, 0, -3] = M[:, 1, -2] = M[:, 2, -1] = 1
            h = self.trust / np.sqrt(1 + (e ** 2).sum(1) / s2)
            A = (M * h[:, None, None]).reshape(-1, n)
            H, g = A.T @ M.reshape(-1, n), A.T @ e.reshape(-1)
            for j, a, b in whole:
                y = a @ R[j].T
                M = np.zeros((len(y), 3, n))
                for k in self.up[j]:
                    turn(y, M, k)
                M = M.reshape(-1, n)
                H += M.T @ M
                g += M.T @ (b - y).reshape(-1)
            for p, q, k in self.firm:
                i = np.arange(3 * q, 3 * q + 3)
                H[i, i] += k
                g[i] -= k * bent(R, p, q)
            D = np.diag(H) * .02 + 30
            for _ in range(6):
                step = np.linalg.solve(H + np.diag(slow * D), g)
                step *= min(1, .5 / max(np.linalg.norm(step[:-3].reshape(J, 3), axis=1).max(), 1e-9))
                own, go, Rn = _turns(step[:-3].reshape(J, 3)), [None] * J, np.zeros_like(R)
                for k, p in enumerate(self.b.parent):  # a joint turns with all that hangs on it
                    go[k] = own[k] if p < 0 else go[p] @ own[k]
                    Rn[k] = go[k] @ R[k]
                new = pose(Rn, root + step[-3:])
                if new[3] < cost:
                    break
                slow *= 4
            else:
                break
            done = cost - new[3] < 1e-4 * cost
            R, root, (P, x, e, cost), slow = Rn, root + step[-3:], new, max(slow / 3, 1e-3)
            if done:
                break
        return R, root, cost, np.linalg.norm(e, axis=1), np.array([np.linalg.norm(_angle(_best_turn(a @ R[j].T, b))) for j, a, b in whole])

    def __call__(self, R, P, rounds=24):
        T = len(R)
        R, P, off, turned = R.copy(), P.copy(), [], []
        for t in range(T):
            tries = [(R[t], P[t, self.root])] + ([(R[t - 1], P[t - 1, self.root])] if t else [])
            best = min((self.frame(t, a, b, rounds if i == 0 else rounds // 2) for i, (a, b) in enumerate(tries)), key=lambda q: q[2])
            R[t], P[t] = best[0], self.chain(best[0], best[1])
            off.append(best[3].mean()), turned.append(best[4])
        size, turned = np.ptp(self.V, 0).max(), np.degrees(turned)
        head = [i for i, q in enumerate(self.pieces) if self.b.names[q[0]] == "head"]
        say("the rig against the footage mesh: %.2f%% of the length apart%s" % (100 * np.mean(off) / size, ", the head turned %.1f degrees away at most" % turned[:, head[0]].max() if head else ""))
        return R, P


# ------------------------------------------------------------------ all of it
def _standing(b, W, V, pos):
    """(points, turns, joints): the skin back in the pose of the clean model, on level ground, with the tail over it."""
    J, N = len(b.names), b.names
    Q = np.full((J, 3, 3), np.nan)
    for j in range(J):
        w = W[:, j] ** 2
        k = np.flatnonzero(w > .05)
        if len(k) >= 30:
            w = w[k, None] / w[k].sum()
            Q[j] = _best_turn(V[k] - (w * V[k]).sum(0), b.V[k] - (w * b.V[k]).sum(0), w)
    order = sorted(range(J), key=lambda j: len(B._up(b, j, "")))
    for j in order:
        if np.isnan(Q[j]).any():
            Q[j] = Q[b.parent[j]] if b.parent[j] >= 0 else np.eye(3)

    def pose(Q):
        p = pos.copy()
        for j in order:
            if b.parent[j] >= 0:
                p[j] = p[b.parent[j]] + Q[b.parent[j]] @ (pos[j] - pos[b.parent[j]])
        X = np.zeros_like(V)
        for j in range(J):
            k = W[:, j] > 0
            X[k] += W[k, j:j + 1] * ((V[k] - pos[j]) @ Q[j].T + p[j])
        return X, p
    paw = [W[:, [j for j in range(J) if "paw" in N[j] and ("front" in N[j]) == f]].sum(1) > .5 for f in (True, False)]
    side = np.asarray(b.left, float)
    lean = lambda a: _turns(a * side)
    low = lambda a: (lambda X: X[paw[0], 1].min() - X[paw[1], 1].min())(pose(np.array([lean(a) @ q for q in Q]))[0])
    if all(k.sum() > 20 for k in paw):
        a, b_ = -.3, .3
        rising = low(.1) > low(0)
        for _ in range(16):
            mid = (a + b_) / 2
            a, b_ = (a, mid) if (low(mid) > 0) == rising else (mid, b_)
        Q = np.array([lean(mid) @ q for q in Q])
        tail = [j for j in order if N[j].startswith("tail")]
        on = W[:, tail].sum(1) > .5 if tail else np.zeros(len(V), bool)
        if len(tail) > 3 and on.any():
            flat, turn = Q.copy(), 0.
            floor = pose(Q)[0][paw[0] | paw[1], 1].min() + .015 * np.ptp(b.V, 0).max()
            tip = lambda a: pose(np.array([lean(a * min(1., (tail.index(j) + 1) / 4.)) @ q if j in tail else q for j, q in enumerate(flat)]))[0][on, 1].min()
            way = 1 if tip(.1) > tip(0) else -1
            while tip(way * turn) < floor and turn < 1.2:
                turn += .04
            for i, j in enumerate(tail):
                Q[j] = lean(way * turn * min(1., (i + 1) / 4.)) @ flat[j]
    X, p = pose(Q)
    shift = np.array([p[b.parent.index(-1)][0], X[:, 1].min(), p[b.parent.index(-1)][2]])
    return X - shift, Q, p - shift


def _anatomy(b, X):
    """The joints of the clean model where its skin is now."""
    out = np.zeros_like(b.pos)
    for j, p in enumerate(b.pos):
        d = np.linalg.norm(b.V - p, axis=1)
        w = np.exp(-(d / max(np.partition(d, min(400, len(d) - 1))[min(400, len(d) - 1)], 1e-6) / 1.2) ** 2)
        k = np.flatnonzero(w > 1e-3)
        w = w[k, None] / w[k].sum()
        ma, mb = (w * b.V[k]).sum(0), (w * X[k]).sum(0)
        a = b.V[k] - ma
        out[j] = mb + np.linalg.solve((w * a).T @ a + 1e-3 * np.eye(3) * (a ** 2).mean(), (w * a).T @ (X[k] - mb)).T @ (p - ma)
    return out


def retarget(project, new, out):
    """`project`: a rig that is locked to its footage. `new`: the clean Body. `out`: a project like every other one, with the same camera."""
    from izanagi.solver.__main__ import _load, _source, _write_mesh
    from scipy.spatial import cKDTree
    say("the animation of the footage mesh, as it is, on the clean model")
    shot = Footage(project)
    Rf, Pf, points, scale = shot.place()
    rig, kind = shot.rig, new.kind
    one = np.tile(np.eye(3), (1, len(rig.names), 1, 1))
    old = B.Body(rig.names, rig.parent, rig.pos * scale, rig.left, rig.weights, shot.V * scale, shot.F, one, (rig.pos * scale)[None], kind, shot.fps)
    # laid on: first bone by bone, then point by point
    face = B._face_on_face(old, new, B.whole_turn(old, new))
    face = face if face is not None and face[2] < .16 else None
    s, quiet = B._size(old, new), lambda *a: None
    like = B.shaped(new, old, face and face[1], log=quiet)
    R0, P0, s = B.onto(old, like, log=quiet, face=None if face is None else face[0], s=s)
    V = lay(old, new, B.posed(like, R0[0], P0[0], s), P0[0])
    skin = Skin(new)
    pos = _anatomy(new, V)
    W = skin.weights(V, pos)
    ride = Ride(old, V, new.F, _parts(new), points)
    X, Q, _ = _standing(new, W, V, pos)
    joints = _anatomy(new, X)
    # where the joints of the footage rig were is where the reading starts
    source = []
    for j, n in enumerate(new.names):
        while n not in old.at:
            j = new.parent[j]
            n = new.names[j]
        source.append(old.at[n])
    read = Reader(new, W, X, joints, Q, ride)
    R = np.einsum("tjab,jcb->tjac", Rf[:, source], Q)
    root = read.root
    P = np.stack([read.chain(R[t], Pf[t, source[root]] + Rf[t, source[root]] @ (pos[root] - old.pos[source[root]])) for t in range(len(R))])
    R, P = read(R, P)
    frames = np.zeros((len(R), len(X), 3), np.float32)
    for j in range(len(new.names)):
        k = np.flatnonzero(W[:, j] > 0)
        for t in range(len(R)):
            frames[t, k] += (W[k, j:j + 1] * ((X[k] - joints[j]) @ R[t, j].T + P[t, j])).astype(np.float32)
    # a project like every other one
    folder, name = os.path.split(os.path.abspath(out))
    glb = os.path.join(folder, name[len("izanagi_"):] + ".npz") if name.startswith("izanagi_") else os.path.abspath(out) + ".npz"
    np.savez(glb, rest=X.astype(np.float32), faces=new.F, fps=shot.fps, frames=frames)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)  # a film that is open in a player stays, and with it the folder
    _write_mesh(out, B.load_animated_glb(glb), 1., np.zeros(3), dict(source=glb, clip=None, first=0, backwards=False, still=0, level=None, swap=os.path.abspath(project)))
    where = {n: x.tolist() for n, x in zip(new.names, joints)}
    with open(os.path.join(out, "skeleton.json"), "w", encoding="utf-8") as f:
        json.dump(dict(type=kind, score=1., frame=0, auto=where, joints=[dict(name=n, parent=new.names[p] if p >= 0 else None, position=where[n]) for n, p in zip(new.names, new.parent)]), f, indent=1)
    B._solver("bind", "--project", out)
    path = os.path.join(out, "solved.pkl")
    made = pickle.load(open(path, "rb"))
    order = [new.names.index(n) for n in made.names]
    points = _load(_source(out, glb), None, 0, False, 0, None)[1]
    made.weights, made.R, made.P = W[cKDTree(X).query(points)[1]][:, order], R[:, order], P[:, order]
    pickle.dump(made, open(path, "wb"))
    B.again(out, (R, P, new.names))
    known = dict(np.load(os.path.join(out, "match.npz")))
    known.pop("contacts", None)
    np.savez(os.path.join(out, "match.npz"), as_is=1, **known)
    np.savez(os.path.join(out, "swap.npz"), names=new.names, R=R, P=P)
    B._solver("match", "--project", out)
    say("The new body moves: %s" % glb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onto", required=True, help="a rig that is locked to its footage")
    ap.add_argument("--clean", required=True, help="a body from the shelf, or a clean model of the same kind of animal")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    kind = json.load(open(os.path.join(a.onto, "skeleton.json")))["type"]
    if kind != "quadruped":
        raise SystemExit("ERROR: This is for animals on four legs. body.py --onto does the others.")
    retarget(a.onto, B.Body.load(a.clean) if a.clean.lower().endswith(".body.npz") else B.read(a.clean, kind, motion=False), a.out)
