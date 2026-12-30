"""The rig bends itself: poses the clip never shows, to find where the skin would tear, and weights
relaxed there and only there."""
import numpy as np
from scipy import sparse

X, Y, Z = 0, 1, 2  # across the body, up, forward
POSES = [
    dict(neck_01=(X, 28), neck_02=(X, 28), head=(X, 15), neck=(X, 35)),
    dict(neck_01=(X, -28), neck_02=(X, -22), neck=(X, -30)),
    dict(neck_01=(Y, 25), neck_02=(Y, 25), head=(Y, 25), neck=(Y, 35)),
    # legs reaching, both ways
    dict(L_front_shoulder=(X, -45), L_hip=(X, 40), R_front_shoulder=(X, 40), R_hip=(X, -40)),
    dict(R_front_shoulder=(X, -45), R_hip=(X, 40), L_front_shoulder=(X, 40), L_hip=(X, -40)),
    # legs folded
    dict(L_front_shoulder=(X, -30), L_front_elbow=(X, -70), L_front_wrist=(X, 70), L_hip=(X, -35), L_knee=(X, 70), L_hock=(X, -55), L_ankle=(X, -30)),
    dict(R_front_shoulder=(X, -30), R_front_elbow=(X, -70), R_front_wrist=(X, 70), R_hip=(X, -35), R_knee=(X, 70), R_hock=(X, -55), R_ankle=(X, -30)),
    dict(L_front_shoulder=(Z, 25), R_front_shoulder=(Z, -25), L_hip=(Z, 25), R_hip=(Z, -25)),
    dict(L_front_shoulder=(Z, -18), R_front_shoulder=(Z, 18), L_hip=(Z, -18), R_hip=(Z, 18)),
    dict(spine_01=(Y, 16), spine_02=(Y, 16), chest=(Y, 16), neck_01=(Y, 14)),
    dict(spine_01=(X, 20), spine_02=(X, 18), chest=(X, 10), L_hip=(X, -30), R_hip=(X, -30)),
    dict(tail_01=(X, 45), tail_02=(X, 20), tail_03=(X, 20), tail_04=(X, 20), tail_05=(Y, 25)),
    # people
    dict(L_shoulder=(Z, 60), R_shoulder=(Z, -60)),
    dict(L_shoulder=(Z, -45), R_shoulder=(Z, 45), L_elbow=(Y, -80), R_elbow=(Y, 80)),
    dict(L_shoulder=(Y, -60), R_shoulder=(Y, 60)),
]


def _turn(axis, degrees):
    a = np.radians(degrees)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Bench:
    def __init__(self, points, faces, names, parents, pos):
        self.v, self.f, self.n, self.p, self.x = points, faces, list(names), list(parents), pos
        self.size = np.ptp(points, axis=0).max()
        ahead = (pos[self.n.index("chest")] - pos[0]) * [1, 0, 1] if "chest" in self.n else np.array([0, 0, 1.])
        if np.linalg.norm(ahead) < .1 * self.size:  # upright: across the hips
            l, r = (self.n.index(s + "_hip") if s + "_hip" in self.n else 0 for s in "LR")
            ahead = np.cross((pos[l] - pos[r]) * [1, 0, 1], [0, 1., 0])
        ahead = ahead / max(np.linalg.norm(ahead), 1e-9)
        self.axes = np.cross([0, 1., 0], ahead), np.array([0, 1., 0]), ahead
        e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        self.e = np.unique(np.sort(e, 1), axis=0)
        self.long = np.linalg.norm(points[self.e[:, 0]] - points[self.e[:, 1]], axis=1)
        self.poses = [p for p in ({k: a for k, a in q.items() if k in self.n} for q in POSES) if p]

    def bones(self, pose):
        R, T = [None] * len(self.n), [None] * len(self.n)
        for j, p in enumerate(self.p):  # parents come first
            M = _turn(self.axes[pose[self.n[j]][0]], pose[self.n[j]][1]) if self.n[j] in pose else np.eye(3)
            R[j] = (R[p] if p >= 0 else np.eye(3)) @ M
            T[j] = R[p] @ (self.x[j] - self.x[p]) + T[p] if p >= 0 else self.x[j]
        return np.array(R), np.array(T)

    def strain(self, W):
        """Per edge: how much it stretches or shrinks at worst, as a logarithm."""
        out = np.zeros(len(self.e))
        base = np.maximum(self.long, .003 * self.size)
        for pose in self.poses:
            R, T = self.bones(pose)
            A = np.einsum("vj,jab->vab", W, R)
            b = W @ (T - np.einsum("jab,jb->ja", R, self.x))
            v = np.einsum("vab,vb->va", A, self.v) + b
            r = np.linalg.norm(v[self.e[:, 0]] - v[self.e[:, 1]], axis=1)
            out = np.maximum(out, np.log(np.maximum(r + base - self.long, 1e-9) / base))
        return out


def relax(points, faces, names, parents, pos, W, log=None, rounds=14, fine=np.log(1.6), limit=8):
    """Weights with the torn places relaxed. Returns them with the share of torn edges before and after."""
    bench = Bench(points, faces, names, parents, pos)
    if not bench.poses:
        return W, 0., 0.
    n = len(points)
    i, j = bench.e.T
    k = 1 / np.maximum(bench.long, .002 * bench.size)
    A = sparse.csr_matrix((np.r_[k, k], (np.r_[i, j], np.r_[j, i])), (n, n))
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1))[:, 0], 1e-12)) @ A
    torn = lambda s: 100. * (s > np.log(2.2)).mean()
    strain = bench.strain(W)
    first = best = torn(strain)
    kept = W
    for _ in range(rounds):
        if best < .01:
            break
        where = np.zeros(n)
        for a in (i, j):
            np.maximum.at(where, a, strain)
        where = np.clip((where - fine) / .5, 0, 1)
        for _ in range(10):  # the flesh around it gives way too
            where = np.maximum(where, .93 * (A @ where))
        U = W
        for _ in range(12):
            U = U + (.6 * where)[:, None] * (A @ U - U)
        order = np.argsort(-U, axis=1)[:, limit:]
        np.put_along_axis(U, order, 0, 1)
        W = U / U.sum(1, keepdims=True)
        strain = bench.strain(W)
        now = torn(strain)
        if now < best:
            best, kept = now, W
    if log:
        log("Skin test: %d extreme poses, torn edges %.2f%% before, %.2f%% after relaxing the weights there" % (len(bench.poses), first, best))
    return kept, first, best


def even(points, faces, W, radius=.016, limit=8):
    """Weights without the small unevenness that shows as wrinkles on hips and shoulders: a diffusion over the
    surface, of about `radius` of the character's size. The motion of the clip hardly changes."""
    from scipy.sparse.linalg import splu
    n, r = len(points), radius * np.ptp(points, axis=0).max()
    rows, cols, values, area = [], [], [], np.zeros(n)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    third = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
    for k in range(3):
        i, j, o = faces[:, k], faces[:, (k + 1) % 3], faces[:, (k + 2) % 3]
        u, v = points[i] - points[o], points[j] - points[o]
        cot = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), .02, 20) / 2
        rows += [i, j]
        cols += [j, i]
        values += [cot, cot]
        area += np.bincount(i, third, n)
    A = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), (n, n))
    K = sparse.diags(np.asarray(A.sum(1))[:, 0]) - A
    U = np.maximum(splu((sparse.diags(np.maximum(area, 1e-9)) + r * r * K).tocsc()).solve(W), 0)
    np.put_along_axis(U, np.argsort(-U, axis=1)[:, limit:], 0, 1)
    return U / np.maximum(U.sum(1, keepdims=True), 1e-12)


def sprawls(names, pos):
    """Legs out to the sides, as a lizard has them."""
    out = []
    for a, b in (("front_shoulder", "front_paw"), ("hip", "paw")):
        for s in "LR":
            if s + "_" + a in names and s + "_" + b in names and "chest" in names:
                d = np.asarray(pos[names.index(s + "_" + b)], float) - pos[names.index(s + "_" + a)]
                ahead = (np.asarray(pos[names.index("chest")], float) - pos[0]) * [1, 0, 1]
                side = np.cross([0, 1., 0], ahead / max(np.linalg.norm(ahead), 1e-9))
                out.append(abs(d @ side) / max(np.linalg.norm(d), 1e-9))
    return len(out) == 4 and np.mean(out) > .45


def firm_trunk(points, faces, names, parent, pos, W, log=print):
    """Ribs and belly go with the spine. An arm or a thigh takes its own flesh along, and nothing further away than its joint."""
    from scipy.sparse.csgraph import dijkstra
    pos, names = np.asarray(pos, float), list(names)
    spine = [names.index(n) for n in ("pelvis", "spine_01", "spine_02", "spine_03", "chest") if n in names]
    if len(spine) < 3:
        return W
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n, long = len(points), np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1) + 1e-9
    G = sparse.csr_matrix((np.r_[long, long], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    G.data = np.minimum(G.data, 1e9)
    soft = lambda x: x * x * (3 - 2 * x)
    ahead = (pos[spine[-1]] - pos[spine[0]]) * [1, 0, 1]
    side = np.cross([0, 1., 0], ahead / max(np.linalg.norm(ahead), 1e-9))
    mid_ = W[:, spine[1:-1]].sum(1) > .5
    half = np.percentile(np.abs((points[mid_] - pos[spine[0]]) @ side), 90) if mid_.sum() > 20 else np.abs(points @ side).max()
    free, out, wide = np.zeros(n), W.copy(), sprawls(names, pos)
    seat = np.zeros(n)  # what a thigh gives back goes to the hips it hangs on
    for s in "LR":
        for top, low, near, far in (("front_shoulder", "front_elbow", .9 if wide else .5, 1.6 if wide else 1.15), ("hip", "knee", 2. if wide else .8, 3.4 if wide else 2.4)):
            if s + "_" + top not in names or s + "_" + low not in names:
                continue
            a, b = names.index(s + "_" + top), names.index(s + "_" + low)
            below = [b]
            for j in range(len(names)):  # parents come first
                if parent[j] in below:
                    below.append(j)
            own = np.flatnonzero(W[:, below].sum(1) > .6)
            if len(own) < 5:
                continue
            g = dijkstra(G, indices=own, min_only=True) / np.linalg.norm(pos[b] - pos[a])
            keep = 1 - soft(np.clip((g - near) / (far - near), 0, 1))
            to = (points - pos[spine[0]]) @ side * np.sign((pos[a] - pos[spine[0]]) @ side or 1) / half
            own_side = soft(np.clip((to - .55) / .5, 0, 1)) if wide else soft(np.clip((to + .1) / .35, 0, 1))
            keep = keep * np.maximum(own_side, 1 - np.clip(g / (.5 if wide else 1.4), 0, 1))  # the flesh around the joint, on its own side of the body
            for j in [a] + below:
                free += out[:, j] * (1 - keep)
                out[:, j] *= keep
            mine = [a] + below
            if top == "hip":
                seat, free = seat + free, np.zeros(n)
            rest = np.setdiff1d(np.arange(len(names)), mine)
            short = np.clip(keep - out[:, mine].sum(1), 0, None)  # flesh that lies on the limb but went with the body
            left = np.maximum(out[:, rest].sum(1), 1e-9)
            give = np.minimum(short, left)
            out[:, rest] *= (1 - give / left)[:, None]
            out[:, a] += give
            if top == "front_shoulder" and s + "_scapula" in names:  # the shoulder blade: a patch around the joint
                j = names.index(s + "_scapula")
                k = .6 * (1 - soft(np.clip((g - far) / .9, 0, 1)))
                free += out[:, j] * (1 - k)
                out[:, j] *= k
    # what they gave back goes to the spine, each part to the bone it lies along
    line = pos[spine + ([names.index("neck_01")] if "neck_01" in names else [])]
    reach = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    way = line[-1] - line[0]
    way /= np.linalg.norm(way)
    at = np.interp((points - line[0]) @ way, (line - line[0]) @ way, reach)
    mid = (reach[:-1] + reach[1:]) / 2 if len(line) > len(spine) else reach
    hat = np.stack([np.interp(at, mid, np.eye(len(mid))[i]) for i in range(len(mid))], 1)[:, :len(spine)]
    out[:, spine] += free[:, None] * hat / np.maximum(hat.sum(1, keepdims=True), 1e-9)
    ahead_ = soft(np.clip(at / max(reach[-2], 1e-9) / .55, 0, 1))  # over the belly, further forward, to the back above it
    out[:, spine] += (seat * ahead_)[:, None] * hat / np.maximum(hat.sum(1, keepdims=True), 1e-9)
    out[:, spine[0]] += seat * (1 - ahead_)
    free = free + seat
    out /= np.maximum(out.sum(1, keepdims=True), 1e-9)
    # evened out where something changed
    A = sparse.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    A.data[:] = 1
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    m = np.clip(np.abs(out - W).sum(1) * 3, 0, 1)
    for _ in range(6):
        m = np.maximum(m, A @ m)
    for _ in range(14):
        out += .6 * m[:, None] * (A @ out - out)
    log("Trunk: ribs and belly follow the spine on %d%% of the skin" % round(100 * (free > .1).mean()))
    return out / out.sum(1, keepdims=True)


def stiff_head(points, names, pos, W):
    """A skull does not bend: from just behind the head joint on, the skin follows the head alone."""
    if "head" not in names or "head_end" not in names:
        return W
    h, e = names.index("head"), names.index("head_end")
    axis = np.asarray(pos[e], float) - pos[h]
    long = np.linalg.norm(axis)
    s = (points - pos[h]) @ (axis / long) / long
    neck = sorted(n for n in names if n.startswith("neck"))[-2:]  # its upper end only: the foot of the neck belongs to the chest
    near = [i for i, n in enumerate(names) if n in neck or n.startswith("head")]
    off = np.linalg.norm(points - pos[h] - s[:, None] * axis, axis=1) / long  # how far from the line through the skull
    w = np.clip((s + .50) / .32, 0, 1) * np.clip((.78 - off) / .2, 0, 1)
    w = w * w * (3 - 2 * w) * np.clip((W[:, near].sum(1) - .4) / .3, 0, 1)
    out = W * (1 - w[:, None])
    out[:, h] += w
    return out / out.sum(1, keepdims=True)


def haunch(points, faces, names, parent, pos, W, log=print, top="hip", under="knee", up=.6, ahead_=.95, behind=.6, belly=.30, low=.55, keel=.10, rear=.55, floor=.72):
    """A thigh that swings: the haunch turns with the leg and fades evenly into back, flank and tail, and the body between
    the two legs stays with the hips, so nothing is stretched from one leg to the other. In the neutral pose. Lengths in thighs."""
    from scipy.sparse.linalg import spsolve
    pos, names, n = np.asarray(pos, float), list(names), len(points)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    long = np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1) + 1e-9
    # cotangent stiffness: an even fade whatever the triangles look like
    i, j, k = faces.T
    I, J_, S = [], [], []
    for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
        u, v = points[a] - points[c], points[b] - points[c]
        cot = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-9), -.5, 5) / 2
        I += [a, b, a, b]
        J_ += [b, a, a, b]
        S += [-cot, -cot, cot, cot]
    L = sparse.csr_matrix((np.concatenate(S), (np.concatenate(I), np.concatenate(J_))), (n, n))
    area = np.zeros(n)
    ar = np.linalg.norm(np.cross(points[j] - points[i], points[k] - points[i]), axis=1) / 6
    for q in (i, j, k):
        np.add.at(area, q, ar)
    way = (pos[names.index("chest")] - pos[names.index("pelvis")]) * [1, 0, 1]
    way /= np.linalg.norm(way)
    side = np.cross([0, 1., 0], way)
    out = W.copy()
    for s in "LR":
        h, kn = names.index(s + "_" + top), names.index(s + "_" + under)
        below = [kn]
        for q in range(len(names)):
            if parent[q] in below:
                below.append(q)
        lower = W[:, below].sum(1)
        bone = pos[kn] - pos[h]
        f = np.linalg.norm(bone)
        t = (points - pos[h]) @ bone / f ** 2
        sg = np.sign((pos[h] - pos[names.index("pelvis")]) @ side)
        d = points - pos[h]
        x, y, z = d @ way / f, d[:, 1] / f, d @ side * sg / f
        hz = abs((pos[h] - pos[names.index("pelvis")]) @ side) / f
        mid = z < -hz  # over the middle of the body
        leg = W[:, below + [h]].sum(1)
        off = np.linalg.norm(d - np.clip(t, 0, 1)[:, None] * bone, axis=1) / f
        back = (d - np.clip(t, 0, 1)[:, None] * bone) @ way / f  # behind the bone: below zero
        one = ((lower > .5) & ((back > -rear) | (t > 1.15))) | ((t > low) & (leg > .5) & (off < .55) & (back > -rear))
        other = names.index(("R" if s == "L" else "L") + "_" + top)
        ob = [names.index(("R" if s == "L" else "L") + "_" + under)]
        for q in range(len(names)):
            if parent[q] in ob:
                ob.append(q)
        far = W[:, ob + [other]].sum(1) > .55
        # what never goes with the thigh: the back, the other side, the belly in front, the tail further out, arms and chest
        zero = (y > up) | ((z + hz < keel) & (y > -floor)) | (x > ahead_) | (x < -behind) | ((x > belly) & (y < -.05) & (z < .10) & ~one) | far
        one &= ~zero
        zero &= ~one
        g = one.astype(float)
        free = ~(one | zero)
        M = sparse.diags(1 / np.maximum(area, 1e-9))
        A = L @ M @ L  # biharmonic: it leaves both ends without a kink
        fr, fx = np.flatnonzero(free), np.flatnonzero(~free)
        x_ = spsolve((A[fr][:, fr] + 1e-9 * sparse.eye(len(fr))).tocsc(), -A[fr][:, fx] @ g[fx])
        g[fr] = np.clip(x_, 0, 1)
        g = np.maximum(g, lower)
        rest = np.setdiff1d(np.arange(len(names)), below + [h])
        r = out[:, rest].sum(1)
        new = out.copy()
        new[:, h] = np.clip(g - lower, 0, 1)
        body = 1 - new[:, below + [h]].sum(1)
        miss = r < 1e-3
        new[:, rest] = out[:, rest] * (body / np.maximum(r, 1e-9))[:, None]
        if miss.any():  # skin that knew only its leg: its share of the body goes to the hips
            new[np.ix_(np.flatnonzero(miss), rest)] = 0
            new[miss, names.index("pelvis")] += body[miss]
        out = new / new.sum(1, keepdims=True)
        log("%s hip: %d on the thigh, %d fixed, %d between" % (s, one.sum(), zero.sum(), free.sum()))
    # the pelvis under the haunch, evened out
    A = sparse.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))
    A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    m = np.clip(np.abs(out - W).sum(1) * 3, 0, 1)
    for _ in range(4):
        m = np.maximum(m, A @ m)
    for _ in range(10):
        out += .5 * m[:, None] * (A @ out - out)
    return out / out.sum(1, keepdims=True)
