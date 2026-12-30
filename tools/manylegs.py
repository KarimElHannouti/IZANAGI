"""Eight legs at once: ActionMesh loses count of them. The model's first pose is right, because it was made from the first
frame; from there every leg is followed through the footage itself, frame by frame, by its outline and by the marks on it.
The rig says what can move, the ground carries the feet that stand still."""
import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.spatial import cKDTree

FLIP = np.diag([1., -1., -1.])
DEPTH = 4e5  # how much the heights above the ground count
AIR = 6000.  # how much a foot in the air goes where the picture and the depth have it
GLIDE = 1500.  # how smooth the path of a foot in the air is
UPRIGHT = 4000.  # how much a leg stays in the upright plane through its hip and its foot
LEVEL = 3000.  # how much the body stays level with it
NEAR = 150.  # how much a foot in the air is held near the ground


def exp(w):
    """(n, 3) turns to matrices."""
    a = np.linalg.norm(w, axis=-1, keepdims=True)
    k = w / np.maximum(a, 1e-12)
    S = np.zeros(w.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 0], S[..., 1, 2], S[..., 2, 0], S[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    a = a[..., None]
    return np.eye(3) + np.sin(a) * S + (1 - np.cos(a)) * (S @ S)


def log(R):
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    a = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    return v * np.where(a < 1e-5, 1., a / np.maximum(np.sin(a), 1e-9))[..., None]


def cross(a):
    S = np.zeros(a.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2], S[..., 1, 0], S[..., 1, 2], S[..., 2, 0], S[..., 2, 1] = -a[..., 2], a[..., 1], a[..., 2], -a[..., 0], -a[..., 1], a[..., 0]
    return S


class Model:
    """The rig as the tracker sees it: a coarse skin, the joints that may move and how far. Every rotation is the turn from
    the rest pose, so the rest pose is all identity. Space: the camera's axes, x right, y up, z to the viewer."""

    def __init__(self, names, parent, pos, V, F, SI, SW, f, W, H):
        import first_look
        self.names, self.parent, self.pos, self.f, self.W, self.H = names, np.asarray(parent), np.asarray(pos, float), f, W, H
        keep, self.F = first_look.simpler(V, F, 9000)
        self.V, self.SI, self.SW = V[keep].astype(float), SI[keep], SW[keep]
        self.size = float(np.ptp(V, 0).max())
        J = len(names)
        self.below = np.eye(J, dtype=bool)
        for j in range(J - 1, 0, -1):
            self.below[self.parent[j]] |= self.below[j]
        # what may turn, and how willingly around each axis: (3, 3) weights in the rest pose's axes
        self.free, self.stiff, self.stop = [0], [np.zeros((3, 3))], {}
        up = np.array([0, 1., 0])
        for j, n in enumerate(names):
            part = n.split("_")
            if part[0] in "LR" and len(part) > 1 and part[1].startswith("leg") and part[-1] in ("hip", "knee", "hock", "paw"):
                child = [c for c in range(J) if parent[c] == j][0]
                bone = pos[child] - pos[j]
                bone = bone / np.linalg.norm(bone)
                root, tip = names.index("_".join(part[:2]) + "_hip"), names.index("_".join(part[:2]) + "_paw_end")
                out = (pos[tip] - pos[root]) * [1, 0, 1]
                hinge = np.cross(up, out / np.linalg.norm(out))
                h, b, e = np.outer(hinge, hinge), np.outer(bone, bone), np.eye(3)
                if part[-1] == "hip":  # lifts, swings, hardly twists
                    w = .3 * e + 12 * b
                else:  # one hinge
                    before = pos[j] - pos[parent[j]]
                    down = np.arctan2(np.cross(before, bone) @ hinge, before @ bone)
                    self.stop[len(self.free)] = hinge, -down - np.radians({"knee": 0, "hock": 3, "paw": 12}[part[-1]]), np.radians(135) - down
                    w = {"knee": .6, "hock": 2.5, "paw": 6.}[part[-1]] * h + 40 * (e - h)
            elif "palp" in n and part[-1] in ("01", "02"):
                w = 1.5 * np.eye(3)
            elif n == "tail_01":
                w = 80 * np.eye(3)
            else:
                continue
            self.free.append(j)
            self.stiff.append(w)
        self.free, self.stiff = np.array(self.free), np.array(self.stiff)
        self.tips = [names.index("%s_leg%d_paw_end" % (s, i)) for i in range(1, 5) for s in "LR" if "%s_leg%d_paw_end" % (s, i) in names]
        self.feelers = [names.index(s + "_palp_end") for s in "LR" if s + "_palp_end" in names]
        # what must stay above the ground: the ends of the legs, and their joints by half their thickness
        self.soles = [(j, 0.) for j in self.tips + self.feelers]
        self.soles += [(j, .018 * self.size) for j, n in enumerate(names) if n[2:5] == "leg" and n.split("_")[-1] in ("knee", "hock", "paw")]
        body = np.array([n[:2] not in ("L_", "R_") for n in names])
        trunk = np.flatnonzero((self.SW * body[self.SI]).sum(1) > .8)
        self.belly = self.V[trunk][:, 1].min()
        low = trunk[np.argsort(self.V[trunk][:, 1])[:len(trunk) // 2]]
        self.trunk = low[rng_pick(len(low), 80)]
        self.under = self.below[self.free][:, self.SI]  # (free, n, k)
        # legs may turn out longer in the footage than ActionMesh made them: from the hip on
        self.legs = [n[:-4] for n in names if n.endswith("_hip") and n[2:5] == "leg"]
        self.leg = np.array([next((i for i, l in enumerate(self.legs) if n.startswith(l) and not n.endswith("coxa")), -1) for n in names])
        self.hips = np.array([names.index(l + "_hip") for l in self.legs])
        self.tip_of = [names.index(l + "_paw_end") for l in self.legs]
        self.bows = [[names.index(l + "_" + k) for k in ("knee", "hock")] for l in self.legs]
        self.long = np.zeros(self.SI.shape + (3,))  # how far along its bone every vertex is
        for j, n in enumerate(names):
            if self.leg[j] >= 0 and not n.endswith("_end"):
                child = [c for c in range(J) if parent[c] == j][0]
                b = (self.pos[child] - self.pos[j]) / np.linalg.norm(self.pos[child] - self.pos[j])
                rows, k = np.nonzero(self.SI == j)
                self.long[rows, k] = np.maximum((self.V[rows] - self.pos[j]) @ b, 0)[:, None] * b

    def solve_chain(self, local, move, grow):
        R, P = np.zeros((len(self.names), 3, 3)), np.zeros((len(self.names), 3))
        for j, p in enumerate(self.parent):
            if p < 0:
                R[j], P[j] = local[j], move
            else:
                k = 1. if self.leg[p] < 0 else grow[self.leg[p]]
                R[j], P[j] = R[p] @ local[j], P[p] + R[p] @ (k * (self.pos[j] - self.pos[p]))
        return R, P

    def skin(self, R, P, grow, rows=slice(None)):
        j = self.SI[rows]
        more = np.where(self.leg[j] >= 0, grow[self.leg[j]] - 1, 0)
        x = np.einsum("nkab,nkb->nka", R[j], self.V[rows][:, None] - self.pos[j] + more[..., None] * self.long[rows]) + P[j]
        return x, (self.SW[rows][..., None] * x).sum(1)

    def project(self, y):
        z = np.maximum(-y[:, 2], 1e-3 * self.size)
        return np.stack([y[:, 0] / z * self.f + self.W / 2, -y[:, 1] / z * self.f + self.H / 2], 1)

    def slopes(self, x, y, P, rows=slice(None)):
        """How the projections move with the root's place, with every free turn and with the length of every leg."""
        return np.einsum("nab,nbc->nac", self.lens(y), self.slopes3(x, y, P, rows))

    def slopes3(self, x, y, P, rows=slice(None)):
        w = self.SW[rows][..., None]
        arm = np.einsum("fnk,nka->fna", self.under[:, rows], w * x) - np.einsum("fnk,nk->fn", self.under[:, rows], self.SW[rows])[..., None] * P[self.free][:, None]
        D = np.concatenate([np.repeat(np.eye(3)[None], len(y), 0)[:, :, None].transpose(0, 2, 1, 3)[:, 0][:, None], -cross(arm).transpose(1, 0, 2, 3)], 1)  # (n, 1 + free, 3, 3)
        D = D.transpose(0, 2, 1, 3).reshape(len(y), 3, -1)
        L = self.leg[self.SI[rows]]
        more = np.stack([((L == i)[..., None] * w * (x - P[h])).sum(1) for i, h in enumerate(self.hips)], 2)
        return np.concatenate([D, more], 2)

    def slope(self, j, P):
        """The same for the place of one joint, in space."""
        arm = np.where(self.below[self.free, j][:, None], P[j] - P[self.free], 0)
        D = np.concatenate([np.eye(3)[None], -cross(arm)]).transpose(1, 0, 2).reshape(3, -1)
        more = np.zeros((3, len(self.hips)))
        if self.leg[j] >= 0:
            more[:, self.leg[j]] = P[j] - P[self.hips[self.leg[j]]]
        return np.concatenate([D, more], 1)

    def lens(self, y):
        z = np.maximum(-y[:, 2], 1e-3 * self.size)
        A = np.zeros((len(y), 2, 3))
        A[:, 0, 0], A[:, 0, 2] = self.f / z, y[:, 0] / z ** 2 * self.f
        A[:, 1, 1], A[:, 1, 2] = -self.f / z, -y[:, 1] / z ** 2 * self.f
        return A

    def draw(self, u):
        im = np.zeros((self.H, self.W), np.uint8)
        for q in np.round(np.clip(u, -4000, 6000) * 16).astype(np.int32)[self.F]:
            cv2.fillConvexPoly(im, q, 1, cv2.LINE_8, 4)
        return cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def border(mask, step):
    """Points on the outline, all of it, holes too, and which way is out."""
    d = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2)
    gx, gy = cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1)
    pts = [q[::step, 0] for q in cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0] if len(q) > 6 * step]
    if not pts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    p = np.concatenate(pts)
    n = -np.stack([gx[p[:, 1], p[:, 0]], gy[p[:, 1], p[:, 0]]], 1)
    H, W = mask.shape
    inside = (p[:, 0] > 2) & (p[:, 0] < W - 3) & (p[:, 1] > 2) & (p[:, 1] < H - 3)
    return p[inside].astype(float), (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6))[inside]


def seen(model, y, u):
    """Vertices the camera sees."""
    t = y[model.F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(y)
    for k in range(3):
        np.add.at(vn, model.F[:, k], n)
    # simpler() sorts the corners of its triangles: the side a normal is on is found by looking from the bone
    cell = (u // 6).astype(int)
    h, w = model.H // 6 + 2, model.W // 6 + 2
    ok = (cell[:, 0] >= 0) & (cell[:, 1] >= 0) & (cell[:, 0] < w) & (cell[:, 1] < h)
    near = np.full((h, w), 1e9)
    np.minimum.at(near, (cell[ok, 1], cell[ok, 0]), -y[ok, 2])
    near = cv2.erode(near.astype(np.float32), np.ones((3, 3)))
    out = np.zeros(len(y), bool)
    out[ok] = -y[ok, 2] < near[cell[ok, 1], cell[ok, 0]] + .012 * model.size
    return out


class Relief:
    """What a depth network says about every frame, as heights above the ground. The network's depth has a scale and an
    offset of its own on every frame; the empty ground around the animal gives both. Heights: in camera heights."""

    def __init__(self, disp, masks, f):
        T, H, W = masks.shape
        self.f, self.H, self.W, self.disp, self.masks = f, H, W, disp, masks
        h, w = disp.shape[1:]
        y, x = np.mgrid[:h, :w].astype(float)
        self.x, self.y = (x + .5) / w * W - .5, (y + .5) / h * H - .5
        self.fit, self.off = [], []
        for t in range(T):
            m = cv2.resize(masks[t].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            free = cv2.dilate(m, np.ones((2 * (w // 45) + 1,) * 2)) == 0
            A = np.stack([self.x[free], self.y[free], np.ones(free.sum())], 1)[::7]
            d, k = disp[t][free][::7], np.ones(len(A))
            for _ in range(6):
                c = np.linalg.lstsq(A * k[:, None], d * k, rcond=None)[0]
                r = d - A @ c
                k = 1 / (1 + (r / (2 * np.median(np.abs(r)) + 1e-6)) ** 2)
            self.fit.append(c)
            self.off.append(np.median(np.abs(r)) / np.ptp(d))
        self.fit = np.array(self.fit)
        self.flat = float(np.median(self.off))  # how far from a plane the ground is
        self.roll = float(np.median(np.arctan2(self.fit[:, 0], self.fit[:, 1])))

    def normal(self, down):
        """The ground's normal for a camera that looks down by so many degrees."""
        a, r = np.radians(down), self.roll
        return np.array([-np.sin(r) * np.cos(a), np.cos(r) * np.cos(a), np.sin(a)])

    def heights(self, t, down):
        """(H, W) height above the ground at every pixel of the animal, in camera heights; -9 where it is not to be trusted."""
        a, b, c = self.fit[t]
        far = c + b * (self.H / 2 - self.f * np.tan(np.radians(down))) + a * self.W / 2  # the network's value at the horizon
        d = self.disp[t]
        plane = a * self.x + b * self.y + c
        eta = cv2.resize(((d - plane) / np.maximum(d - far, 1e-3)).astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
        eta[cv2.distanceTransform(self.masks[t].astype(np.uint8), cv2.DIST_L2, 5) < 2.5] = -9
        return eta


def ends(mask, px):
    """Where the thin parts of the cut-out end: the places furthest along the inside of it from its middle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    k = max(1., px / 2.)
    m = cv2.resize(mask.astype(np.uint8) * 255, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) > 110
    n, lab = cv2.connectedComponents(m.astype(np.uint8))
    m = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    at = -np.ones((m.shape[0] + 2, m.shape[1] + 2), int)
    ys, xs = np.nonzero(m)
    at[ys + 1, xs + 1] = np.arange(len(ys))
    a, b, w = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        o = at[ys + 1 + dy, xs + 1 + dx]
        a.append(np.flatnonzero(o >= 0)); b.append(o[o >= 0]); w.append(np.full(len(b[-1]), np.hypot(dx, dy)))
    a, b, w = map(np.concatenate, (a, b, w))
    fat = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1][ys, xs]
    D = dijkstra(coo_matrix((w, (a, b)), (len(ys), len(ys))).tocsr(), directed=False, indices=int(fat.argmax()))
    out, xy = [], np.stack([xs, ys], 1).astype(float)
    tree = cKDTree(xy)
    for i in np.argsort(-D):
        if not np.isfinite(D[i]) or D[i] < 22:
            continue
        if any(np.hypot(*(xy[i] - xy[j])) < 7 for j in out):
            continue
        if D[i] >= D[tree.query_ball_point(xy[i], 7)].max() - 1e-9:
            out.append(i)
    return (xy[out] + .5) * k - .5


class Footage:
    def __init__(self, masks, gray, px):
        self.M, self.G, self.px = masks, gray, px
        self.ends = [ends(m, px) for m in masks]
        self.edge = [border(m, max(2, int(round(px * .8)))) for m in masks]
        self.out = [cv2.distanceTransform(1 - m.astype(np.uint8), cv2.DIST_L2, 5) for m in masks]
        self.flow = {}

    def follow(self, a, b, p):
        """Marks at p in frame a, in frame b."""
        q, ok, win = p.astype(np.float32)[:, None], np.ones(len(p), bool), (int(4 * self.px) | 1,) * 2
        nx, st, _ = cv2.calcOpticalFlowPyrLK(self.G[a], self.G[b], q, None, winSize=win, maxLevel=3)
        bk, s2, _ = cv2.calcOpticalFlowPyrLK(self.G[b], self.G[a], nx, None, winSize=win, maxLevel=3)
        ok &= (st[:, 0] & s2[:, 0]).astype(bool) & (np.linalg.norm((bk - q)[:, 0], axis=1) < .25 * self.px)
        nx = nx[:, 0].astype(float)
        i = np.clip(np.round(nx).astype(int), 0, [self.M[b].shape[1] - 1, self.M[b].shape[0] - 1])
        return nx, ok & (self.out[b][i[:, 1], i[:, 0]] < 1.5)


def settle(model, film, t, local, move, grow, before=None, like=(), feet=(), glide=(), tips=(), high=None, floor=None, near=None, level=None, upright=None, stay=12., fixed=False, steady=150., its=8, reach=6.,
           only_root=False, weigh=1.):
    """The pose of frame t. before: (local, move, grow) it is expected to be near to. like: [(vertex rows, where they should
    be in the picture)]; feet: [(tip joint, where it stands)]; tips: [(joint, place in the picture, weight)]."""
    px, n_free = film.px, len(model.free)
    p, normal = film.edge[t]
    N = 3 + 3 * n_free + len(model.legs)
    grow = np.asarray(grow, float)
    for it in range(its):
        R, P = model.solve_chain(local, move, grow)
        x, y = model.skin(R, P, grow)
        u = model.project(y)
        A, g = np.zeros((N, N)), np.zeros(N)
        wide = reach * px * (1 + 1.5 * (1 - it / max(its - 1, 1)))

        # the outline: every point of it is on the edge of the model that faces the same way
        im = model.draw(u)
        q, own = border(im, max(1, int(px * .4)))
        if len(q) < 30:
            break
        d, k = cKDTree(np.c_[q, own * 1.6 * wide]).query(np.c_[p, normal * 1.6 * wide], distance_upper_bound=2.2 * wide)
        good = np.isfinite(d)
        rim = np.flatnonzero(cv2.distanceTransform(im, cv2.DIST_L2, 5)[np.clip(u[:, 1], 0, model.H - 1).astype(int), np.clip(u[:, 0], 0, model.W - 1).astype(int)] < 1.2 * px)
        if len(rim) < 30:
            rim = np.arange(len(u))
        # the front-most of the vertices next to that place of the model's edge answers to it
        hit = cKDTree(u[rim]).query(q[k[good]], 4)[1]
        hit = rim[hit]
        v = hit[np.arange(len(hit)), y[hit, 2].argmax(1)]
        rows, r, w = [v], [p[good] - q[k[good]]], []
        nn = normal[good]
        # and back: an edge of the model has an edge of the outline near it, unless another part lies behind it
        m_ = rng_pick(len(q), 500)
        dd, kk = cKDTree(np.c_[p, normal * 1.6 * wide]).query(np.c_[q[m_], own[m_] * 1.6 * wide], distance_upper_bound=2.2 * wide)
        inner = film.out[t][q[m_][:, 1].astype(int), q[m_][:, 0].astype(int)] > 0  # outside of the cut-out: must come in
        ok = np.isfinite(dd) & inner
        hit = rim[cKDTree(u[rim]).query(q[m_][ok], 4)[1]]
        rows.append(hit[np.arange(len(hit)), y[hit, 2].argmax(1)])
        r.append(p[kk[ok]] - q[m_][ok])
        nn = np.concatenate([nn, normal[kk[ok]]])
        rows, r = np.concatenate(rows), np.concatenate(r)
        across = (r * nn).sum(1)
        w = 1 / (1 + (across / wide) ** 2) ** 2
        S = model.slopes(x[rows], y[rows], P, rows)
        s = np.einsum("na,nab->nb", nn, S)
        scale = 300. / max(len(rows), 1) / px ** 2 * weigh
        A += scale * (s * w[:, None]).T @ s
        g += scale * s.T @ (w * across)
        S2 = .04 * scale
        A += S2 * np.einsum("nab,n,nac->bc", S, w, S)
        g += S2 * np.einsum("nab,n,na->b", S, w, r)

        # marks on the legs and the body
        for rows, to, much in like:
            if not len(rows):
                continue
            r = to - u[rows]
            w = 1 / (1 + (r ** 2).sum(1) / (1.6 * px) ** 2) ** 2
            S = model.slopes(x[rows], y[rows], P, rows)
            c = much * 300. / len(rows) / px ** 2
            A += c * np.einsum("nab,n,nac->bc", S, w, S)
            g += c * np.einsum("nab,n,na->b", S, w, r)

        # how high above the ground everything is that the camera sees
        if high is not None:
            n, D, eta, much = high
            vis = np.flatnonzero(seen(model, y, u))
            i = np.clip(np.round(u[vis]).astype(int), 0, [model.W - 1, model.H - 1])
            vis = vis[eta[i[:, 1], i[:, 0]] > -1]
            part = model.leg[model.SI[vis, 0]]  # as many on every leg, thin as they are
            vis = np.concatenate([k[rng_pick(len(k), 90 if i_ < 0 else 70)] for i_ in range(-1, len(model.legs)) for k in [vis[part == i_]]])
            i = np.clip(np.round(u[vis]).astype(int), 0, [model.W - 1, model.H - 1])
            e = eta[i[:, 1], i[:, 0]]
            if len(vis) > 50:
                if D is None:
                    D = float(np.median(-(y[vis] @ n) / (1 - e)))
                    high = (n, None, eta, much)
                r = -(y[vis] @ n + D * (1 - e)) / model.size
                w = 1 / (1 + (r / .12) ** 2) ** 2
                B = np.einsum("a,nab->nb", n, model.slopes3(x[vis], y[vis], P, vis)) / model.size
                c = much / len(vis)
                A += c * (B * w[:, None]).T @ B
                g += c * B.T @ (w * r)

        # ends of legs that show in the outline
        for j, to, much in tips:
            B = model.lens(P[j][None])[0] @ model.slope(j, P)
            r = to - model.project(P[j][None])[0]
            c = much * 10. / px ** 2 / (1 + (r @ r) / (12 * px) ** 2)
            A += c * B.T @ B
            g += c * B.T @ r

        # feet that stand
        for j, at, c in [(*x, 4e4) for x in feet] + list(glide):
            D = model.slope(j, P)
            c = c / model.size ** 2
            A += c * D.T @ D
            g += c * D.T @ (at - P[j])

        if upright is not None:  # a leg arches up and over, in the upright plane from its hip to its foot, more or less
            for i, hip in enumerate(model.hips):
                tip = model.tip_of[i]
                out = P[tip] - P[hip]
                s_ = np.cross(upright[0], out)
                if np.linalg.norm(s_) < .05 * model.size:
                    continue
                s_ /= np.linalg.norm(s_)
                base = model.slope(hip, P)
                for j in model.bows[i]:
                    D = s_ @ (model.slope(j, P) - base)
                    c = upright[1] / model.size ** 2
                    A += c * np.outer(D, D)
                    g -= c * D * (s_ @ (P[j] - P[hip]))
        if level is not None:  # the body keeps level with the ground, more or less
            lean = np.cross(R[0][:, 1], level[0])
            K = np.eye(3) - np.outer(level[0], level[0])
            A[3:6, 3:6] += level[1] * K
            g[3:6] += level[1] * lean
        if near is not None:  # a leg in the air is not far off the ground: the picture alone cannot tell its depth
            for j in model.tips:
                D = near[0] @ model.slope(j, P)
                c = near[2] / model.size ** 2
                A += c * np.outer(D, D)
                g += c * D * (near[1] - near[0] @ P[j])
        if floor is not None:
            deep = floor[1] - y[model.trunk] @ floor[0]
            k = model.trunk[deep > 0]
            if len(k):
                B = np.einsum("a,nab->nb", floor[0], model.slopes3(x[k], y[k], P, k))
                c = 1e6 / model.size ** 2 / len(model.trunk)
                A += c * B.T @ B
                g += c * B.T @ deep[deep > 0]
            for j, thick in model.soles:
                deep = floor[1] + thick - floor[0] @ P[j]
                if deep > 0:
                    D = floor[0] @ model.slope(j, P)
                    c = 4e4 / model.size ** 2
                    A += c * np.outer(D, D)
                    g += c * D * deep

        # the joints: near the rest pose, nearer still to where they were going
        for i, j in enumerate(model.free):
            a = slice(3 + 3 * i, 6 + 3 * i)
            up = R[model.parent[j]] if model.parent[j] >= 0 else np.eye(3)
            if i:
                bend = log(local[j][None])[0]
                hard = 1 + 60 * max(0, np.linalg.norm(bend) - .75) ** 2  # and past that angle it resists
                K = up @ (hard * model.stiff[i]) @ up.T
                A[a, a] += K
                g[a] -= hard * up @ model.stiff[i] @ bend
                if i in model.stop:  # a leg goes straight and no further
                    h, lo, hi = model.stop[i]
                    over = bend @ h - np.clip(bend @ h, lo, hi)
                    if over:
                        A[a, a] += 500. * np.outer(up @ h, up @ h)
                        g[a] -= 500. * over * (up @ h)
            if before is not None:
                c = stay if i else steady
                A[a, a] += c * np.eye(3)
                g[a] -= c * up @ log((local[j] @ before[0][j].T)[None])[0]
        if before is not None:
            c = np.array([60., 60., 400.]) / model.size ** 2
            A[range(3), range(3)] += c
            g[:3] -= c * (move - before[1])
            c = 1e7 if fixed else 3000.  # a leg keeps its length
            A[range(N - len(grow), N), range(N - len(grow), N)] += c
            g[N - len(grow):] -= c * (grow - before[2])
        c = 30. if before is not None else 300.
        A[range(N - len(grow), N), range(N - len(grow), N)] += c
        g[N - len(grow):] -= c * (grow - 1)
        if only_root:
            A, g = A[:6, :6], g[:6]
        A[np.diag_indices(len(A))] += 1e-3 * np.diag(A).max() * .02 + 1e-6
        step = np.linalg.solve(A, g)
        turn = step[3:3 + 3 * n_free].reshape(-1, 3)
        if not only_root:
            grow = np.clip(grow + np.clip(step[-len(grow):], -.08, .08), .8, 1.7)
        a = np.linalg.norm(turn, axis=1, keepdims=True)
        turn = turn * np.minimum(1, .35 / np.maximum(a, 1e-9))
        move = move + step[:3] * min(1, .15 * model.size / max(np.linalg.norm(step[:3]), 1e-9))
        local = local.copy()
        for i, w_ in enumerate(turn):
            j = model.free[i]
            up = R[model.parent[j]] if model.parent[j] >= 0 else np.eye(3)
            local[j] = up.T @ exp(w_[None])[0] @ up @ local[j]
        if np.abs(turn).max() < 2e-3 and np.linalg.norm(step[:3]) < 5e-4 * model.size:
            break
    return local, move, grow


def rng_pick(n, most):
    return np.arange(n) if n <= most else np.linspace(0, n - 1, most).astype(int)


def shape(model, local, move, grow):
    return model.skin(*model.solve_chain(local, move, grow), grow)[1]


def under(model, pose):
    """The ground as the body has it: where the feet of the rest pose would stand."""
    R, P = model.solve_chain(*pose)
    n = R[0][:, 1]
    return n, float(n @ (P[0] + R[0] @ (model.pos[model.tips].mean(0) - model.pos[0])))


def agree(model, mask, local, move, grow):
    u = model.project(shape(model, local, move, grow))
    im = model.draw(u) > 0
    return (im & mask).sum() / max((im | mask).sum(), 1)


def first(model, film, level, say, relief=None, down=None, root_only=False):
    """The camera of the first frame: from every side it could be on, the one whose outline fits."""
    import first_look
    m = film.M[0]
    ys, xs = np.nonzero(m)
    mid, wide = np.array([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2]), np.hypot(np.ptp(xs), np.ptp(ys))
    one, best, eye = np.ones(len(model.legs)), [], np.repeat(np.eye(3)[None], len(model.names), 0)
    for tilt in range(0, 61, 10):
        for yaw in (-30, -15, 0, 15, 30):
            for base in ([np.eye(3)] if level is None else [np.eye(3), level.T]):
                L = eye.copy()
                L[0] = first_look.view(tilt, yaw) @ base
                move = np.array([0, 0, -2.2 * model.size])
                for _ in range(4):
                    y = shape(model, L, move, one)
                    u = model.project(y)
                    lo, hi = u.min(0), u.max(0)
                    move = move * [1, 1, 0] + [0, 0, move[2] * np.hypot(*(hi - lo)) / wide]
                    move[:2] += (mid - (lo + hi) / 2) * [1, -1] * -move[2] / model.f
                L, move, _ = settle(model, film, 0, L, move, one, its=8, reach=9., only_root=True)
                best.append((agree(model, m, L, move, one), L, move))
    best.sort(key=lambda b: -b[0])
    say("first frame: outlines agree %.2f at best before the legs may bend" % best[0][0])
    if root_only:
        return best[0][1], best[0][2], one, best[0][0]
    tried = []
    for s, L, move in best[:6]:
        if relief is None:
            pose = settle(model, film, 0, L, move, one, near=(*under(model, (L, move, one)), NEAR), its=25, reach=6.)
        else:
            n, eta = relief.normal(down), relief.heights(0, down)
            L, move, _ = settle(model, film, 0, L, move, one, high=(n, None, eta, DEPTH), only_root=True, its=15, reach=6.)
            pose = settle(model, film, 0, L, move, one, high=(n, None, eta, DEPTH), its=25, reach=6.)
        tried.append((agree(model, m, *pose) - .01 * np.sqrt((log(pose[0][model.free[1:]]) ** 2).sum()), pose))
    s, pose = max(tried, key=lambda b: b[0])
    L = pose[0]
    look = np.degrees(np.arcsin(np.clip(L[0][2, 1], -1, 1)))
    say("first frame: %.2f of the outlines agree, the camera looks down %.0f degrees" % (agree(model, m, *pose), look))
    return pose


def paired(model, film, t, pose, lost):
    """Which leg ends where in the picture: the ones that are close first, then what is left over."""
    from scipy.optimize import linear_sum_assignment
    E, P = film.ends[t], model.solve_chain(*pose)[1]
    if not len(E):
        return []
    all_ = model.tips + model.feelers
    u = model.project(P[all_])
    d = np.linalg.norm(u[:, None] - E[None], axis=2) / film.px
    out, a, b = [], np.arange(len(all_)), np.arange(len(E))
    for gate, much in ((7., 1.), (45., .5)):
        if gate > 10:  # a leg that lost its end some frames ago looks for one that nobody has
            a = np.array([i for i in a if lost.get(all_[i], 0) > 2 and all_[i] in model.tips], int)
        if not len(a) or not len(b):
            break
        cost = np.minimum(d[np.ix_(a, b)], gate * 1.5)
        i, j = linear_sum_assignment(cost)
        ok = cost[i, j] < gate
        out += [(all_[a[p]], E[b[q]], much) for p, q in zip(i[ok], j[ok])]
        a, b = np.delete(a, i[ok]), np.delete(b, j[ok])
    return out


def altitude(model, pose, n, eta):
    """How high the camera is above the ground, for this pose, by the heights of all that is seen; and how well they agree."""
    y = shape(model, *pose)
    u = model.project(y)
    v = np.flatnonzero(seen(model, y, u))
    i = np.clip(np.round(u[v]).astype(int), 0, [model.W - 1, model.H - 1])
    e = eta[i[:, 1], i[:, 0]]
    v, e = v[e > -1], e[e > -1]
    D = float(np.median(-(y[v] @ n) / (1 - e)))
    return D, float(np.median(np.abs(y[v] @ n + D * (1 - e)))) / model.size


def marks(model, film, a, b, pose):
    """Vertices seen in frame a and where the marks at their place are in frame b."""
    y = shape(model, *pose)
    u = model.project(y)
    i = np.round(u).astype(int)
    ok = seen(model, y, u) & (i[:, 0] > 3) & (i[:, 1] > 3) & (i[:, 0] < model.W - 4) & (i[:, 1] < model.H - 4)
    ok[ok] = film.M[a][i[ok, 1], i[ok, 0]]
    rows = np.flatnonzero(ok)
    rows = rows[rng_pick(len(rows), 900)]
    to, good = film.follow(a, b, u[rows])
    return rows[good], to[good]


def track(model, film, level=None, say=print, relief=None, down=None):
    T = len(film.M)
    poses = [first(model, film, level, say, relief, down)]
    deep = lambda t, D: {}
    tall = []
    if relief is not None:
        n = relief.normal(down)
        deep = lambda t, D: dict(high=(n, D, relief.heights(t, down), DEPTH))
    near = (*under(model, poses[0]), NEAR) if relief is None else None
    poses[0] = settle(model, film, 0, *poses[0], tips=paired(model, film, 0, poses[0], {}), near=near, its=12, **deep(0, None))
    lost = {}
    for t in range(1, T):
        L, move, grow = poses[-1]
        guess, at = L.copy(), move.copy()
        if t > 1:
            L0, m0, _ = poses[-2]
            step = L[model.free] @ np.swapaxes(L0[model.free], 1, 2)
            guess[model.free] = exp(.7 * log(step)) @ L[model.free]
            at = move + .8 * (move - m0)
        like = [(*marks(model, film, t - 1, t, poses[-1]), 1.)]
        if t > 3:
            like.append((*marks(model, film, t - 3, t, poses[-3]), .5))
        if relief is None:
            floor, extra = [under(model, p) for p in poses[-6:]], {}
            near = (*(np.mean([f[k] for f in floor], 0) for k in (0, 1)), NEAR)
        else:
            tall.append(altitude(model, poses[-1], n, relief.heights(t - 1, down))[0])
            D = float(np.median(tall))
            near, extra = (n, -D, .1 * NEAR), dict(deep(t, D), level=(n, LEVEL), floor=(n, -D), upright=(n, UPRIGHT))
        rough = settle(model, film, t, guess, at, grow, (guess, at, grow), like, near=near, its=4, **extra)
        tips = paired(model, film, t, rough, lost)
        poses.append(settle(model, film, t, *rough, (guess, at, grow), like, tips=tips, near=near, **extra))
        held = {j for j, _, _ in tips}
        lost = {j: 0 if j in held else lost.get(j, 0) + 1 for j in model.tips}
        if t % 20 == 0:
            say("following the legs: frame %d/%d, overlap %.2f" % (t + 1, T, agree(model, film.M[t], *poses[-1])) + ("" if relief is None else ", camera %.2f sizes above the ground, heights off by %.3f" % (D / model.size, altitude(model, poses[-1], n, relief.heights(t, down))[1])))
    return poses


def standing(model, film, poses):
    """[(tip, first frame, last frame)] a foot stays where it is, for a camera that stands still."""
    u = np.stack([model.project(model.solve_chain(*p)[1]) for p in poses]) / film.px
    T = len(u)
    walk = np.median(np.linalg.norm(u[4:, 0] - u[:-4, 0], axis=1)) / 4 if T > 8 else 0.
    out = []
    for j in model.tips:
        x = u[:, j].copy()
        for a in range(2):
            x[1:-1, a] = np.median(np.stack([u[:-2, j, a], u[1:-1, j, a], u[2:, j, a]]), 0)
        v = np.full(T, 9.)
        v[1:-1] = np.linalg.norm(x[2:] - x[:-2], axis=1) / 2
        v[0], v[-1] = v[1], v[-2]
        still = v < np.clip(.3 * walk, .2, .5)
        t = 0
        while t < T:
            if not still[t]:
                t += 1
                continue
            e = t
            while e + 1 < T and (still[e + 1] or e + 2 < T and still[e + 2]) and np.linalg.norm(x[e + 1] - np.median(x[t:e + 1], 0)) < 1.6:
                e += 1
            while not still[e]:
                e -= 1
            if e - t >= 3:
                last = out[-1] if out and out[-1][0] == j else None
                if last and t - last[2] <= 4 and np.linalg.norm(np.median(x[t:e + 1], 0) - np.median(x[last[1]:last[2] + 1], 0)) < 1.6:
                    out[-1] = (j, last[1], e)  # one stand, seen badly for a moment
                else:
                    out.append((j, t, e))
            t = e + 1
    return out


def lifted(model, film, poses, stands, eta, n, D):
    """Where every foot is while it is in the air, by its place in the picture and its height in the depth: {tip: (T, 4)}
    place in space and how much to believe it."""
    T, S, out = len(poses), model.size, {}
    joints = [model.project(model.solve_chain(*p)[1]) for p in poses]
    smooth = lambda x, k: np.convolve(np.pad(x, 6, mode="edge"), (lambda g: g / g.sum())(np.exp(-.5 * (np.arange(-6, 7) / k) ** 2)), "valid")
    for j in model.tips:
        down, h, uv, sure = np.zeros(T, bool), np.full(T, np.nan), np.zeros((T, 2)), np.zeros(T)
        for k, a, b in stands:
            if k == j:
                down[a:b + 1] = True
        for t in range(T):
            uv[t] = joints[t][j]
            E = film.ends[t]
            d = np.linalg.norm(E - uv[t], axis=1) / film.px if len(E) else np.array([99.])
            if d.min() < 4:
                uv[t], sure[t] = E[d.argmin()], 1
            x, y = np.round(uv[t]).astype(int)
            r = int(1.6 * film.px)
            w = eta[t][max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
            w = w[w > -1]
            if len(w) > 6 and sure[t]:
                h[t] = np.median(w) * D / S
        ok = np.isfinite(h)
        if ok.sum() < 3:
            continue
        zero = np.median(h[down & ok]) if (down & ok).sum() > 3 else 0.  # what the network makes of this foot when it stands
        h = np.interp(np.arange(T), np.flatnonzero(ok), h[ok]) - np.clip(zero, -.03, .05)
        h = np.array([np.median(h[max(0, t - 2):t + 3]) for t in range(T)])
        h[down] = 0
        h = np.clip(smooth(h, 1.5), 0, .2) * S
        q = np.stack([smooth(uv[:, 0], .7), smooth(uv[:, 1], .7)], 1)
        ray = np.c_[(q[:, 0] - model.W / 2) / model.f, -(q[:, 1] - model.H / 2) / model.f, -np.ones(T)]
        X = ray * ((h - D) / np.minimum(ray @ n, -1e-3))[:, None]
        out[j] = np.c_[X, np.where(down, 0, .2 + .8 * smooth(sure, 1.))]
    return out


def lengths(model, poses, where):
    """How long every leg must be to reach the places it stands on: one length for both sides."""
    joints, chain, need = [model.solve_chain(*p) for p in poses], {}, {}
    for j, (when, spots) in where.items():
        hip, q, long = model.hips[model.leg[j]], j, 0.
        while q != hip:
            long += np.linalg.norm(model.pos[q] - model.pos[model.parent[q]])
            q = model.parent[q]
        chain[j] = long
        far = np.linalg.norm(spots - np.array([joints[t][1][hip] for t in when]), axis=1)
        need.setdefault(model.names[j][2:6], []).append(np.percentile(far, 90) / .96)
    grow = np.ones(len(model.legs))
    now = np.median([p[2] for p in poses], 0)
    for l in range(len(model.legs)):  # and as long as they were on the frames so far
        pair = [i for i, n in enumerate(model.legs) if n[2:] == model.legs[l][2:]]
        k = [j for j in chain if model.leg[j] in pair]
        if k:
            long = np.mean([chain[j] for j in k])
            far = need[model.legs[l][2:6]]
            grow[l] = np.clip(max(np.mean(far) / long, .97 * max(far) / long, .95 * np.mean(now[pair])), .85, 1.7)
    return grow


def carried(model, poses, n, D):
    """A heavy body on eight legs hardly rocks: its tilt changes slowly and stays near the ground's, its belly over the
    ground. Returns the poses and the way up of the body on every frame. The legs find their places again afterwards."""
    T = len(poses)
    slow = lambda x, k: np.stack([np.convolve(np.pad(c, 3 * k, mode="edge"), (lambda g: g / g.sum())(np.exp(-.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)), "valid") for c in x.T], 1)
    up = slow(np.array([L[0][:, 1] for L, _, _ in poses]), 10)
    up = .35 * up / np.linalg.norm(up, axis=1, keepdims=True) + .65 * n
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    hips = model.pos[model.hips].mean(0) - model.pos[0]
    out, at = [], []
    for (L, m, k), u in zip(poses, up):
        axis = np.cross(L[0][:, 1], u)
        a = np.linalg.norm(axis)
        L = L.copy()
        middle = m + L[0] @ hips
        if a > 1e-6:
            L[0] = exp((axis / a * np.arctan2(a, L[0][:, 1] @ u))[None])[0] @ L[0]
        out.append((L, middle, k))
        belly = model.skin(*model.solve_chain(L, middle - L[0] @ hips, k), k, model.trunk)[1] @ n + D
        at.append([middle @ n, max(0., .004 * model.size - belly.min())])
    at = np.array(at)
    high = slow(at[:, :1], 4)[:, 0] + slow(np.array([[at[max(0, t - 6):t + 7, 1].max()] for t in range(T)]), 4)[:, 0]
    return [(L, middle + (h - middle @ n) * n - L[0] @ hips, k) for (L, middle, k), h in zip(out, high)], up


def settle_down(model, film, poses, relief, down, rounds, say, grow=None):
    """Again over the whole clip, on the ground the depth network found: feet that stand do not move, legs keep one length,
    and every frame leans on the ones before and after it."""
    T, n = len(poses), relief.normal(down)
    eta = [relief.heights(t, down) for t in range(T)]
    fixed = grow is not None
    for r in range(rounds):
        D = float(np.median([altitude(model, poses[t], n, eta[t])[0] for t in range(0, T, 3)]))
        stands = standing(model, film, poses)
        feet, where = [[] for _ in range(T)], {}
        for j, t0, t1 in stands:
            q = np.array([model.project(model.solve_chain(*poses[t])[1][[j]])[0] for t in range(t0, t1 + 1)])
            ray = np.c_[(q[:, 0] - model.W / 2) / model.f, -(q[:, 1] - model.H / 2) / model.f, -np.ones(len(q))]
            spots = ray * (-D / np.minimum(ray @ n, -1e-3))[:, None]
            at = np.median(spots, 0)
            a, b = where.get(j, (np.zeros(0, int), np.zeros((0, 3))))
            where[j] = np.r_[a, np.arange(t0, t1 + 1)], np.vstack([b, spots])
            for t in range(t0, t1 + 1):
                feet[t].append((j, at))
        grow = grow if fixed else lengths(model, poses, where)
        air = lifted(model, film, poses, stands, eta, n, D)
        poses, up = carried(model, poses, n, D)
        for sweep in (range(T), range(T - 1, -1, -1)):
            for t in sweep:
                near = [poses[k] for k in (t - 1, t + 1) if 0 <= k < T]
                guess = near[0][0].copy()
                if len(near) == 2:
                    f = model.free
                    guess[f] = exp(.5 * log(near[1][0][f] @ np.swapaxes(near[0][0][f], 1, 2))) @ near[0][0][f]
                aim = (guess, np.mean([q[1] for q in near], 0), grow)
                like = [(*marks(model, film, k, t, poses[k]), .7) for k in (t - 1, t + 1) if 0 <= k < T]
                L, m, _ = poses[t]
                glide = []
                if len(near) == 2:  # a foot in the air goes on a smooth path
                    Pa, Pb = (model.solve_chain(*q)[1] for q in near)
                    stand = {j for j, _ in feet[t]}
                    glide = [(j, (Pa[j] + Pb[j]) / 2, GLIDE) for j in model.tips if j not in stand]
                    glide += [(j, x[t, :3], AIR * x[t, 3]) for j, x in air.items() if j not in stand and x[t, 3] > 0]
                poses[t] = settle(model, film, t, L, m, grow, aim, like, feet=feet[t], glide=glide, tips=paired(model, film, t, poses[t], {}), high=(n, D, eta[t], .5 * DEPTH),
                                  floor=(n, -D), near=(n, -D, .1 * NEAR), level=(up[t], 5 * LEVEL), upright=(n, UPRIGHT), stay=40., fixed=True, steady=1500., its=5, reach=4.)
        say("round %d: overlap %.3f; %d stands; the camera is %.2f sizes above the ground, looking down %.0f degrees" % (
            r + 1, np.mean([agree(model, film.M[t], *poses[t]) for t in range(0, T, 4)]), len(stands), D / model.size, down))
    return poses, (n, -D), stands, grow


def lens(make, film_of, disp, masks, level, f, guess, say):
    """The lens and how far the camera looks down, when nobody measured them: what makes the first frames fit best, outlines
    and heights together. Returns f, degrees."""
    best = None
    for k in (1., 1.6, 2.5) if guess else (1.,):
        model = make(f * k)
        relief = Relief(disp, masks, f * k)
        L, move, _, fit = first(model, film_of, level, lambda *a: None, root_only=True)
        one = np.ones(len(model.legs))
        for down in range(25, 66, 5):
            n, eta = relief.normal(down), relief.heights(0, down)
            pose = settle(model, film_of, 0, L, move, one, high=(n, None, eta, DEPTH), only_root=True, its=10)
            pose = settle(model, film_of, 0, *pose, high=(n, None, eta, DEPTH), its=15)
            D, off = altitude(model, pose, n, eta)
            lean = np.degrees(np.arccos(np.clip(pose[0][0][:, 1] @ n, -1, 1)))
            bent = float(np.sqrt((log(pose[0][model.free[1:]]) ** 2).sum(1).mean()))
            stretch = float(np.abs(np.log(pose[2])).mean())
            cost = (1 - agree(model, film_of.M[0], *pose)) + 3 * off + .004 * lean + .15 * bent + .3 * stretch
            say("  lens %.0f, down %d: overlap %.3f, heights off %.3f, body off level %.0f, legs bent %.2f, longer %.2f: %.3f" % (f * k, down, agree(model, film_of.M[0], *pose), off, lean, bent, stretch, cost))
            if best is None or cost < best[0] - .002:
                best = cost, f * k, down
    return best[1:]


def grown(x, X, SI, SW, R, P, model, grow):
    """Points x of a skin, given their rest pose X, with every leg grow times as long. R, P: the pose they are in."""
    names, parent, pos = model.names, model.parent, model.pos
    new, moved = np.zeros_like(x), np.array(P)
    along = {}
    for j, n in enumerate(names):
        p = parent[j]
        if p >= 0:
            k = 1. if model.leg[p] < 0 else grow[model.leg[p]]
            moved[j] = moved[p] + (P[j] - P[p]) * k
        if model.leg[j] >= 0 and not n.endswith("_end"):
            child = [c for c in range(len(names)) if parent[c] == j][0]
            along[j] = (pos[child] - pos[j]) / np.linalg.norm(pos[child] - pos[j])
    for j in range(len(names)):
        rows, k = np.nonzero(SI == j)
        d = np.repeat((moved[j] - P[j])[None], len(rows), 0)
        if j in along:
            d += (grow[model.leg[j]] - 1) * np.maximum((X[rows] - pos[j]) @ along[j], 0)[:, None] * (R[j] @ along[j])
        np.add.at(new, rows, SW[rows, k][:, None] * d)
    return x + new, moved


def rebuild(project, rig, info, model, grow, say):
    """The project again with legs as long as the footage has them: the model, its animation, the skeleton as it was set,
    and new weights."""
    import json, os, subprocess, sys
    from izanagi.solver.__main__ import _load, _source, _write_mesh
    anim, verts, _, seam, _, _, _ = _load(_source(project, info["source"]), info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
    scale, offset, W = info["scale"], np.array(info["offset"]), np.asarray(rig.weights)[seam]
    SI = np.argsort(-W, 1)[:, :6]
    SW = np.take_along_axis(W, SI, 1)
    SW /= SW.sum(1, keepdims=True)
    there, back = lambda x: (np.asarray(x, float) + offset) * scale, lambda x: x / scale - offset
    X, eye = there(anim.rest), np.repeat(np.eye(3)[None], len(rig.pos), 0)
    rest, pos = grown(X, X, SI, SW, eye, np.asarray(rig.pos, float), model, grow)
    T = min(anim.num_frames, len(rig.R))
    out = np.zeros((T, len(X), 3), np.float32)
    for t in range(T):
        out[t] = back(grown(there(anim.frames([t])[0]), X, SI, SW, rig.R[t], rig.P[t], model, grow)[0])
    path = os.path.join(project, "proportions.npz")
    more = dict(uv=anim.uv) if anim.uv is not None else {}
    if anim.image:
        more.update(image=np.frombuffer(anim.image[1], np.uint8), kind=np.array(anim.image[0]))
    np.savez(path, rest=back(rest).astype(np.float32), faces=anim.faces, fps=anim.fps, frames=out, **more)
    again = _load(path)
    low = again[1][:, 1].min()
    moved = np.array([offset[0], -low, offset[2]])
    with open(os.path.join(project, "skeleton.json"), encoding="utf-8") as f:
        skeleton = json.load(f)
    at = dict(zip(model.names, (back(pos) + moved) * scale))
    for j in skeleton["joints"]:
        old = skeleton.get("auto", {}).get(j["name"])
        if old is not None:  # what the lessons and the person changed stays the same change
            skeleton["auto"][j["name"]] = (at[j["name"]] + np.array(old) - j["position"]).tolist()
        j["position"] = at[j["name"]].tolist()
    _write_mesh(project, again[0], scale, moved, dict(source=os.path.abspath(path), clip=None, first=0, backwards=False, still=0, level=None))
    with open(os.path.join(project, "skeleton.json"), "w", encoding="utf-8") as f:
        json.dump(skeleton, f, indent=1)
    say("The legs get the length they have in the footage, and the rig is made again from there")
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, "-m", "izanagi.solver", "bind", "--project", project], check=True, env=dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(here, "..", "scripts")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])))


def fits(names, cam):
    """Six legs or more, and a camera that stands still."""
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    return sum(n[2:5] == "leg" and n.endswith("_hip") for n in names) >= 6 and np.abs(R - R[0]).max() < 1e-3 and np.ptp(t, axis=0).max() < 1e-6


def run(project, camera, masks, frames, say):
    """match.npz and the camera, for a rig with many legs."""
    import os, pickle
    import depth
    from izanagi.bundle import Reader

    def load():
        rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
        mesh, r = Reader(project, "mesh"), Reader(project, "rig")
        k = r["influences"]
        SI, SW = np.array(r.array("weight_joints")).reshape(-1, k)[:, :6], np.array(r.array("weights")).reshape(-1, k)[:, :6]
        skin = np.array(mesh.array("points")).reshape(-1, 3).astype(float), np.array(mesh.array("faces")).reshape(-1, 3), SI, SW / SW.sum(1, keepdims=True)
        return rig, mesh.data, lambda f: Model(list(rig.names), rig.parent, rig.pos, *skin, f, W, H)
    cam = np.load(camera)
    M = np.load(masks).astype(bool)
    T, H, W = M.shape
    files = [frames % (t + 1) for t in range(T)]
    kept = os.path.join(os.path.dirname(os.path.abspath(masks)), "depth.npy")
    disp = np.load(kept) if os.path.isfile(kept) else depth.disparity(files, say)
    if len(disp) != T:
        disp = depth.disparity(files, say)
    np.save(kept, disp)
    ys, xs = np.nonzero(M[0])
    px = float(np.hypot(np.ptp(xs), np.ptp(ys))) / 160
    film = Footage(M, [cv2.imread(f, 0) for f in files], px)
    rig, info, make = load()
    level = None if info.get("level") is None else np.array(info["level"])
    stage = os.environ.get("IZ_STAGE")  # for trials: the first pass, kept
    if stage and os.path.isfile(stage):
        f, down, poses = pickle.load(open(stage, "rb"))
    else:
        f, down = eval(os.environ["IZ_LENS"]) if "IZ_LENS" in os.environ else lens(make, film, disp, M, level, float(cam["f"]), "level" not in cam, say)
    say("the lens is about %.0f degrees wide, the camera looks down %.0f degrees" % (2 * np.degrees(np.arctan(W / 2 / f)), down))
    relief, model = Relief(disp, M, f), make(f)
    if relief.flat > .04:
        say("WARNING: the ground around the animal does not look flat to the depth network. Feet may stand too high or too low.")
    if not (stage and os.path.isfile(stage)):
        poses = track(model, film, level, say, relief, down)
        if stage:
            pickle.dump((f, down, poses), open(stage, "wb"))
    poses, _, _, grow = settle_down(model, film, poses, relief, down, 1, say)
    if np.abs(grow - 1).max() > .04:
        say("length of the legs, against the model's: " + ", ".join("%s %.2f" % (l, g) for l, g in zip(model.legs, grow)))
        rebuild(project, rig, info, model, grow, say)
        rig, info, make = load()
        model = make(f)
    one = np.ones(len(model.legs))
    poses = [(L, m, one) for L, m, _ in poses]
    poses, (n, d), stands, _ = settle_down(model, film, poses, relief, down, 2, say, one)
    write(project, model, poses, n, d, stands, f, files, M, Reader(project, "standing"), say)


def write(project, model, poses, n, d, stands, f, files, M, stand, say):
    """To the world of the rig: the ground at 0, the animal where the rig stands and facing the way it does."""
    import os
    from izanagi.bundle import Writer
    names, T = model.names, len(poses)
    R, P = (np.array(x) for x in zip(*(model.solve_chain(*p) for p in poses)))
    v, c = np.cross(n, [0, 1., 0]), n[1]
    A = np.eye(3) + cross(v[None])[0] + cross(v[None])[0] @ cross(v[None])[0] / (1 + c)
    chest = names.index("chest")
    e, a = A @ (P[0, chest] - P[0, 0]), model.pos[chest] - model.pos[0]
    y = np.arctan2(a[0], a[2]) - np.arctan2(e[0], e[2])
    A = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ A
    R, P = A @ R, P @ A.T
    P[..., 1] -= d
    soles = []
    for j, a_, b_ in stands:  # the skin stands on the ground, not the bone inside of it
        rows = np.flatnonzero((model.SI[:, 0] == model.parent[j]) & (model.SW[:, 0] > .5))
        if len(rows):
            soles += [model.skin(R[t], P[t], poses[t][2], rows)[1][:, 1].min() for t in (a_, (a_ + b_) // 2, b_)]
    low = float(np.median(soles)) if soles else 0.
    home = np.array(stand["joints"][0]["position"], float)
    shift = np.array([home[0] - P[0, 0, 0], -d - low, home[2] - P[0, 0, 2]])
    P = P + [shift[0], -low, shift[2]]
    cam_R = np.repeat((FLIP @ A.T)[None], T, 0)
    cam_t = -np.einsum("tab,b->ta", cam_R, shift)
    contacts = np.array([(a_, b_, model.parent[j]) for j, a_, b_ in stands], int).reshape(-1, 3)
    for old in ("match.npz.raw", "match.npz.before"):  # they belong to an earlier match
        if os.path.isfile(os.path.join(project, old)):
            os.remove(os.path.join(project, old))
    np.savez(os.path.join(project, "match.npz"), R=R, P=P, cam_R=cam_R, cam_t=cam_t, f=f, size=[model.W, model.H], contacts=contacts)
    slide = [np.linalg.norm(P[a_:b_ + 1, j] - P[a_:b_ + 1, j].mean(0), axis=1).max() / model.size for j, a_, b_ in stands]
    say("overlap with the cut-out: mean %.3f, worst %.3f; standing feet slide at most %.2f%% of the body, %.2f%% in general" % (
        *(lambda q: (np.mean(q), min(q)))([agree(model, M[t], *poses[t]) for t in range(T)]), 100 * max(slide or [0]), 100 * np.median(slide or [0])))
    m = np.zeros((T, 4, 4))
    m[:, 3, 3] = 1
    m[:, :3, :3] = np.swapaxes(np.swapaxes(cam_R, 1, 2) @ FLIP, 1, 2)
    m[:, 3, :3] = -np.einsum("tba,tb->ta", cam_R, cam_t)
    w = Writer(project, "camera")
    w.add("matrix", m, "d")
    w.data = dict(version=1, frames=T, focal=f, width=int(model.W), height=int(model.H), fps=stand["fps"])
    w.save()
    plate = os.path.join(project, "plate")
    os.makedirs(plate, exist_ok=True)
    for t in range(T):
        cv2.imwrite(os.path.join(plate, "plate.%04d.jpg" % (t + 1)), cv2.imread(files[t]), [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.savez_compressed(os.path.join(project, "cut.npz"), bits=np.packbits(M.reshape(T, -1), axis=1), shape=np.array(M.shape))
