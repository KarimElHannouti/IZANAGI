"""Everything at once: the mesh of ActionMesh, how it moved, and all that the video says, in one solve. For animals on four legs.

    python tools/together.py --project FOLDER/izanagi_repaired --folder FOLDER       after match_footage.py; the rig in Maya: agent.py build

What it holds together:  how ActionMesh moved every joint (it is right about most of it, and nothing bends another way without a reason in the picture),
SuperAnimal (nose, ears, paws, hocks on every other frame; or your own marks, FOLDER/poses/marks.json), the outline of the cut-out, Depth Anything (what
is in front), TAPNext++ (points of the skin that are followed from frame to frame), and the paws that stand on the ground.
At the end it is measured against the motion that was there before, and only the better one stays."""
import argparse
import json
import os
import pickle
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
import dlls  # noqa: E402,F401  before torch
import numpy as np  # noqa: E402
import torch  # noqa: E402
import cv2  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
import body as bodies  # noqa: E402
import poses  # noqa: E402
from poses import number, say, soft, unit  # noqa: E402

LINES = (("hip", "knee", "hock", "paw"), ("front_shoulder", "front_elbow", "front_wrist", "front_paw"))


def slack(name):
    """How far a joint goes away from what ActionMesh saw, in degrees, as a matter of course: forward and back, sideways, about itself."""
    for words, d in ((("spine", "chest"), (3.5, 4., 2.5)), (("neck", "head"), (12., 14., 7.)), (("tail",), (24., 24., 6.)), (("scapula",), (8., 5., 5.)), (("hip", "shoulder"), (13., 6., 5.)),
                     (("elbow", "knee", "wrist", "hock"), (19., 3., 3.)), (("paw",), (14., 9., 9.))):
        if any(w in name for w in words):
            return (.1, .1, .1) if name.endswith("_end") else d
    return 5., 5., 5.


class Known(poses.Animal):
    """The body of ActionMesh, and the turns of its joints on every frame of the shot."""

    def __init__(self, project):
        rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
        mesh, r = poses_reader(project, "mesh"), poses_reader(project, "rig")
        V, K = np.array(mesh.array("points"), float).reshape(-1, 3), r["influences"]
        I, w = np.array(r.array("weight_joints")).reshape(-1, K), np.array(r.array("weights"), float).reshape(-1, K)
        W = np.zeros((len(V), len(rig.names)))
        np.add.at(W, (np.arange(len(V))[:, None], I), w)
        self.rig, self.turned, self.first = rig, np.repeat(np.eye(3)[None], len(rig.names), 0), np.asarray(rig.pos, float).copy()
        self.stretch = self.turned.copy()
        super().__init__(bodies.Body(rig.names, rig.parent, np.asarray(rig.pos, float), np.asarray(rig.left, float), W, V, np.array(mesh.array("faces")).reshape(-1, 3), kind="quadruped"))
        # the joints of ActionMesh, measured from this rest pose
        R = self.A @ np.asarray(rig.R, float) @ self.A.T @ np.swapaxes(self.turned, 1, 2)
        self.up = R[:, self.root, 1]  # where up is, for the hips: ActionMesh knows whether the animal stands or lies
        local = np.stack([R[:, j] if p < 0 else np.swapaxes(R[:, p], 1, 2) @ R[:, j] for j, p in enumerate(self.parent)], 1)
        self.seen = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_rotvec().reshape(len(R), -1, 3)
        self.seen[:, self.root] = 0
        self.whole_joints()
        self.slack = number(np.radians([slack(n) for n in self.names]))

    def whole_joints(self):
        """Where a leg of the mesh melts, in a blur or under the body, its joints fold further than any joint can. They stop where a joint stops."""
        for chain, most in ((LINES[0], (None, 125., 118., 120.)), (LINES[1], (None, 125., 138., 125.))):
            for S in "LR":
                q = [self.at[S + "_" + n] for n in chain]
                for i in (1, 2):
                    u, v = unit(self.pos[q[i]] - self.pos[q[i - 1]]), unit(self.pos[q[i + 1]] - self.pos[q[i]])
                    E = Rotation.from_rotvec(self.seen[:, q[i]])
                    w = E.apply(v)
                    fold, axis = np.degrees(np.arccos(np.clip(w @ u, -1, 1))), np.cross(u, w)
                    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
                    back = np.radians(np.minimum(most[i] - fold, 0))
                    self.seen[:, q[i]] = (Rotation.from_rotvec(axis * back[:, None]) * E).as_rotvec()

    def stand(self):
        before = self.V.copy(), self.pos.copy()
        super().stand()
        if self.pos is before[1] or np.allclose(self.pos, before[1]):
            return
        for j, n in enumerate(self.names):  # how its rest was turned: from the points that belong to this joint alone
            k = np.argsort(-self.W[:, j])[:400]
            a, b = before[0][k] - before[0][k].mean(0), self.V[k] - self.V[k].mean(0)
            u, _, v = np.linalg.svd(b.T @ a)
            q = (u * [1, 1, np.sign(np.linalg.det(u @ v))]) @ v
            if np.degrees(np.arccos(np.clip((np.trace(q) - 1) / 2, -1, 1))) > .5:
                self.turned[j] = q


    def grown(self, th, spot):
        """Keep these proportions: the mesh and its joints change, and the turns of the joints stay."""
        A = self.build(number(th)).numpy().astype(float)
        self.stretch = np.swapaxes(self.turned, 1, 2) @ A @ self.turned  # against the rest pose of the rig
        self.stretch = self.A.T @ self.stretch @ self.A
        pos, before = self.pT.numpy().astype(float), self.pos
        self.V = np.einsum("vj,jab,vb->va", self.W, A, self.V) + self.W @ (pos - np.einsum("jab,jb->ja", A, self.pos))
        self.pos, self.p0, self.pT = pos, number(pos), number(pos)
        self.size = float(np.ptp(self.V, 0).max())
        self.N = poses.normals(self.V, self.F)
        place = self.place + spot  # the marks stay where they were on the body
        self.place = np.einsum("mj,jab,mb->ma", self.hold, A, place) + self.hold @ (pos - np.einsum("jab,jb->ja", A, before))
        self.Vm = number(self.place)


    def at_rest(self):
        """The skin in the rest pose of the rig, with the proportions of now."""
        old, pos = self.first, np.asarray(self.rig.pos, float)
        return np.einsum("vj,jab,vjb->va", self.W, self.stretch, self.body.V[:, None] - old[None]) + self.W @ pos


def poses_reader(project, name):
    from izanagi.bundle import Reader
    return Reader(project, name)


def touching(low, trunk, stands, reach=6):
    """From when to when the lowest point of a frame touches the ground at least once: half a second in a run, and always while the animal lies. low: height of the lowest skin, trunk: height of
    chest and hips (frames, 2), stands: the same when the animal stands."""
    lies = gaussian_filter1d(((trunk - low[:, None]) < .6 * stands).all(1).astype(float), 1.5, mode="nearest") > .5
    r = np.where(lies, 1, reach)
    return [(max(0, t - k), min(len(low), t + k + 1)) for t, k in enumerate(r)], lies


class Ground(poses.Skin):
    """One ground for the whole shot. Paws that stand are on it, and in between something touches it every few frames: a paw of the run, the back of an animal that rolls. How it lies is not
    known before, it is measured from all of them: paws that stand in one place alone say little about a ground that the animal crossed for ten seconds. Leaps are left out by themselves."""

    def __init__(self, whole, much=2., every=20, reach=6):
        self.w, self.much, self.every, self.reach, self.tilt, self.high, self.touch = whole, much, every, reach, (0., 0.), 0., None
        a = whole.a
        self.low = {}
        for paw in poses.PAWS:
            own = a.W[:, [j for j, n in enumerate(a.names) if n.startswith(joint(paw))]].sum(1)
            own = own > min(.5, .5 * own.max()) if own.max() > .05 else np.linalg.norm(a.V - a.place[a.marks.index(paw)], axis=1) < .03 * a.size  # a paw that got no skin of its own
            self.low[paw] = float(a.V[own, 1].min() - a.place[a.marks.index(paw), 1]) if own.any() else 0.
        self.some = np.arange(0, len(a.V), max(1, len(a.V) // 1500))
        self.trunk = [a.at["chest"], a.root]
        self.stands = np.asarray(a.pos)[self.trunk, 1] - a.V[:, 1].min()

    def world(self, R, P):
        """Where the hung points of the skin are in the world."""
        q = torch.einsum("nkab,nkb->nka", R[self.t[:, None], self.top], self.x) + P[self.t[:, None], self.top]
        return (q * self.gw[..., None]).sum(1) + self.w.C_now[self.t]

    def find(self, R, P):
        """The lowest point of the skin in every stretch of half a second."""
        a, T, some = self.w.a, len(R), self.some
        self.hang(a, np.tile(some, T), np.repeat(np.arange(T), len(some)))
        X = self.world(R, P).reshape(T, len(some), 3).detach().numpy()
        X = X[..., 1] - X[..., 0] * self.tilt[0] - X[..., 2] * self.tilt[1]
        v, h = X.argmin(1), X.min(1)
        J = (P[:, self.trunk] + self.w.C_now[:, None]).detach().numpy()
        near, _ = touching(h, J[..., 1] - J[..., 0] * self.tilt[0] - J[..., 2] * self.tilt[1], self.stands, self.reach)
        t = np.unique([f + int(h[f:l].argmin()) for f, l in near])
        t = t[(t > 0) & (t < T - 1)]  # at the ends of the shot the next touch may be outside
        self.touch = len(t) or None
        if len(t):
            self.hang(a, some[v[t]], t)

    def __call__(self, it, R, P):
        w, a = self.w, self.w.a
        if it % self.every == 0:
            self.find(R, P)
        if len(w.still) + (self.touch or 0) < 3:
            return torch.zeros(())
        X, at, g = a.points(R, P) + w.C_now[:, None], [], []
        if w.still:
            at.append(torch.stack([X[f:l + 1, a.marks.index(p)].mean(0) + number([0, self.low[p], 0]) for p, f, l in w.still]))
            g.append(number([l - f + 1 for _, f, l in w.still]).sqrt())
        if self.touch:
            at.append(self.world(R, P))
            g.append(torch.ones(self.touch))
        at, g = torch.cat(at), torch.cat(g)
        with torch.no_grad():
            q = at / a.size
            c = (g[:, None] * q).sum(0) / g.sum()
            B, y, k = torch.stack([q[:, 0] - c[0], q[:, 2] - c[2], torch.ones(len(q))], 1), q[:, 1] - c[1], g.clone()
            for wide in (.2, .2, .1, .1, .05, .05, .03, .03, .03, .03):
                M = (B * k[:, None]).T @ B + torch.diag(number([.4, .4, 1e-6]))  # flat, unless they say otherwise
                s = torch.linalg.solve(M, (B * k[:, None]).T @ y)
                k = g / (1 + ((y - B @ s) / wide) ** 2)
            self.tilt = float(s[0]), float(s[1])
            goal = (B @ s + c[1]) * a.size
            far = (at[:, 1] - goal) / a.size
            much = g / (1 + (far / .06).clamp(min=0) ** 2)  # high above it: a leap, or a step up. Nothing goes below
            if self.touch:
                self.high = float(far[-self.touch:].abs().median())
        return self.much * (much * soft((at[:, 1] - goal) / (.02 * a.size), 2.)).sum()


class Cut(poses.Skin):
    """The whole cut-out, legs and paws too: its edge lies on the model, and nothing of the model lies outside of it."""

    def __init__(self, a, s, much=7., every=25, N=300):
        self.a, self.s, self.much, self.every, self.Rc, T = a, s, much, every, number(s.R), s.T
        r = np.random.default_rng(0)
        low = a.W[:, [j for j, n in enumerate(a.names) if any(w in n for w in ("elbow", "wrist", "knee", "hock", "paw"))]].sum(1) > .5
        loose = a.W[:, [j for j, n in enumerate(a.names) if n.startswith("tail") or "ear" in n]].sum(1) > .5
        pick = lambda k, n: r.choice(k, min(n, len(k)), replace=False)
        self.part = np.r_[pick(np.flatnonzero(~low & ~loose), 4000), pick(np.flatnonzero(low), 4500), pick(np.flatnonzero(loose), 1200)]
        self.few_ = np.r_[pick(np.flatnonzero(~low & ~loose), 350), pick(np.flatnonzero(low), 650)]
        hidden = np.array([bool(s.found.get(t, {}).get("hidden")) or not s.masks[t].any() for t in range(T)])
        h, w = s.H // 2, s.W // 2
        away, line, keep, span = np.zeros((T, h, w), np.float32), np.zeros((T, N, 2)), np.zeros((T, N)), np.ones(T)
        for t in np.flatnonzero(~hidden):
            m = (s.masks[t] > 0).astype(np.uint8)
            away[t] = cv2.distanceTransform(1 - cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST), cv2.DIST_L2, 5) * 2
            c = [q[:, 0] for q in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0] if len(q) > 40]
            if not c:
                hidden[t] = True
                continue
            c = np.concatenate(c).astype(float)
            line[t] = c[np.linspace(0, len(c) - 1, N).astype(int)]
            span[t] = np.hypot(*np.ptp(c, axis=0))
            # A leg or a tail is thin: a few points of the line, and yet all that shows where a paw is. They count three times.
            r_ = int(max(3, .055 * span[t]))
            fat = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
            near_ = cv2.dilate(fat, np.ones((2 * (r_ // 2) + 1,) * 2, np.uint8))
            i_ = line[t].astype(int)
            keep[t] = ((line[t] > 3) & (line[t] < [s.W - 4, s.H - 4])).all(1) * np.where(near_[i_[:, 1], i_[:, 0]] > 0, 1., 3.)
        self.away, self.line, self.keep, self.hidden = torch.tensor(away), number(line), number(keep / np.maximum(keep.sum(1, keepdims=True), N / 3)), hidden
        self.unit, self.on = number(span / 100), number(~hidden)
        self.out = poses.Skin()
        self.out.hang(a, np.tile(self.few_, T), np.repeat(np.arange(T), len(self.few_)))
        self.last = 0., 0.

    def __call__(self, it, R, P):
        a, s, T = self.a, self.s, self.s.T
        if it % self.every == 0:
            with torch.no_grad():
                Rn, Pn = R.numpy(), P.numpy()
            near = np.zeros((T, self.line.shape[1]), int)
            for t in np.flatnonzero(~self.hidden):
                q = a.cloud(Rn[t], Pn[t], self.part)[0] @ s.R[t].T
                near[t] = cKDTree(q[:, :2] / np.maximum(q[:, 2:], .05 * a.size) * s.f + s.half).query(self.line[t].numpy())[1]
            self.hang(a, self.part[near].ravel(), np.repeat(np.arange(T), near.shape[1]))
        d = (self.seen(s, R, P, self.Rc).reshape(T, -1, 2) - self.line) / self.unit[:, None, None]
        look = (torch.sqrt((d * d).sum(2) + 1e-4) * 1.)
        u = self.out.seen(s, R, P, self.Rc).reshape(T, -1, 2)
        g = torch.stack([u[..., 0] / (s.W - 1) * 2 - 1, u[..., 1] / (s.H - 1) * 2 - 1], -1)
        off = torch.nn.functional.grid_sample(self.away[:, None], g[:, None], align_corners=True, padding_mode="border")[:, 0, 0] * (g.abs() < 1).all(-1) / self.unit[:, None]
        self.last = float((look.detach() * self.keep).sum() / T), float((off.detach().mean(1) * self.on).sum() / T)
        return self.much * ((self.keep * soft(look / 1.2, 2.5)).sum() + 1.6 * (soft(off / 1.2, 2.5).mean(1) * self.on).sum())


def sides(a, shot, ks, G, p):
    """Left and right of the paws. SuperAnimal takes one for the other now and then, above all where legs cross in a run. ActionMesh knows whole legs, from
    hip to paw, and does not: its mesh on the place of the animal says which is which, unless SuperAnimal is much closer the other way round for a long time."""
    with torch.no_grad():
        X = a.points(*a.pose(number(G), number(p), number(a.seen[ks]))).numpy()
    q = np.einsum("tab,tvb->tva", shot.R[ks], X)
    u = q[..., :2] / np.maximum(q[..., 2:], .05 * a.size) * shot.f + shot.half
    told = {}
    for part, names in (("front", ("front_paw", "front_wrist", "front_elbow")), ("back", ("back_paw", "hock", "knee"))):
        cost = np.zeros((len(ks), 2))
        for i, t in enumerate(ks):
            m, size = shot.found[t], np.linalg.norm(np.ptp(np.nonzero(shot.masks[t]), 1))
            for n in names:
                l, r = m.get("left_" + n), m.get("right_" + n)
                if l is None or r is None:
                    continue
                # How the one leg lies to the other: in a turn, the whole animal can still stand some way off its place.
                model = u[i, a.marks.index("left_" + n)] - u[i, a.marks.index("right_" + n)]
                for way, seen in enumerate((np.subtract(l[:2], r[:2]), np.subtract(r[:2], l[:2]))):
                    far = .5 * np.linalg.norm(model - seen) / size
                    cost[i, way] += min(far, .25) * sum(v[2] if len(v) > 2 else 1. for v in (l, r)) * (1.5 if "paw" in n else 1.)
        best, back = cost[0] + [0, .03], np.zeros((len(ks), 2), int)
        for i in range(1, len(ks)):
            # The marks changed legs between two pictures? Then the paws must have jumped across. If each went on where it was, they did not.
            jump, m, was, size = 0., shot.found[ks[i]], shot.found[ks[i - 1]], np.linalg.norm(np.ptp(np.nonzero(shot.masks[ks[i]]), 1))
            for n in names:
                q = [np.array(x[:2]) if x is not None else None for x in (m.get("left_" + n), m.get("right_" + n), was.get("left_" + n), was.get("right_" + n))]
                if all(x is not None for x in q):
                    stay, cross = (np.linalg.norm(q[0] - q[k]) + np.linalg.norm(q[1] - q[5 - k]) for k in (2, 3))
                    jump += np.clip((cross - stay) / size, -.2, .2) / 3
            c = best[:, None] + np.array([[0, 1.], [1., 0]]) * max(.03, .12 + jump) + cost[i] + [0., .03]
            back[i], best = c.argmin(0), c.min(0)
        way = [int(best.argmin())]
        for i in range(len(ks) - 1, 0, -1):
            way.append(int(back[i, way[-1]]))
        told[part] = [ks[i] for i, w in enumerate(way[::-1]) if w]
        for t in told[part]:
            m = shot.found[t]
            for n in names:
                l, r = m.pop("left_" + n, None), m.pop("right_" + n, None)
                m.update({k: v for k, v in (("left_" + n, r), ("right_" + n, l)) if v is not None})
            swap = {"left_%s_paw" % part: "right_%s_paw" % part, "right_%s_paw" % part: "left_%s_paw" % part}
            if "stands" in m:
                m["stands"] = [swap.get(x, x) for x in m["stands"]]
    return told


def names(a, shot, ks, G, p):
    """SuperAnimal calls the knee "hock" and the elbow "wrist" now and then, often for a whole second: on a paler leg, in front of the other one. Every pull goes the wrong way then, the leg gets
    straight and stands on its toes. The leg of ActionMesh, on the place of the animal, says which joint such a mark is on: the mark gets that name, and what had it before goes."""
    with torch.no_grad():
        X = a.points(*a.pose(number(G), number(p), number(a.seen[ks]))).numpy()
    q = np.einsum("tab,tvb->tva", shot.R[ks], X)
    u, told = q[..., :2] / np.maximum(q[..., 2:], .05 * a.size) * shot.f + shot.half, {}
    for i, t in enumerate(ks):
        m, size = shot.found[t], np.linalg.norm(np.ptp(np.nonzero(shot.masks[t]), 1))
        for side in ("left_", "right_"):
            for low, high in (("hock", "knee"), ("front_wrist", "front_elbow")):
                v = m.get(side + low)
                if v is None:
                    continue
                own, other = (np.linalg.norm(u[i, a.marks.index(side + n)] - v[:2]) / size for n in (low, high))
                if own > .05 and other < .5 * own:
                    m[side + high] = m.pop(side + low)
                    told.setdefault(high, []).append(int(t))
    return told


def trust(shot, ks, off):
    """On an animal that rolls on its back, or lies behind its own legs, SuperAnimal guesses. Where all of its marks together do not fit the body in any pose near the one of
    ActionMesh, they count less. off (keys, marks): how far they stay apart, in pixels."""
    size = np.array([np.linalg.norm(np.ptp(np.nonzero(shot.masks[t]), 1)) for t in ks])
    far = np.nanmedian(off / size[:, None], axis=1)
    out = []
    for t, d in zip(ks, far):
        much = 1 / (1 + (max(d - .02, 0) / .03) ** 2)
        if much < .5:
            out.append(int(t))
        for k, v in shot.found[t].items():
            if k in poses.MARKS:
                v[2:] = [(v[2] if len(v) > 2 else 1.) * much]
        if much < .3:
            shot.found[t].pop("stands", None)
    return out


def overlap(rig, V, W, F, z, masks, every=5):
    """How much of the cut-out and the model lie on each other, 0 to 1. A crash of the animal into the edge of the picture counts like everything else."""
    pos, out, (h, w), f = np.asarray(rig.pos, float), [], masks.shape[1:], float(z["f"])
    for t in range(0, len(z["R"]), every):
        X = np.einsum("vab,vb->va", np.tensordot(W, z["R"][t], 1), V) + W @ (z["P"][t] - np.einsum("jab,jb->ja", z["R"][t], pos))
        q = X @ z["cam_R"][t].T + z["cam_t"][t]
        u, im = (q[:, :2] / np.maximum(q[:, 2:], 1e-6) * f + [w / 2, h / 2]) / 2, np.zeros((h // 2, w // 2), np.uint8)
        for c in np.round(u[F] * 8).clip(-1e6, 1e6).astype(np.int32):
            cv2.fillConvexPoly(im, c, 1, cv2.LINE_8, 3)
        m = cv2.resize((masks[t] > 0).astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
        if m.any():
            out.append((im & m).sum() / (im | m).sum())
    return float(np.mean(out))


def stretched(names, P):
    """How straight every leg is, from the hip to the paw: 1 is a line."""
    out = {}
    for line in LINES:
        for S, side in (("L_", "left "), ("R_", "right ")):
            q = [names.index(S + n) for n in line]
            bones = sum(np.linalg.norm(P[:, b] - P[:, a], axis=1) for a, b in zip(q, q[1:]))
            out[side + ("back" if line[0] == "hip" else "front")] = np.linalg.norm(P[:, q[3]] - P[:, q[0]], axis=1) / bones
    return out


def joint(paw):
    return {"left": "L", "right": "R"}[paw.split("_")[0]] + ("_front_paw" if "front" in paw else "_paw")


def written(project, a, shot, x, still, tilt=(0., 0.)):
    """The motion as match_footage.py leaves it: the space of the rig, the ground at 0, the animal on the first frame where the rig stands."""
    old, rig = np.load(os.path.join(project, "match.npz")), a.rig
    names, R, P, C = a.names, x["R"].astype(float), (x["P"] + x["C"][:, None]).astype(float), x["C"].astype(float)
    n = np.array([-tilt[0], 1., -tilt[1]])  # the ground goes level
    n /= np.linalg.norm(n)
    v, c = np.cross(n, [0, 1., 0]), n[1]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    B = np.eye(3) + K + K @ K / (1 + c)
    d = B @ (P[0, a.at["chest"]] - P[0, a.root])
    y = -np.arctan2(d[0], d[2])
    B = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ B
    Rn, Pn, Cn = B @ R @ a.turned @ a.A, P @ B.T, C @ B.T
    # the lowest skin of the paws that stand is at zero
    low, lows = [], []
    for paw, f, l in still:
        own = a.W[:, [j for j, q in enumerate(names) if q.startswith(joint(paw))]].sum(1)
        k = np.flatnonzero(own >= min(.5, .5 * own.max()))
        for t in range(f, l + 1, 2):
            low.append((a.cloud(x["R"][t], P[t], k)[0] @ B.T)[:, 1].min())
        lows.append((np.arange(f, l + 1, 2), low[-len(range(f, l + 1, 2)):]))
    # Something touches the ground nearly always: paws that stand, one paw of a run every few frames, the back of an animal that rolls. What is left of their heights is an error of the size
    # or of the way of the camera: camera and animal carry it together, slowly, and the picture stays the same. Else the animal would float above the ground of the scene, and every foot that
    # stands would be pulled away from its leg.
    T, some = len(P), np.arange(0, len(a.V), max(1, len(a.V) // 6000))
    lowest = np.array([(a.cloud(x["R"][t], P[t], some)[0] @ B.T)[:, 1].min() for t in range(T)])
    trunk = [a.at["chest"], a.root]
    near, lies = touching(lowest, (P[:, trunk] @ B.T)[..., 1], np.asarray(a.pos)[trunk, 1] - a.V[:, 1].min())
    rise = gaussian_filter1d(np.array([lowest[f:l].min() for f, l in near]), 4., mode="nearest")
    if lows:
        t, y = np.concatenate([q[0] for q in lows]), np.concatenate([q[1] for q in lows])
        near = np.exp(-.5 * ((np.arange(T)[:, None] - t[None]) / 5.) ** 2)
        sure = np.clip(near.max(1), 0, 1)
        rise = gaussian_filter1d(sure * (near * y).sum(1) / np.maximum(near.sum(1), 1e-9) + (1 - sure) * rise, 3., mode="nearest")
        low = list(y - rise[t])
    else:
        low = list(lowest - rise)
    Pn, Cn = Pn - rise[:, None, None] * [0, 1., 0], Cn - rise[:, None] * [0, 1., 0]
    home = np.asarray(a.rig.pos, float)[a.root]
    shift = np.array([home[0] - Pn[0, a.root, 0], -float(np.median(low)) if lows else -float(np.percentile(low, 10)), home[2] - Pn[0, a.root, 2]])
    Pn, Cn = Pn + shift, Cn + shift
    cam_R = shot.R @ B.T
    contacts = np.array([(f, l, a.at[joint(p)]) for p, f, l in still], int).reshape(-1, 3)
    return dict(R=Rn, P=Pn, cam_R=cam_R, cam_t=-np.einsum("tab,tb->ta", cam_R, Cn), f=old["f"], size=old["size"], contacts=contacts, placed=1)  # placed: the feet are where the video has them, a hoof is not moved to where a rule wants it


def reshaped(project, a):
    """The proportions that the video shows, in the project: a file of its own with the new animation, the joints, and the mesh for Maya."""
    from izanagi.solver.__main__ import _load, _write_mesh
    from izanagi.solver.glb import load_animated_glb
    info, rig, A = json.load(open(os.path.join(project, "mesh.json"), encoding="utf-8")), a.rig, a.stretch
    back_, first = info.get("backwards", False), info.get("first", 0)
    seam = _load(info["source"], info.get("clip"), 0, back_, 0)[3]
    raw, L = load_animated_glb(info["source"], info.get("clip"), 0), np.eye(3) if info.get("level") is None else np.asarray(info["level"], float)
    scale, offset, parent, old = info["scale"], np.array(info["offset"]), list(rig.parent), np.asarray(rig.pos, float)
    W, J = np.asarray(rig.weights, float)[seam], len(parent)
    V = (raw.rest.astype(float) @ L.T + offset) * scale
    pos, P = old.copy(), np.asarray(rig.P, float).copy()
    for j in a.order:
        q = parent[j]
        if q >= 0:
            step = A[q] @ (old[j] - old[q])
            pos[j], P[:, j] = pos[q] + step, P[:, q] + rig.R[:, q] @ step
    B = A - np.eye(3)
    local = np.einsum("vj,jab,vjb->vja", W, B, V[:, None] - old[None])  # what every joint adds to a point, in its own space
    T, out = raw.num_frames, np.zeros((raw.num_frames, len(V), 3), np.float32)
    for t in range(T):
        k = min(max((T - 1 - t if back_ else t) - first, 0), len(rig.R) - 1)
        out[t] = raw.frames([t])[0] @ L.T + (np.einsum("jab,vjb->va", rig.R[k], local) + W @ (P[k] - rig.P[k])) / scale
    rest = raw.rest @ L.T + (local.sum(1) + W @ (pos - old)) / scale
    path = os.path.join(project, "proportions_new.npz")
    more = dict(uv=raw.uv) if raw.uv is not None else {}
    if raw.image:
        more.update(image=np.frombuffer(raw.image[1], np.uint8), kind=np.array(raw.image[0]))
    np.savez(path, rest=rest.astype(np.float32), faces=raw.faces, fps=raw.fps, frames=out, **more)
    os.replace(path, os.path.join(project, "proportions.npz"))
    path = os.path.join(project, "proportions.npz")
    low = np.array([0, -rest[:, 1].min() - offset[1], 0])  # it stands on zero as before
    again = _load(path, None, 0, back_, 0)[1]
    far, near = cKDTree(rest).query(again, k=3)
    w = 1 / np.maximum(far, 1e-9) ** 2
    rig.weights = np.einsum("nk,nkj->nj", w / w.sum(1, keepdims=True), W[near])
    rig.pos, rig.P = pos + low * scale, P + low * scale
    rig.root = rig.P[:, a.root].copy()
    with open(os.path.join(project, "solved.pkl"), "wb") as f:
        pickle.dump(rig, f)
    _write_mesh(project, load_animated_glb(path), scale, offset + low, dict(source=os.path.abspath(path), clip=None, first=first, backwards=back_, still=info.get("still", 0), last=info.get("last")))
    s = json.load(open(os.path.join(project, "skeleton.json"), encoding="utf-8"))
    for g in s["joints"]:
        if g["name"] in a.at:
            was = np.array(g["position"])
            g["position"] = rig.pos[a.at[g["name"]]].tolist()
            if g["name"] in s.get("auto", {}):  # what the lessons and the person changed stays the same change
                s["auto"][g["name"]] = (np.array(s["auto"][g["name"]]) + g["position"] - was).tolist()
    json.dump(s, open(os.path.join(project, "skeleton.json"), "w", encoding="utf-8"), indent=1)


def solve(project, folder, rounds=500, tracks=True, depth=True, marks=None, every=2, build=.2):
    import models
    start, shot = time.time(), poses.Shot(folder)
    os.makedirs(os.path.join(folder, "poses"), exist_ok=True)
    path = marks or os.path.join(folder, "poses", "marks.json")
    if not os.path.isfile(path):
        found, doubt, _ = poses.first(shot, os.path.join(folder, "poses"), every)
        with open(path, "w", encoding="utf-8") as f:
            f.write("{\n" + ",\n".join('"%d": %s' % (t, json.dumps(m)) for t, m in sorted(found.items())) + "\n}\n")
        say("SuperAnimal: %d frames marked, unsure on %d" % (len(found), len(doubt)))
    shot.found = poses.read_marks(path, shot.T)
    shot.camera()
    a = Known(project)
    T = len(a.seen)
    if T > shot.T:
        raise SystemExit("The rig has %d frames and the shot only %d" % (T, shot.T))
    if T < shot.T:
        shot.T, shot.files, shot.masks, shot.found = T, shot.files[:T], shot.masks[:T], {t: m for t, m in shot.found.items() if t < T}
        shot.R, shot.t, shot.C = shot.R[:T], shot.t[:T], shot.C[:T]
    was = np.load(os.path.join(project, "match.npz"))
    # the horizon that match_footage.py found
    up_ = shot.R[0].T @ was["cam_R"][0] @ [0, 1., 0]
    v, c = np.cross(up_, [0, 1., 0]), up_[1]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    S = np.eye(3) + K + K @ K / (1 + c)
    shot.R, shot.C = shot.R @ S.T, shot.C @ S.T
    outline = shot.R.transpose(0, 2, 1) @ was["cam_R"] @ was["R"][:, a.root] @ a.A.T  # how match_footage.py has the hips, in this world
    ks, L, G, p, w, e = poses.keys(a, shot, base=a.seen, up=a.up, start=outline)
    way, b = poses.follow(shot, ks, L, G, p), np.arange(len(ks))
    joints_ = {}
    for again in range(0 if marks else 3):  # a wrong mark pulls the whole leg along: with some of them right, more come to light
        told = {} if again else sides(a, shot, ks, G[b, way], p[b, way])
        for part, at in told.items():
            if at:
                say("Left and right of the %s legs: ActionMesh against SuperAnimal on %d of %d frames: %s" % (part, len(at), len(ks), ", ".join(map(str, at))))
        wrong = names(a, shot, ks, G[b, way], p[b, way])
        for joint_, at in wrong.items():
            joints_.setdefault(joint_, []).extend(at)
        if not wrong and not any(told.values()):
            break
        ks, L, G, p, w, e = poses.keys(a, shot, base=a.seen, up=a.up, start=outline)
        way, b = poses.follow(shot, ks, L, G, p), np.arange(len(ks))
    for joint_, at in joints_.items():
        say("SuperAnimal took the %s for the %s %d times, corrected: %s" % (joint_.split("_")[-1], dict(knee="hock", front_elbow="wrist")[joint_], len(at), ", ".join(map(str, sorted(set(at))))))
    given = poses.table(a, shot, ks)[1] > 0
    say("%d keys: SuperAnimal and ActionMesh lie %.1f px apart, %.0f s" % (len(ks), np.where(given, e[b, way], 0).sum() / given.sum(), time.time() - start))
    if not marks:
        doubted = trust(shot, ks, np.where(given, e[b, way], np.nan))
        if doubted:
            say("SuperAnimal and ActionMesh do not agree at all on %d frames (%s): SuperAnimal has little say there" % (len(doubted), ", ".join(map(str, doubted))))
    whole = poses.Whole(a, shot, ks, G[b, way], p[b, way], w[b, way] - a.seen[ks], base=a.seen, up=a.up)
    ground = Ground(whole)
    x = whole.solve(rounds, [ground, poses.Outline(a, shot, much=14.), Cut(a, shot)], build=build, give=True)
    say("One motion: marks %.1f px off, %.0f s" % (whole.px, time.time() - start))
    if build:
        say("ActionMesh guessed how the animal is built from one picture. All of the video says, against that: " + ", ".join("%s %.2f" % (n, np.exp(v)) for n, v in zip(a.BUILD, whole.th)))
        if np.abs(whole.th).max() > .03:
            a.grown(whole.th, whole.spot)
            ground.__init__(whole)
        else:
            build = 0
    more = [ground, poses.Outline(a, shot, much=14.), Cut(a, shot)]
    if depth:
        import relief
        net = relief.load(os.path.join(folder, "frames", "f_%04d.png"), shot.masks, folder, say)
        if net is not None:
            more.append(poses.Deep(a, shot, net))
    if tracks:
        weights = models.path("track")
        if not weights or not os.path.isfile(weights):
            raise SystemExit("TAPNext++ is not here: python tools/models.py track. Or, if it has to be: --no-tracks")
        more.append(poses.Tracks(a, shot, weights, x["R"], x["P"], apart=6))
    x = whole.solve(rounds, more, .012, x, give=True)
    for m in more:
        if isinstance(m, poses.Outline):
            say("Outline: %.1f px off, on %d of %d frames" % (m.last, m.used, shot.T))
        elif isinstance(m, Cut):
            say("Cut-out: its edge is %.1f%% of the animal away from the model, and the model %.1f%% outside" % m.last)
        elif isinstance(m, poses.Tracks):
            say("Followed points: skin %.1f px off, marks %.1f px" % m.last)
        elif isinstance(m, poses.Deep):
            m.find(number(x["R"]), number(x["P"]))
            say("Depth: goes together with the motion on %.0f%% of the frames; %s" % (100 * m.sure, "the wrong part in front on %d" % m.wrong if m.want is not None else "not sure enough here, it was not asked"))
    say("The ground is tilted by %.1f and %.1f degrees against the first guess, measured from %d paws that stand and %d touches in between, which are %.1f%% of the body away from it; paws that stand move %.1f%%; %.0f s" % (*np.degrees(ground.tilt), len(whole.still), ground.touch or 0, 100 * ground.high, 100 * whole.slide, time.time() - start))
    return a, shot, x, whole.still, ground.tilt, bool(build)


def missing(without=()):
    """What this step needs and what is not here: [(name, what it is, how to get it)]."""
    import models
    what = dict(animal="SuperAnimal, which sees the nose, the paws and the joints", depth="Depth Anything V2, which sees what is in front", track="TAPNext++, which follows points of the skin")
    return [(k, v) for k, v in what.items() if k not in without and not models.path(k)]


def stop_without(without=()):
    gone = missing(without)
    if gone:
        raise SystemExit("STOPPED, because IZANAGI is not complete here. Missing: %s.\nGet it: press \"Get IZANAGI ready\" in the window, or python tools/models.py %s.\nTo go on with a weaker result, say so: --without %s" % (
            "; ".join(v for _, v in gone), " ".join(k for k, _ in gone), ",".join(k for k, _ in gone)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--folder", required=True, help="with frames, masks.npy and cam.npz")
    ap.add_argument("--marks", help="marks that somebody looked at; else SuperAnimal sets them")
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--without", default="", help="track,depth: go on although it is not installed")
    ap.add_argument("--inside", action="store_true", help="called by match_footage.py, which is followed by the solver anyway")
    args = ap.parse_args()
    without = [w for w in args.without.split(",") if w]
    if args.marks and "animal" not in without:
        without.append("animal")
    stop_without(without)
    torch.set_num_threads(max(2, min(8, os.cpu_count() or 2)))
    m = os.path.join(args.project, "match.npz")
    old = dict(np.load(m))
    a, shot, x, still, tilt, other = solve(args.project, args.folder, args.rounds, "track" not in without, "depth" not in without, args.marks, args.every)
    rig, names = pickle.load(open(os.path.join(args.project, "solved.pkl"), "rb")), a.names
    before = overlap(rig, a.body.V, a.W, a.F, old, shot.masks)
    if other:
        kept = {f: open(os.path.join(args.project, f), "rb").read() for f in ("mesh.json", "mesh.bin", "solved.pkl", "skeleton.json")}
        reshaped(args.project, a)
    new = written(args.project, a, shot, x, still, tilt)
    after = overlap(a.rig, a.at_rest(), a.W, a.F, new, shot.masks)
    was, now, meta = stretched(names, old["P"]), stretched(names, new["P"]), stretched(names, np.asarray(rig.P))
    say("Overlap with the cut-out: %.1f%% now, %.1f%% with the outline alone" % (100 * after, 100 * before))
    say("How straight the legs are (1 is a line), ActionMesh / outline alone / now: " + ", ".join("%s %.2f / %.2f / %.2f" % (n, np.median(meta[n]), np.median(was[n]), np.median(now[n])) for n in now))
    if after < before - .03:
        say("WARNING: together it covers the animal worse than the outline alone. Not taken. Look at the marks, FOLDER/poses/marks.json, and try again with --marks")
        if other:
            for f, data in kept.items():
                open(os.path.join(args.project, f), "wb").write(data)
        sys.exit(3)
    for f in ("match.npz.before", "match.npz.raw"):
        if os.path.isfile(os.path.join(args.project, f)):
            os.remove(os.path.join(args.project, f))
    shutil.copyfile(m, m + ".outline")
    np.savez(m, **new)
    import pins
    pins.camera(args.project, new)
    if not args.inside:
        bodies._solver("match", "--project", args.project)
    say("TOGETHER: ActionMesh, SuperAnimal, the outline%s%s and the ground agree on one motion" % ("" if "depth" in without else ", the depth", "" if "track" in without else ", TAPNext++"))


if __name__ == "__main__":
    main()
