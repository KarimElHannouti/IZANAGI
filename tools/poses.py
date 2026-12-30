"""Key poses: for a shot that ActionMesh cannot read. It is long, the animal turns all the way round, it is a blur, or somebody
walks in front of it. You need a clean body (tools/turntable.py, or one from the shelf) and somebody with eyes, a person or an AI agent,
who says on some frames where the nose, the ears and the paws are. The rest is worked out: how the body is turned on every key, one
motion through all of them, held by TAPNext++, by the outline and by the paws that stand. Animals on four legs.

    python tools/footage.py cut SHOT.mp4 FOLDER                  # frames, cut-out and camera, as always
    python tools/poses.py first FOLDER --every 4                 # SuperAnimal sets the first marks by itself: FOLDER/poses/marks.json
    python tools/poses.py look FOLDER --frames 0:193:4           # FOLDER/poses/look_*.jpg: the frames large, the marks on them, and the pixels
    #   LOOK at every mark, and correct FOLDER/poses/marks.json (see MARKS below). Without SuperAnimal: write all of it yourself
    python tools/poses.py solve FOLDER --body dog.body.npz       # FOLDER/izanagi_poses: a project like every other one
    #   LOOK at FOLDER/poses/check_*.jpg. A key that is wrong: correct its marks, and solve again.

marks.json: {"0": {"nose": [512, 233], "left_ear": [540, 190], "left_front_paw": [498, 377, 0.5], "stands": ["left_front_paw"]}, "4": {...}}
Pixels of the pictures in FOLDER/frames. A third number is how sure you are, 0 to 1. Left and right are those of the animal.
"stands": the paws that carry weight there. "hidden": true: the cut-out says nothing on this frame (somebody is in front)."""
import argparse
import glob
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
import cv2  # noqa: E402
import pictures  # noqa: F401, E402  (folders with accents)
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation, Slerp  # noqa: E402
import body as bodies  # noqa: E402

# What can be marked, and how much a mark says: a paw is a point, an elbow is a guess under the fur.
MARKS = dict(nose=1.2, left_eye=1., right_eye=1., left_ear=.9, right_ear=.9, tail_base=.9, tail_tip=.45,
             left_front_paw=2., right_front_paw=2., left_back_paw=1.8, right_back_paw=1.8,
             left_front_elbow=.8, right_front_elbow=.8, left_front_wrist=.8, right_front_wrist=.8,
             left_knee=.4, right_knee=.4, left_hock=1.1, right_hock=1.1)
BENDS = dict(front_elbow=("_front_elbow", "_front_shoulder", 1.), front_wrist=("_front_wrist", "_front_elbow", .85), knee=("_knee", "_hip", 1.), hock=("_hock", "_knee", .8))
GIVES = dict(nose=.012, eye=.012, front_paw=.03, back_paw=.03, ear=.03, tail_base=.025, tail_tip=.03, front_elbow=.03, front_wrist=.025, knee=.05, hock=.02)  # in sizes of the body
AHEAD = .6  # how firmly an animal that walks points where it goes
SOLE = 1.5  # how firmly a paw that carries lies on its sole
PAWS = ["left_front_paw", "right_front_paw", "left_back_paw", "right_back_paw"]
number = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
soft = lambda e, c: (torch.sqrt(1 + (e / c) ** 2) - 1) * c * c  # square close by, straight far away: one wrong mark does not pull everything


def say(*a):
    print(*a, flush=True)


def turn(w):
    """Rotation vectors to matrices."""
    a = torch.sqrt((w * w).sum(-1, keepdim=True) + 1e-12)
    k, z = w / a, torch.zeros_like(w[..., 0])
    K = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
    return torch.eye(3) + torch.sin(a)[..., None] * K + (1 - torch.cos(a))[..., None] * (K @ K)


# ------------------------------------------------------------------ the animal

def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def room(name):
    """How far a joint turns away from the standing pose, in degrees, as a matter of course."""
    for words, d in ((("spine", "chest"), 8.), (("neck", "head"), 16.), (("tail",), 12.), (("scapula",), 14.), (("front",), 34.), (("hip", "knee", "hock", "paw"), 30.)):
        if any(w in name for w in words):
            return .1 if name.endswith("_end") else d
    return 8.


class Animal:
    """The clean body, standing: its left is +x, its nose +z. Turns of the joints are measured from there."""

    def __init__(self, b):
        side = b.left / np.linalg.norm(b.left)
        up = np.array([0, 1., 0]) - side[1] * side
        up /= np.linalg.norm(up)
        self.A = A = np.stack([side, up, np.cross(side, up)])
        self.body, self.names, self.parent = b, list(b.names), list(b.parent)
        self.V, self.pos, self.F, self.W = b.V @ A.T, b.pos @ A.T, b.F, b.weights
        self.at = {n: i for i, n in enumerate(self.names)}
        self.root = self.parent.index(-1)
        self.stand()
        self.order, todo = [], [self.root]
        while todo:
            j = todo.pop(0)
            self.order.append(j)
            todo += [c for c, p in enumerate(self.parent) if p == j]
        self.size = float(np.ptp(self.V, 0).max())
        room_ = np.radians([room(n) for n in self.names])[:, None] * np.ones(3)
        for j, n in enumerate(self.names):
            if any(w in n for w in ("elbow", "wrist", "knee", "hock")) or n.endswith("paw"):
                room_[j] *= [2.2 if n.endswith("front_wrist") else 1.4 if "front" in n else 1, .2, .2]  # a hinge, and a lifted front paw folds far
            elif "hip" in n or "shoulder" in n:
                room_[j] *= [1.1, .6, .55]
            elif n.startswith(("spine", "chest")):
                room_[j] *= [1.5, 1.2, .7]
            elif n.startswith("tail"):
                room_[j] *= [1.3, 1.3, .5]
        self.room = number(room_)
        self.p0 = self.pT = number(self.pos)  # the second one moves when the animal gets other proportions: see build()
        self.N = normals(self.V, self.F)
        k = np.arange(len(self.V))
        self.few = k if len(k) <= 24000 else np.sort(np.random.default_rng(0).choice(k, 24000, replace=False))  # enough to know the outline
        self.spots()
        self.soles()

    def soles(self):
        """{joint: which way is up for a paw that lies flat}, seen from the rest pose: the widest side that the paw has below. Only where that
        is plain to see. A paw that hangs in the model, or a small hoof, does not tell."""
        from scipy.spatial import ConvexHull
        self.sole = {}
        for n in ("L_front_paw", "R_front_paw", "L_paw", "R_paw"):
            k = np.flatnonzero(self.W[:, [self.at[m] for m in (n, n + "_end") if m in self.at]].sum(1) > .5) if n in self.at else ()
            if len(k) < 40:
                continue
            hull = ConvexHull(self.V[k], qhull_options="QJ")
            N, x = hull.equations[:, :3], self.V[k][hull.simplices]
            area = .5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
            near = N @ N.T > np.cos(np.radians(12))
            i = np.where(N[:, 1] < 0, near @ area, 0).argmax()
            if N[i, 1] < -np.cos(np.radians(35)) and near[i] @ area > .08 * area.sum():
                self.sole[self.at[n]] = number(-unit((N * (area * near[i])[:, None]).sum(0)))

    def stand(self):
        """Some bodies were made in the middle of a step, one foot in the air. The turns of the joints are measured from here, and a foot
        that hangs is a bad place to measure from: that leg stands like the one next to it."""
        at, size = self.at, float(np.ptp(self.V, 0).max())
        for chain in (("front_shoulder", "front_elbow", "front_wrist", "front_paw", "front_paw_end"), ("hip", "knee", "hock", "paw", "paw_end")):
            if not all(S + "_" + c in at for S in "LR" for c in chain):
                continue
            legs = {S: [at[S + "_" + c] for c in chain] for S in "LR"}
            up = self.pos[legs["L"][3]][1] - self.pos[legs["R"][3]][1]
            if abs(up) < .035 * size:
                continue
            leg, other = (legs["L"], legs["R"]) if up > 0 else (legs["R"], legs["L"])
            pos, Q, p = self.pos.copy(), np.repeat(np.eye(3)[None], len(self.names), 0), self.pos.copy()
            for i, j in zip(leg, leg[1:]):
                k = leg.index(i)
                old, new = pos[j] - pos[i], (pos[other[k + 1]] - pos[other[k]]) * [-1, 1, 1]
                old, new = old / max(np.linalg.norm(old), 1e-9), new / max(np.linalg.norm(new), 1e-9)
                v, c = np.cross(old, new), float(old @ new)
                K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
                Q[i] = np.eye(3) + K + K @ K / max(1 + c, 1e-6)
                p[j] = p[i] + Q[i] @ (pos[j] - pos[i])
            Q[leg[-1]] = Q[leg[-2]]
            self.V = np.einsum("vj,jab,vb->va", self.W, Q, self.V) + self.W @ (p - np.einsum("jab,jb->ja", Q, pos))
            self.pos = p

    def spots(self):
        """The point of the skin (or of the bone, where there is only fur) that every mark means."""
        V, W, at, n = self.V, self.W, self.at, self.names
        on = lambda *w: W[:, [j for j, x in enumerate(n) if any(y == x or y == x[:-4] and x.endswith("_end") for y in w)]].sum(1)
        most = lambda g, share: np.flatnonzero(g > min(share, .7 * g.max()))  # the weights of some bodies are softer than those of others
        head, spots = most(on("head"), .8), {}
        spots["nose"] = head[V[head, 2].argmax()]
        middle = np.median(V[head, 0])
        # An ear is a joint of its own on many rigs: then none of its skin belongs to the head. It is its highest point, and it goes with
        # the head: an ear that flaps says nothing about where the head is.
        by_head = most(on("head"), .5)
        for s, sign in (("left", 1), ("right", -1)):
            own = [j for j, x in enumerate(n) if x.startswith(("L_ear", "R_ear")[s == "right"])]
            k = np.flatnonzero(W[:, own].sum(1) > .5) if own else np.zeros(0, int)
            k = k if len(k) > 5 else by_head
            k = k[(V[k, 0] - middle) * sign > .012 * self.size]
            spots[s + "_ear"] = k[V[k, 1].argmax()]
            # the eye: on the side of the head, a third of the way from the nose to the ear tip, just under the brow
            goal = V[spots["nose"]] + .42 * (V[spots[s + "_ear"]] - V[spots["nose"]])
            k = head[(V[head, 0] - middle) * sign > 0]
            spots[s + "_eye"] = k[np.argmin(np.abs(V[k, 2] - goal[2]) + np.abs(V[k, 1] - goal[1]) - .5 * np.abs(V[k, 0] - middle))]
        tail = [x for x in n if x.startswith("tail")]
        if tail:
            q = self.pos[at[tail[0]]]  # the top of its root, right above its first joint, however high the tail is carried
            k = np.flatnonzero((np.abs(V[:, 2] - q[2]) < .02 * self.size) & (np.abs(V[:, 0] - q[0]) < .03 * self.size) & (V[:, 1] > q[1]))
            k = k if len(k) else np.argsort(np.linalg.norm(V - q, axis=1))[:40]
            spots["tail_base"] = k[V[k, 1].argmax()]
            k = most(W[:, [at[x] for x in tail[-3:]]].sum(1), .5)
            k = k if len(k) else np.argsort(np.linalg.norm(V - self.pos[at[tail[-1]]], axis=1))[:40]
            spots["tail_tip"] = k[(V[k] @ (self.pos[at[tail[-1]]] - self.pos[at[tail[-2]]])).argmax()] if len(tail) > 1 else spots["tail_base"]
        else:  # a bear: the end of its back
            k = np.flatnonzero(np.abs(V[:, 0] - middle) < .04 * self.size)
            spots["tail_base"] = spots["tail_tip"] = k[(.6 * V[k, 1] - V[k, 2]).argmax()]
        low = .013 * self.size
        for s, S in (("left", "L"), ("right", "R")):
            for mark, joint in (("_front_paw", "_front_paw"), ("_back_paw", "_paw")):
                k = most(on(S + joint), .5)
                if S + joint + "_end" in at:  # the end of the toes, also when the animal stands with this foot in the air
                    way = self.pos[at[S + joint + "_end"]] - self.pos[at[S + joint]]
                    spots[s + mark] = k[((V[k] - self.pos[at[S + joint]]) @ (way / max(np.linalg.norm(way), 1e-9))).argmax()]
                else:
                    spots[s + mark] = k[(V[k, 2] - .6 * np.abs(V[k, 1] - V[k, 1].min() - low)).argmax()]
        self.marks = list(MARKS)
        at_, by = np.zeros((len(self.marks), 3)), np.zeros((len(self.marks), len(n)))
        for i, m in enumerate(self.marks):
            if m in spots:
                at_[i], by[i] = V[spots[m]], W[spots[m]]
                if m.endswith(("ear", "eye")) or m == "nose":
                    by[i] = np.eye(len(n))[at["head"]]
                elif m == "tail_base":
                    by[i] = np.eye(len(n))[self.parent[at[tail[0]]] if tail else self.root]
            else:  # the middle of a joint: that is where a person points, and where SuperAnimal sees it, a little above the wrist and the hock
                S, (joint, up, share) = "L" if m.startswith("left") else "R", BENDS[m.split("_", 1)[1]]
                j, q = at[S + joint], at[S + up]
                at_[i], by[i, q if share < 1 else j] = self.pos[q] + share * (self.pos[j] - self.pos[q]), 1.
        self.place, self.hold = at_, by
        self.Vm, self.Wm = number(at_), number(by)

    def pose(self, G, p, w):
        """G (T, 3, 3): how the hips are turned. p (T, 3): where they are. w (T, J, 3): the turns of the joints."""
        E, R, P = turn(w), [None] * len(self.names), [None] * len(self.names)
        for j in self.order:
            q = self.parent[j]
            if q < 0:
                R[j], P[j] = G, p
            else:
                R[j] = R[q] @ E[:, j]
                P[j] = P[q] + R[q] @ (self.pT[j] - self.pT[q])
        return torch.stack(R, 1), torch.stack(P, 1)

    BUILD = ("trunk", "neck", "head", "front leg", "front foot", "back leg", "back foot", "tail")

    def build(self, th):
        """Other proportions. th: how much longer the parts of BUILD are, as logarithms. Returns what every joint does to the skin around it, and moves the joints."""
        n, f = self.names, unit(self.pos[self.at.get("neck_01", self.at.get("neck", self.at["head"]))] - self.pos[self.root])
        which = lambda x: (0 if x.startswith(("pelvis", "spine", "chest")) or "scapula" in x else 1 if x.startswith("neck") else 2 if x.startswith("head") or "ear" in x or x.startswith("jaw") else
                           3 if x[2:] in ("front_shoulder", "front_elbow") else 4 if x[2:] == "front_wrist" else 5 if x[2:] in ("hip", "knee") else 6 if x[2:] == "hock" else 7 if x.startswith("tail") else None)
        r, A = torch.exp(th), []
        for j, x in enumerate(n):
            k = which(x)
            if k is None:
                A.append(torch.eye(3))
            elif k == 2:
                A.append(torch.eye(3) * r[k])
            else:
                kids = [c for c, p in enumerate(self.parent) if p == j]
                u = number(unit(self.pos[j] - self.pos[self.parent[j]]) if k == 7 and not kids else f if k == 0 or not kids else unit(self.pos[max(kids, key=lambda c: np.linalg.norm(self.pos[c] - self.pos[j]))] - self.pos[j]))
                A.append(torch.eye(3) + (r[k] - 1) * torch.outer(u, u))
        at = [None] * len(n)
        for j in self.order:
            q = self.parent[j]
            at[j] = self.p0[j] if q < 0 else at[q] + A[q] @ (self.p0[j] - self.p0[q])
        self.pT = torch.stack(at)
        return torch.stack(A)

    def skin(self, R, P, V, W):
        return torch.einsum("tvab,vb->tva", torch.einsum("vj,tjab->tvab", W, R), V) + torch.einsum("vj,tja->tva", W, P - torch.einsum("tjab,jb->tja", R, self.p0))

    def points(self, R, P):
        return self.skin(R, P, self.Vm, self.Wm)

    def shape(self, R, P):
        """One frame, every point."""
        return self.cloud(R, P, slice(None))[0]

    def cloud(self, R, P, which=None):
        """One frame, some of its points and which way the skin looks there."""
        k = self.few if which is None else which
        A = np.tensordot(self.W[k], R, 1)
        N = np.einsum("vab,vb->va", A, self.N[k])
        return np.einsum("vab,vb->va", A, self.V[k]) + self.W[k] @ (P - np.einsum("jab,jb->ja", R, self.pos)), N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)


# ------------------------------------------------------------------ the shot

class Shot:
    def __init__(self, folder, marks=None):
        self.folder = folder
        self.files = sorted(glob.glob(os.path.join(folder, "frames", "f_*.png")))
        if not self.files:
            raise SystemExit("No frames in %s. First: python tools/footage.py cut VIDEO.mp4 %s" % (folder, folder))
        self.T = len(self.files)
        self.H, self.W = cv2.imread(self.files[0]).shape[:2]
        self.masks = np.load(os.path.join(folder, "masks.npy")).astype(np.uint8) if os.path.isfile(os.path.join(folder, "masks.npy")) else None
        self.found = marks or {}

    def picture(self, t):
        return cv2.imread(self.files[t])

    def camera(self):
        c = np.load(os.path.join(self.folder, "cam.npz"))
        self.f, self.R, self.t = float(c["f"]), np.asarray(c["R"], float), np.asarray(c["t"], float)
        if len(self.R) != self.T:
            raise SystemExit("cam.npz has %d frames, the shot has %d" % (len(self.R), self.T))
        if "level" not in c:  # nobody said which way is up in its world. A camera that stands on its place has y pointing down there, as in a picture; other programs take y or z up
            up = -self.R[:, 1].mean(0)  # a camera is held upright, more or less
            k = int(np.abs(up).argmax())
            up = np.eye(3)[k] * np.sign(up[k])
            if up[1] < .5:
                S = np.diag([1., -1, -1]) if k == 1 else np.stack([np.cross(up, np.roll(up, 1)), up, np.roll(up, 1)])
                S = S if np.linalg.det(S) > 0 else S * [[-1], [1], [1]]
                self.R = self.R @ S.T
        self.C = -np.einsum("tba,tb->ta", self.R, self.t)
        self.half = np.array([self.W / 2, self.H / 2])
        self.k = self.W / 1280  # sizes in pixels are meant for a picture 1280 wide

    def window(self, t, wide=1.25):
        """The part of the picture with the animal: from the marks close by, or the cut-out."""
        p = [v[:2] for q, m in self.found.items() if abs(q - t) <= 6 for k, v in m.items() if k in MARKS]
        if len(p) < 4 and self.masks is not None and self.masks[t].sum() > 200:
            ys, xs = np.nonzero(self.masks[t])
            p = list(zip(np.percentile(xs, [1, 99]), np.percentile(ys, [1, 99])))
        if len(p) < 2:
            return 0., 0., self.W / 960
        p = np.array(p, float)
        c, d = (p.min(0) + p.max(0)) / 2, np.ptp(p, 0) * wide + 40 * self.W / 1280
        s = min(max(d[0] / 960, d[1] / 660, .12), max(self.W / 960, self.H / 660))
        x, y = c[0] - 480 * s, c[1] - 330 * s  # the window stays on the picture where it can
        return min(max(x, 0.), max(self.W - 960 * s, 0.)), min(max(y, 0.), max(self.H - 660 * s, 0.)), s


def zoom(im, window, size=(960, 660)):
    x, y, s = window
    return cv2.warpAffine(im, np.array([[1 / s, 0, -x / s], [0, 1 / s, -y / s]]), size, flags=cv2.INTER_CUBIC if s < 1 else cv2.INTER_AREA)


def write(im, text, at, colour=(0, 255, 255), size=.42):
    cv2.putText(im, text, at, 0, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(im, text, at, 0, size, colour, 1, cv2.LINE_AA)


def grid(im, window, t):
    """The picture large, with its pixels written on it."""
    x, y, s = window
    c, w, h = zoom(im, window), 960, 660
    step = next(k for k in (5, 10, 20, 40, 50, 100, 200) if k / s >= 48)
    lines = c.copy()
    for v in range(int(x // step) * step, int(x + w * s) + step, step):
        cv2.line(lines, (int((v - x) / s), 0), (int((v - x) / s), h), (255, 255, 255), 1)
    for v in range(int(y // step) * step, int(y + h * s) + step, step):
        cv2.line(lines, (0, int((v - y) / s)), (w, int((v - y) / s)), (255, 255, 255), 1)
    c = cv2.addWeighted(c, .72, lines, .28, 0)
    for v in range(int(x // step) * step, int(x + w * s) + step, step):
        for b in (12, h // 2, h - 4):
            write(c, str(v), (int((v - x) / s) - 14, b))
    for v in range(int(y // step) * step, int(y + h * s) + step, step):
        for a in (0, w // 2, w - 34):
            write(c, str(v), (a, int((v - y) / s) + 5), (0, 255, 0))
    write(c, "frame %d" % t, (40, 42), (255, 255, 255), 1.)
    return c


def sheets(pictures, path, across=2, down=2):
    out = []
    for i in range(0, len(pictures), across * down):
        r = pictures[i:i + across * down]
        r += [np.zeros_like(r[0])] * (across * down - len(r))
        out.append(path % (i // (across * down)))
        cv2.imwrite(out[-1], np.vstack([np.hstack(r[j:j + across]) for j in range(0, len(r), across)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


# ------------------------------------------------------------------ every key by itself, from all sides

def keys(animal, shot, its=300, base=None, up=None, start=None):
    """The pose on every key, from 24 starts: (loss, turns, places, joints), all of them, with the hips as the camera sees them. base (T, J, 3): how the
    joints are turned already, when the motion of this body is known; up: see upright(); start (T, 3, 3): one more way to begin with."""
    ks = posed(shot.found)
    B, side = len(ks), [Rotation.from_rotvec([0, a, 0]).as_matrix() @ Rotation.from_rotvec([-np.radians(b), 0, 0]).as_matrix() for b in (0., -45., 45.) for a in np.arange(8) * np.pi / 4]
    side = np.tile(side, (B, 1, 1, 1))
    if start is not None:
        side = np.concatenate([side, np.asarray(start)[ks][:, None]], 1)
    Y = side.shape[1]
    M, g = table(animal, shot, ks)
    tb = np.repeat(np.arange(B), Y)
    like = None if up is None else number(np.asarray(up)[ks][tb])
    G0, Rc, Mt, gt = number(side.reshape(-1, 3, 3)), number(shot.R[ks][tb]), number(M[tb]), number(g[tb])
    T, J = B * Y, len(animal.names)
    w0, room_ = (torch.zeros(T, J, 3), animal.room) if base is None else (number(base[ks][tb]), animal.slack)
    with torch.no_grad():
        X = animal.points(*animal.pose(G0, torch.zeros(T, 3), w0)).numpy()
    near, far, p0 = .35 * animal.size, 12 * animal.size, np.zeros((T, 3))
    for i in range(T):  # where it stands, given how it is turned: linear
        q, u, w = X[i] @ shot.R[ks[tb[i]]].T, (M[tb[i]] - shot.half) / shot.f, g[tb[i]]
        far_off = np.ones(len(w))
        for _ in range(12):  # in pixels, not in lengths: else everything would come out too near
            v = w / far_off
            A = np.r_[np.c_[v, 0 * v, -v * u[:, 0]], np.c_[0 * v, v, -v * u[:, 1]]]
            s = np.linalg.lstsq(A, np.r_[v * (u[:, 0] * q[:, 2] - q[:, 0]), v * (u[:, 1] * q[:, 2] - q[:, 1])], rcond=None)[0]
            if not near < s[2] < 4 * far:
                break
            far_off = np.maximum(q[:, 2] + s[2], near)
        if not near < s[2] < far:
            s = np.r_[(M[tb[i]] * w[:, None]).sum(0) / w.sum() / shot.f - shot.half / shot.f, 1] * 2 * animal.size
        p0[i] = shot.R[ks[tb[i]]].T @ s
    dr, dp, w = (torch.zeros(s, requires_grad=True) for s in ((T, 3), (T, 3), (T, J, 3)))
    opt = torch.optim.Adam([dict(params=[dr, w], lr=.035), dict(params=[dp], lr=.011 * animal.size)])
    rates, P0, half = [x["lr"] for x in opt.param_groups], number(p0), number(shot.half)
    for it in range(its):
        for x, lr in zip(opt.param_groups, rates):
            x["lr"] = lr * (1. if it < .6 * its else .1 + .9 * (its - it) / (.4 * its))
        G = turn(dr) @ G0
        R, P = animal.pose(G, P0 + dp, w0 + w)
        q = torch.einsum("tab,tvb->tva", Rc, animal.points(R, P))
        e = torch.sqrt((((q[..., :2] / q[..., 2:].clamp(min=.2 * animal.size) * shot.f + half - Mt) / shot.k) ** 2).sum(2) + 1e-6)
        loss = (gt * soft(e / 6., 3.)).sum(1) + upright(G, 32., like) + ((w / room_) ** 2).sum((1, 2)) * .5 + swing(animal, R, P) * .5
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        if it % 100 == 99:
            say("  round %d of %d" % (it + 1, its))
    a = lambda x, *s: x.detach().numpy().reshape(B, Y, *s)
    return ks, a(loss), a(G, 3, 3), a(P0 + dp, 3), a(w0 + w, J, 3), a(e, len(animal.marks))


def upright(G, pitch, like=None):
    """It may point up or down, it seldom lies on its side, and never on its back. like (T, 3): where "up" is for the hips, when the motion is known:
    then it lies when the known one lies, and stands when that one stands."""
    if like is not None:
        d = (G[:, 1] * like).sum(1).clamp(-.9999, .9999)
        return soft(torch.acos(d) / np.radians(11.), 2.)
    return (G[:, 1, 0] / np.sin(np.radians(13))) ** 2 + (torch.asin(G[:, 1, 2].clamp(-.999, .999)) / np.radians(pitch)) ** 2 + torch.relu(-G[:, 1, 1] - .1) * 30


def table(animal, shot, frames):
    M, g = np.zeros((len(frames), len(animal.marks), 2)), np.zeros((len(frames), len(animal.marks)))
    for b, t in enumerate(frames):
        for name, v in shot.found.get(t, {}).items():
            if name in MARKS:
                i = animal.marks.index(name)
                M[b, i], g[b, i] = v[:2], MARKS[name] * (v[2] if len(v) > 2 else 1.)
    return M, g


def follow(shot, ks, L, G, p):
    """Which reading of every key: the ones that go on from each other. A body turns so fast and not faster, and it does not jump away."""
    B, Y = L.shape
    deep = np.einsum("ba,bya->by", shot.R[ks][:, 2], p)
    D, back = L.copy(), np.zeros((B, Y), int)
    for b in range(1, B):
        dt = ks[b] - ks[b - 1]
        a = np.degrees(np.arccos(np.clip((np.einsum("xab,yab->xy", G[b - 1], G[b]) - 1) / 2, -1, 1)))
        z = np.log(np.maximum(deep[b][None], 1e-3) / np.maximum(deep[b - 1][:, None], 1e-3))
        c = D[b - 1][:, None] + (a / (14 * dt)) ** 2 * 3.5 + np.maximum(0, a / dt - 27) * 1.2 + (z / (.05 * dt)) ** 2
        back[b], D[b] = c.argmin(0), c.min(0) + L[b]
    way = [int(D[-1].argmin())]
    for b in range(B - 1, 0, -1):
        way.append(int(back[b, way[-1]]))
    return np.array(way[::-1])


# ------------------------------------------------------------------ one motion through all of them

def steps(shot):
    """[(paw, key, next key)] where the paw stands on both: it stood still in between, or it took a step."""
    ks = sorted(shot.found)
    return [(paw, u, v) for paw in PAWS for u, v in zip(ks, ks[1:]) if v - u <= 12 and all(paw in shot.found[t].get("stands", ()) for t in (u, v))]


def pace(animal, shot, X):
    """How large the way of the camera is, measured in this animal, on every frame: a paw that stands must not travel. The scale may
    drift, it does in videos made by an AI. X (T, marks, 3): the marks, seen from the camera.
    Returns the scale (or None), and where a paw stood still: [(paw, first, last)]. The others took a step, whatever the marks say."""
    pairs, when, A, B = steps(shot), [], [], []
    for paw, u, v in pairs:
        i = animal.marks.index(paw)
        m = X[u, i] / np.linalg.norm(X[u, i]) + X[v, i] / np.linalg.norm(X[v, i])
        m /= np.linalg.norm(m)
        # The picture says well where a paw is across the view, and badly how far away it is.
        S = (np.eye(3) - np.outer(m, m)) / (.01 * animal.size) + np.outer(m, m) / (.06 * animal.size)
        when.append((u + v) / 2)
        A.append(S @ (shot.C[v] - shot.C[u]))
        B.append(S @ (X[u, i] - X[v, i]))
    if not pairs:
        return None, []
    when, A, B = np.array(when), np.array(A), np.array(B)
    off = lambda k: np.linalg.norm(B - k * A, axis=1)
    travel, k = np.linalg.norm(np.ptp(shot.C, axis=0)), None
    if travel > 1e-6:
        many = animal.size / travel * np.exp(np.linspace(np.log(.02), np.log(200), 500))
        cost = np.array([np.minimum(off(q) ** 2, 9.) for q in many])  # what is far off took a step, and has no say
        i = cost.sum(1).argmin()
        if np.ptp(cost.sum(1)) > 9:  # else the camera hardly moves while a paw stands: nothing to measure
            k = np.empty(shot.T)
            for t in range(shot.T):
                near = np.exp(-.5 * ((when - t) / 20.) ** 2)
                k[t] = many[(cost @ near + (np.log(many / many[i]) / .5) ** 2 * 3).argmin()]
            k = np.exp(gaussian_filter1d(np.log(k), 8, mode="nearest"))
    at = lambda t: 0. if k is None else k[int(t)]
    good = [p for p, t, a, b in zip(pairs, when, A, B) if np.linalg.norm(b - at(t) * a) < 3.5]
    still = []
    for paw, u, v in good:
        if still and still[-1][0] == paw and still[-1][2] == u:
            still[-1] = (paw, still[-1][1], v)
        else:
            still.append((paw, u, v))
    return k, still


class Whole:
    def __init__(self, animal, shot, ks, G, p, w, base=None, up=None):
        """base (T, J, 3): the turns of the joints that are known already; w is then what comes on top of them."""
        self.a, self.s, self.ks = animal, shot, np.array(ks, float)
        self.base = np.zeros((shot.T, len(animal.names), 3)) if base is None else np.asarray(base, float)
        self.room = animal.room if base is None else animal.slack
        self.up = None if up is None else number(up)
        T = shot.T
        self.t = np.clip(np.arange(T), ks[0], ks[-1]).astype(float)
        self.G = Slerp(self.ks, Rotation.from_matrix(G))(self.t).as_matrix() if len(ks) > 1 else np.repeat(G, T, 0)
        self.w = np.stack([np.interp(self.t, self.ks, w[:, j, c]) for j in range(w.shape[1]) for c in range(3)], 1).reshape(T, -1, 3)
        rel = np.stack([np.interp(self.t, self.ks, p[:, c]) for c in range(3)], 1)
        with torch.no_grad():
            X = animal.points(*animal.pose(number(self.G), number(rel), number(self.base + self.w))).numpy()
        k, self.still = pace(animal, shot, X)
        self.travels = np.ptp(shot.C, 0).max() > 1e-6
        if k is None:  # nothing stands anywhere: the calmest way of the animal through the world
            d2 = lambda x: np.diff(np.diff(x, axis=0) / np.diff(self.ks)[:, None], axis=0)
            a, b = d2(shot.C[ks]).ravel(), -d2(p).ravel()
            k = np.full(T, max((a * b).sum() / max((a * a).sum(), 1e-12), 1e-3) if len(ks) > 3 and self.travels else 1.)
        self.k = float(np.median(k))
        self.lk = np.log(k / self.k)
        if self.travels:
            say("The way of the camera, measured in this animal: x %.3g, between %.3g and %.3g" % (self.k, k.min(), k.max()))
        say("Paws stand still %d times, and took a step between two keys %d times" % (len(self.still), len(steps(shot)) - sum(self.inside(p, u, v) for p, u, v in steps(shot))))
        C = self.path(number(self.lk)).numpy()
        self.at = np.stack([np.interp(self.t, self.ks, (p + C[ks])[:, c]) for c in range(3)], 1)
        self.M, self.g = table(animal, shot, range(T))

    def inside(self, paw, u, v):
        return any(q == paw and f <= u and v <= l for q, f, l in self.still)

    def path(self, lk):
        """The way of the camera with its scale: a camera from an AI video, or solved from a blur, drifts a little."""
        k = self.k * torch.exp((lk[1:] + lk[:-1]) / 2)[:, None]
        way = torch.cumsum(number(np.diff(self.s.C, axis=0)) * k, 0)
        return number(self.s.C[0]) * self.k + torch.cat([torch.zeros(1, 3), way])

    def solve(self, its, more=(), lr=.02, start=None, build=None, give=False):
        """build: may the proportions of the body change? How far, as a share: .15. give: a mark has its own place on the body, the same on
        every frame, and it need not be quite where a rule says: SuperAnimal has its own idea of where a knee is."""
        a, s, T = self.a, self.s, self.s.T
        x = start or dict(G=self.G, at=self.at, w=self.w, lk=self.lk)
        g0 = number(x["G"])
        dr, at, w, lk = (number(v).requires_grad_() for v in (np.zeros((T, 3)), x["at"], x["w"], x["lk"]))
        foot = torch.zeros(max(1, len(self.still)), 3, requires_grad=True)
        unit = a.size / 100  # as if every animal were a metre long
        th = torch.zeros(len(a.BUILD), requires_grad=True)
        spot = torch.zeros(len(a.marks), 3, requires_grad=True)
        parts = number([.35 if "foot" in q else 2.2 if q == "tail" else 1. for q in a.BUILD])  # a foot that looks short mostly points at the camera. A tail that pointed at it is guessed badly
        most = [i for i, q in enumerate(a.BUILD) if q != "tail"]
        firm = number([GIVES.get(m.split("_", 1)[-1], GIVES.get(m, .01)) * a.size for m in a.marks])
        Vm0 = a.Vm
        opt = torch.optim.Adam([dict(params=[dr, w], lr=lr), dict(params=[at, foot], lr=30 * lr * unit), dict(params=[lk], lr=.3 * lr)] + ([dict(params=[th], lr=.4 * lr)] if build else []) + ([dict(params=[spot], lr=8 * lr * unit)] if give else []))
        rates = [q["lr"] for q in opt.param_groups]
        bend = lambda v: v[2:] - 2 * v[1:-1] + v[:-2]
        calm = number(np.radians([3. if n.startswith(("spine", "chest")) else 5. if n.startswith(("neck", "head", "tail")) else 4. if "scapula" in n else 13. if "front_wrist" in n or "front_elbow" in n else 11. for n in a.names])[:, None]) * torch.clamp(a.room / a.room.max(1, keepdim=True)[0], min=.35)
        Rc, M, g, half, base = number(s.R), number(self.M), number(self.g), number(s.half), number(self.base)
        feet, legs = [a.marks.index(q) for q in PAWS], Legs(a)
        down = np.zeros((T, 4))
        for t, m in s.found.items():
            down[t] = [q in m.get("stands", ()) for q in PAWS]
        down = number(down)
        for it in range(its):
            for q, r in zip(opt.param_groups, rates):
                q["lr"] = r * (1. if it < .6 * its else .05 + .95 * (its - it) / (.4 * its))
            C = self.C_now = self.path(lk)
            G, p = turn(dr) @ g0, at - C
            A = a.build(th) if build else None
            R, P = a.pose(G, p, base + w)
            S = R @ A if build else R  # what the skin does: the joints turn it, and the proportions stretch it
            if give:
                a.Vm = Vm0 + spot
                give_way = ((spot / firm[:, None]) ** 2).sum()
            X = a.points(S, P)
            q = torch.einsum("tab,tvb->tva", Rc, X)
            u = q[..., :2] / q[..., 2:].clamp(min=.2 * a.size) * s.f + half
            e = torch.sqrt((((u - M) / s.k) ** 2).sum(2) + 1e-6)
            loss = (g * soft(e / 5., 3.)).sum() + upright(G, 40., self.up).sum() * .5 + ((w / self.room) ** 2).sum() * .35
            D = G[1:].transpose(1, 2) @ G[:-1]
            spin = torch.stack([D[:, 2, 1] - D[:, 1, 2], D[:, 0, 2] - D[:, 2, 0], D[:, 1, 0] - D[:, 0, 1]], 1) * .5
            loss = loss + soft(bend(w) / calm, 2.).sum() + soft((spin[1:] - spin[:-1]) / np.radians(5), 2.).sum() * 2 + soft(bend(at) / (1.1 * unit), 2.).sum() * 1.5
            loss = loss + ((bend(lk) / .004) ** 2).sum() * .05 + (((lk[1:] - lk[:-1]) / .05) ** 2).sum() * .1 + (((lk - number(self.lk)) / .35) ** 2).mean()
            Y = X + C[:, None]
            for i, (paw, first, last) in enumerate(self.still):
                y = Y[first:last + 1, a.marks.index(paw)]
                if it == 0:
                    with torch.no_grad():
                        foot[i] = y.mean(0)
                loss = loss + soft((y - foot[i]) / (.7 * unit), 3.).sum() * 1.5
                loss = loss + flat(a, R, P, paw, first, last)
            h = Y[:, feet, 1]  # paws that carry weight at the same moment stand about as high
            middle = (h * down).sum(1) / down.sum(1).clamp(min=1)
            loss = loss + (down * soft((h - middle[:, None]) / (2.5 * unit), 2.)).sum() * .5
            loss = loss + legs(R, P) * (.8 if it > .15 * its else .2)
            if self.base.any():  # one motion for the whole shot: see together.py
                loss = loss + ahead(a, R, at)
            for term in more:
                loss = loss + term(it, S, P)
            if give:
                loss = loss + 3 * give_way
            if build:
                middle = th[most].mean()
                loss = loss + 4 * (((th - middle) / (build * parts)) ** 2).sum() + 40 * (middle / build) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            if it % 100 == 99:
                say("  round %d of %d" % (it + 1, its))
        self.px = float((e.detach() * (g > .25)).sum() / max(int((g > .25).sum()), 1))
        with torch.no_grad():
            C = self.path(lk)
            slide = [float((Y[f:l + 1, a.marks.index(q)] - Y[f:l + 1, a.marks.index(q)].mean(0)).norm(dim=1).max()) for q, f, l in self.still]
            self.slide = max(slide) / a.size if slide else 0.
            self.th, self.spot = th.numpy().copy(), spot.numpy().copy()
            a.Vm = a.Vm.detach()
            return dict(G=G.numpy().copy(), at=at.numpy().copy(), w=w.numpy().copy(), lk=lk.numpy().copy(), R=R.numpy().copy(), P=P.numpy().copy(), C=C.numpy().copy())


def swing(a, R, P):
    """How far legs go back further than they can, on every frame. A front leg that gallops goes back by about 45 degrees, a back leg by about 60."""
    loss = 0.
    for top, up, low, most in (("chest", "front_shoulder", "front_paw", 50.), ("pelvis", "hip", "paw", 62.)):
        for S in ("L_", "R_"):
            d = torch.einsum("tab,ta->tb", R[:, a.at.get(top, a.root)], P[:, a.at[S + low]] - P[:, a.at[S + up]])
            back = torch.atan2(-d[:, 2], (-d[:, 1]).clamp(min=.02 * a.size))
            loss = loss + soft(torch.relu(back - np.radians(most)) / np.radians(5), 4.)
    return loss


def flat(a, R, P, paw, first, last):
    """A paw that carries lies flat, its toes ahead."""
    n = {"left": "L", "right": "R"}[paw.split("_")[0]] + ("_front_paw" if "front" in paw else "_paw")
    if n + "_end" not in a.at:
        return 0.
    i, j, top = a.at[n], a.at[n + "_end"], a.at.get("chest", a.root) if "front" in paw else a.root
    d, d0 = P[first:last + 1, j] - P[first:last + 1, i], a.pos[j] - a.pos[i]
    o = ("R" if n[0] == "L" else "L") + n[1:]
    if o + "_end" in a.at and a.pos[i][1] - a.pos[a.at[o]][1] > .035 * a.size:  # this body has the foot in the air: the other one shows how it stands
        d0 = a.pos[a.at[o + "_end"]] - a.pos[a.at[o]]
    long = max(float(np.linalg.norm(d0)), 1e-6)
    ahead = R[first:last + 1, top, :, 2]
    loss = .4 * soft((d[:, 1] / long - float(d0[1] / long)) / .15, 3.).sum() + .12 * soft((1 - (d * ahead).sum(1) / long) / .3, 3.).sum()
    if i in a.sole:  # its sole down, to the side as well: a leg that is seen from the front says little about how its paw is rolled
        off = ((torch.einsum("tab,b->ta", R[first:last + 1, i], a.sole[i]) - number([0, 1., 0])) ** 2).sum(1)
        loss = loss + SOLE * (torch.sqrt(1 + off / .2 ** 2) - 1).sum()
    return loss


def ahead(a, R, at, k=4):
    """An animal that walks goes where its body points. From the side, a body that points a little towards the camera and one that points a little
    away from it have the same outline: the way it goes tells which one it is. No say when it stands, or steps back or aside."""
    if len(at) < 2 * k + 3:
        return torch.zeros(())
    v = (at[2 * k:] - at[:-2 * k])[:, [0, 2]] / (2 * k * a.size)
    h = R[k:len(at) - k, a.root, :, 2] + R[k:len(at) - k, a.at.get("chest", a.root), :, 2]
    off = torch.atan2(v[:, 0] * h[:, 2] - v[:, 1] * h[:, 0], (v * h[:, [0, 2]]).sum(1) + 1e-9)
    goes = (((v.norm(dim=1) - .006) / .012).clamp(0, 1) * torch.exp(-(off / np.radians(45)) ** 4)).detach()  # far beside its way: it steps aside, or its way is not known well enough
    return AHEAD * (goes * soft(off / np.radians(10), 3.)).sum()


def between(a, R, P):
    """The body stands between its paws: seen from the front, a leg goes straight down, or leans by some
    degrees. Soft: in a turn an animal does lean. One camera from the side says nothing about it."""
    loss = 0.
    for top, up, low in (("chest", "front_shoulder", "front_paw"), ("pelvis", "hip", "paw")):
        left = R[:, a.at.get(top, a.root), :, 0] * number([1., 0., 1.])
        left = left / left.norm(dim=1, keepdim=True).clamp(min=1e-3)
        for S in ("L_", "R_"):
            i, j = a.at[S + up], a.at[S + low]
            lean = ((P[:, j] - P[:, i]) * left).sum(1) / float(np.linalg.norm(a.pos[i] - a.pos[j]))
            loss = loss + soft(lean / np.radians(9), 3.)
    return loss


class Legs:
    """What one camera does not see: which leg is behind the other. Every leg stays on its own side of the body, none goes through
    another, a hock or a wrist folds as far as it can and not further, and no leg lies back along the belly. That one is the easy
    way out for a leg that the body hides."""

    def __init__(self, a):
        self.a, own = a, a.W.argmax(1)
        name = lambda S, *w: [a.at[S + "_" + x] for x in w]
        self.lines = [name(S, *w) for w in (("front_elbow", "front_wrist", "front_paw"), ("knee", "hock", "paw")) for S in ("L", "R")]
        self.above = [name(S, *w) for w in (("front_shoulder", "front_elbow", "front_wrist"), ("hip", "knee", "hock")) for S in ("L", "R")]
        self.top = [a.at.get("chest", a.root), a.root]
        thick = []
        for up, mid, low in self.lines:
            k = np.flatnonzero(np.isin(own, [mid, low]) & (a.V[:, 1] > a.pos[low][1]))
            b, d = a.pos[mid], a.pos[low] - a.pos[mid]
            f = np.clip((a.V[k] - b) @ d / (d @ d), 0, 1)[:, None]
            thick.append(float(np.median(np.linalg.norm(a.V[k] - b - f * d, axis=1))) if len(k) > 9 else .02 * a.size)
        self.thick, self.at = thick, number(np.linspace(0, 1, 5))[:, None]
        self.wide = [float(a.pos[self.lines[i][2]][0] - a.pos[self.lines[i + 1][2]][0]) for i in (0, 2)]

    def __call__(self, R, P):
        a, unit, loss = self.a, self.a.size / 100, 0.
        for i, top, wide in zip((0, 2), self.top, self.wide):
            left = R[:, top, :, 0]
            for k in (1, 2):
                d = ((P[:, self.lines[i][k]] - P[:, self.lines[i + 1][k]]) * left).sum(1)
                loss = loss + soft(torch.relu(.22 * wide - d) / (1.2 * unit), 4.).sum()
        rod = lambda l: torch.cat([P[:, l[k], None] * (1 - self.at) + P[:, l[k + 1], None] * self.at for k in (0, 1)], 1)
        rods = [rod(l) for l in self.lines]
        for i in range(4):
            for j in range(i + 1, 4):
                d = torch.cdist(rods[i], rods[j]).flatten(1).min(1)[0]
                loss = loss + soft(torch.relu(1.7 * (self.thick[i] + self.thick[j]) - d) / (.8 * unit), 4.).sum()
        for (up, mid, low), most in [(l, -.36) for l in self.lines] + [(l, -.68) for l in self.above]:  # 111 degrees from straight for a wrist or a hock, 133 for an elbow or a knee
            u, v = P[:, mid] - P[:, up], P[:, low] - P[:, mid]
            c = (u * v).sum(1) / (u.norm(dim=1) * v.norm(dim=1)).clamp(min=1e-6)
            loss = loss + soft(torch.relu(most - c) / .06, 4.).sum()
        return loss + swing(a, R, P).sum() + .8 * between(a, R, P).sum()


class Skin:
    """Points of the skin that move with four joints each: quick enough for thousands of them on many frames."""

    def hang(self, a, v, t):
        top = np.argsort(-a.W[v], 1)[:, :4]
        g = np.take_along_axis(a.W[v], top, 1)
        self.a, self.t, self.top, self.gw = a, torch.tensor(np.asarray(t)), torch.tensor(top), number(g / g.sum(1, keepdims=True))
        self.x = number(a.V[v][:, None] - a.pos[top])

    def seen(self, s, R, P, Rc, t=None):
        t = self.t if t is None else t
        q = torch.einsum("nkab,nkb->nka", R[t[:, None], self.top], self.x) + P[t[:, None], self.top]
        c = torch.einsum("nab,nb->na", Rc[t], (q * self.gw[..., None]).sum(1))
        return c[:, :2] / c[:, 2:].clamp(min=.2 * self.a.size) * s.f + number(s.half)


class Outline(Skin):
    """The edge of the model goes to the edge of the cut-out, on the frames where the cut-out can be the animal and nothing else."""

    def __init__(self, a, s, much=10., every=50):
        self.a, self.s, self.much, self.every, self.edge, self.Rc = a, s, much, every, {}, number(s.R)
        self.legs = a.W[:, [j for j, n in enumerate(a.names) if any(w in n for w in ("wrist", "paw", "hock"))]].sum(1) > .35
        hidden = {t for t, m in s.found.items() if m.get("hidden")}
        self.skip = {t for t in range(s.T) if any(abs(t - h) <= 1 for h in hidden)}
        self.last, self.used = 0., 0
        self.r = 640 / s.W
        self.small = (640, int(round(s.H * self.r)))

    def cloud(self, R, P, t):
        X, N = self.a.cloud(R[t], P[t])
        q = X @ self.s.R[t].T
        return N @ self.s.R[t].T, q[:, :2] / np.maximum(q[:, 2:], .05 * self.a.size) * self.s.f + self.s.half

    def body(self, u):
        w, h = self.small
        k = (u * self.r).astype(int)
        on = (k[:, 0] >= 0) & (k[:, 1] >= 0) & (k[:, 0] < w) & (k[:, 1] < h)
        a = np.zeros((h, w), np.uint8)
        a[k[on, 1], k[on, 0]] = 1
        return cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), k, on

    def find(self, R, P):
        a, s, out, far = self.a, self.s, [], 34 * self.s.k
        with torch.no_grad():
            R, P = R.numpy(), P.numpy()
        self.used = 0
        for t in range(s.T):
            if t in self.skip or not s.masks[t].any():
                continue
            N, u = self.cloud(R, P, t)
            on, k, inside = self.body(u)
            m = cv2.resize(s.masks[t], self.small, interpolation=cv2.INTER_NEAREST)
            both = (on & m).sum() / max((on | m).sum(), 1)
            if both < .5:  # that is not this animal alone
                continue
            if t not in self.edge:
                self.edge[t] = self.rim(m)
            c, cn = self.edge[t]
            if len(c) < 30:
                continue
            line = cv2.morphologyEx(on, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
            e = np.zeros(len(u), bool)
            e[inside] = line[k[inside, 1], k[inside, 0]]
            i = np.flatnonzero(e & (np.abs(N[:, 2]) < .5) & ~self.legs[a.few])
            if len(i) < 15:
                continue
            n2 = N[i, :2] / np.maximum(np.linalg.norm(N[i, :2], axis=1, keepdims=True), 1e-9)
            _, j = cKDTree(np.c_[c, cn * 28 * s.k]).query(np.c_[u[i], n2 * 28 * s.k])
            ok = ((cn[j] * n2).sum(1) > .7) & (np.linalg.norm(c[j] - u[i], axis=1) < far)
            out.append((np.full(ok.sum(), t), a.few[i[ok]], c[j[ok]], cn[j[ok]], np.full(ok.sum(), 1. / max(ok.sum(), 40))))
            self.used += 1
        if out:
            t, i, c, n, g = (np.concatenate(x) for x in zip(*out))
            self.hang(a, i, t)
            self.c, self.n, self.g = number(c), number(n), number(g)

    def rim(self, m):
        P, N = [], []
        w, h = self.small
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 60:
                continue
            c = c[:, 0].astype(float)
            d = np.roll(c, -4, 0) - np.roll(c, 4, 0)
            n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            q = (c + 3 * n).round().astype(int)
            n[m[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)] > 0] *= -1
            on = (c > 3).all(1) & (c[:, 0] < w - 4) & (c[:, 1] < h - 4)
            P.append((c[on][::2] + .5) / self.r)
            N.append(n[on][::2])
        return (np.concatenate(P), np.concatenate(N)) if P else (np.zeros((0, 2)), np.zeros((0, 2)))

    def __call__(self, it, R, P):
        if it % self.every == 0:
            self.find(R, P)
        if not self.used:
            return torch.zeros(())
        e = ((self.seen(self.s, R, P, self.Rc) - self.c) * self.n).sum(1) / self.s.k
        self.last = float(e.detach().abs().median())
        return self.much * (self.g * soft(e / 5., 2.)).sum()


class Deep:
    """What Depth Anything says: which of two legs is in front, and whether the chest and the tail are nearer than the hips. It only speaks
    where the motion has it the wrong way round, clearly and for several frames: see tools/relief.py. Not asked about the head: for the
    network, what is higher in the picture is a little further away."""
    PAIRS = (("chest", "hips"), ("tail", "hips"), ("left front leg", "right front leg"), ("left back leg", "right back leg"))

    def __init__(self, a, s, relief_, much=.6, every=100):
        self.a, self.s, self.relief, self.much, self.every, self.Rc = a, s, relief_, much, every, number(s.R)
        own = a.W[a.few].argmax(1)
        part = {"head": ("head",), "chest": ("chest", "spine_02"), "hips": ("pelvis",), "left front leg": ("L_front_elbow", "L_front_wrist", "L_front_paw"), "right front leg": ("R_front_elbow", "R_front_wrist", "R_front_paw"),
                "left back leg": ("L_knee", "L_hock", "L_paw"), "right back leg": ("R_knee", "R_hock", "R_paw")}
        tail = [n for n in a.names if n.startswith("tail")]
        part["tail"] = tail[len(tail) // 2:]
        self.names = list(part)
        self.joints = [[a.at[n] for n in v if n in a.at] for v in part.values()]
        k = np.arange(0, len(a.few), max(1, len(a.few) // 9000))
        self.which = a.few[k]
        self.groups = [np.flatnonzero(np.isin(own[k], j)) for j in self.joints]
        self.hidden = np.array([bool(s.found.get(t, {}).get("hidden")) for t in range(s.T)])
        self.wrong, self.sure, self.want = 0, 0., None

    def find(self, R, P):
        import relief
        a, s = self.a, self.s
        with torch.no_grad():
            R, P = R.numpy(), P.numpy()
        q = np.stack([a.cloud(R[t], P[t], self.which)[0] @ s.R[t].T for t in range(s.T)])
        uv, z = q[..., :2] / np.maximum(q[..., 2:], .05 * a.size) * s.f + s.half, q[..., 2]
        net, now, z0 = relief.values(self.relief, uv, z, a.size, self.groups)
        at = self.names.index
        k, self.sure = relief.scale(net, now, at("hips"), [at("head"), at("chest")], z0 / a.size)
        self.want = None
        if k is None or k <= 0 or self.sure < .75:
            return
        want = np.stack([relief.verdict(net, z0, a.size, at("hips"), k, at(x), at(y), .08) for x, y in self.PAIRS], 1)
        want[self.hidden] = 0
        deep = np.stack([z[:, g].mean(1) if len(g) else np.zeros(s.T) for g in self.groups], 1)
        have = np.stack([deep[:, at(x)] - deep[:, at(y)] for x, y in self.PAIRS], 1) / a.size
        bad = (want != 0) & (np.sign(want) != np.sign(have)) & (np.abs(have) > .02)
        self.wrong, self.each = int(bad.any(1).sum()), bad.sum(0)
        self.want = number(np.sign(want) * (want != 0))

    def __call__(self, it, R, P):
        if it % self.every == 0:
            self.find(R, P)
        if self.want is None:
            return torch.zeros(())
        z = torch.stack([torch.einsum("tb,tjb->tj", self.Rc[:, 2], P[:, j]).mean(1) for j in self.joints], 1)
        at = self.names.index
        d = torch.stack([z[:, at(x)] - z[:, at(y)] for x, y in self.PAIRS], 1) / self.a.size
        return self.much * soft(torch.relu(.02 * self.want.abs() - d * self.want) / .03, 3.).sum()  # the right one in front, by a little: how far it does not know


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = np.stack([np.bincount(F.ravel(), np.repeat(n[:, c], 3), len(V)) for c in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


class Tracks(Skin):
    """TAPNext++ goes from every key to its neighbours: the marks, and with a graphics card many points of the skin as well."""

    def __init__(self, a, s, weights, R, P, much=.05, apart=1):
        """apart: at least so many frames from one key to the next. The longer a point is followed, the more it says about where the body really goes."""
        self.s, self.Rc, self.much = s, number(s.R), much
        try:
            import tapfast
            net, quick = tapfast.Net(weights), True
            net.step(np.zeros((3, 256, 256), np.float32), np.zeros((1, 3), np.float32))
        except Exception:
            import tap
            net, quick = tap.Slow(weights), False
            say("No graphics card for TAPNext++: %s, about %d minutes" % ("16 points of the skin are followed, not 64" if apart > 1 else "only the marks are followed", max(1, round(s.T * (2.4 if apart > 1 else 4.8) / 60))))
        ks, rng = [], np.random.default_rng(1)
        for t in sorted(s.found):
            if not ks or t - ks[-1] >= apart:
                ks.append(t)
        ks += [max(s.found)] if ks[-1] != max(s.found) else []
        flat = a.W[:, [j for j, n in enumerate(a.names) if n.startswith("tail") and n != "tail_01"]].sum(1) < .4
        box = []
        for t in range(s.T):
            q = a.cloud(R[t], P[t])[0][flat[a.few]] @ s.R[t].T
            u = q[:, :2] / np.maximum(q[:, 2:], .05 * a.size) * s.f + s.half
            box.append([*(u.min(0) + u.max(0)) / 2, np.ptp(u, 0).max() * 1.22])
        box = np.array(box)
        got, start = [], time.time()
        for i, t in enumerate(ks):
            ask = [(-1 - a.marks.index(k), *v[:2]) for k, v in s.found[t].items() if k in MARKS and k not in ("left_front_wrist", "right_front_wrist", "left_front_elbow", "right_front_elbow")]
            if not quick and apart > 1:  # there are marks on every other frame already: what is slow here goes to the skin
                ask = []
            if (quick or apart > 1) and not s.found[t].get("hidden"):
                ask += self.open(a, s, R[t], P[t], t, flat, (64 if quick else 16) - len(ask), rng)
            for way, end in ((1, ks[i + 1] if i + 1 < len(ks) else t), (-1, ks[i - 1] if i else t))[:2 if quick or apart == 1 else 1]:
                if end == t:
                    continue
                frames = list(range(t, end + way, way))
                crops = [self.crop(s.picture(f), box[f]) for f in frames]
                for j in range(0, len(ask), 16):
                    some, state = ask[j:j + 16], None
                    x, y, side = box[t]
                    q = np.array([[0, (v - y + side / 2) * 256 / side + .5, (h - x + side / 2) * 256 / side + .5] for _, h, v in some], np.float32)
                    for n, f in enumerate(frames):
                        now = q.copy()
                        now[:, 0] = -n
                        at, sure, seen, state = net.step(crops[n], now, state)
                        if not n:
                            continue
                        x, y, side = box[f]
                        got += [(some[m][0], t, f, some[m][1], some[m][2], (at[m, 1] - .5) * side / 256 + x - side / 2, (at[m, 0] - .5) * side / 256 + y - side / 2, sure[m] * seen[m])
                                for m in range(len(some)) if sure[m] > .35 and seen[m] > .5]
            if i % 10 == 9:
                say("  followed from %d of %d keys, %.0f s" % (i + 1, len(ks), time.time() - start))
        g = np.array(got, float).reshape(-1, 8)
        much = much if quick else 3 * much  # fewer points, the same say together
        skin = g[:, 0] >= 0
        d, m = g[skin], g[~skin]
        self.dense = len(d) > 0
        if self.dense:
            self.hang(a, d[:, 0].astype(int), d[:, 2].astype(int))
            self.first, self.move, self.g = torch.tensor(d[:, 1].astype(int)), number(d[:, 5:7] - d[:, 3:5]), number(d[:, 7] * much)
        self.mt, self.mi = torch.tensor(m[:, 2].astype(int)), torch.tensor((-1 - m[:, 0]).astype(int))
        self.mx, self.mg = number(m[:, 5:7]), number(m[:, 7] * np.array([MARKS[a.marks[int(-1 - i)]] for i in m[:, 0]]) * .35)
        self.animal, self.last = a, (0., 0.)
        say("TAPNext++ found the marks %d times and points of the skin %d times" % (len(m), len(d)))

    @staticmethod
    def crop(im, box):
        x, y, side = box
        z = 256 / side
        c = cv2.warpAffine(im, np.float32([[z, 0, (side / 2 - x) * z], [0, z, (side / 2 - y) * z]]), (256, 256), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return c[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1

    @staticmethod
    def open(a, s, R, P, t, flat, many, rng):
        """Points of the skin that the camera sees, spread out."""
        X, N = a.cloud(R, P)
        q, N = X @ s.R[t].T, N @ s.R[t].T
        u = q[:, :2] / np.maximum(q[:, 2:], .05 * a.size) * s.f + s.half
        k = np.flatnonzero(flat[a.few] & (N[:, 2] < -.35) & (u > 4).all(1) & (u[:, 0] < s.W - 5) & (u[:, 1] < s.H - 5))
        if not len(k):
            return []
        cell = max(2., np.ptp(u[k], 0).max() / 60)  # the nearest in every small square: what lies behind something else is not seen
        c = np.floor(u[k] / cell).astype(int)
        c -= c.min(0)
        c = c[:, 0] * (c[:, 1].max() + 1) + c[:, 1]
        front = np.full(c.max() + 1, np.inf)
        np.minimum.at(front, c, q[k, 2])
        k = k[q[k, 2] < front[c] + .02 * a.size]
        if s.masks is not None:
            m = cv2.erode(s.masks[t], np.ones((9, 9), np.uint8)) > 0
            k = k[m[u[k, 1].astype(int), u[k, 0].astype(int)]]
        if len(k) > many:
            pick, d = [rng.integers(len(k))], np.full(len(k), 1e9)
            for _ in range(many - 1):
                d = np.minimum(d, np.linalg.norm(u[k] - u[k[pick[-1]]], axis=1))
                pick.append(int(d.argmax()))
            k = k[pick]
        return [(int(a.few[v]), u[v, 0], u[v, 1]) for v in k]

    def __call__(self, it, R, P):
        s, loss = self.s, torch.zeros(())
        one = two = 0.
        if self.dense:
            d = (self.seen(s, R, P, self.Rc) - self.seen(s, R, P, self.Rc, self.first) - self.move) / s.k
            e = torch.sqrt((d * d).sum(1) + 1e-6)
            loss, one = loss + (self.g * soft(e / 3., 1.5)).sum(), float(e.detach().median())
        if len(self.mt):
            q = torch.einsum("tab,tvb->tva", self.Rc, self.animal.points(R, P))
            u = q[..., :2] / q[..., 2:].clamp(min=.2 * self.animal.size) * s.f + number(s.half)
            e = torch.sqrt((((u[self.mt, self.mi] - self.mx) / s.k) ** 2).sum(1) + 1e-6)
            loss, two = loss + (self.mg * soft(e / 6., 2.)).sum(), float(e.detach().median())
        self.last = one, two
        return loss


# ------------------------------------------------------------------ the project

def floor(a, s, x):
    """How high the ground of the shot is: under the paws that carry on the marked frames. In Maya it goes to zero, for the grid and a shadow."""
    own, low = a.W.argmax(1), []
    for t, m in s.found.items():
        for paw in m.get("stands", ()):
            n = {"left": "L", "right": "R"}[paw.split("_")[0]] + ("_front_paw" if "front" in paw else "_paw")
            k = np.flatnonzero(np.isin(own, [a.at[n], a.at.get(n + "_end", a.at[n])]))
            if len(k):
                low.append(a.cloud(x["R"][t], x["P"][t], k)[0][:, 1].min() + x["C"][t, 1])
    return float(np.median(low)) if low else 0.


def project(animal, shot, x, out, turntable=None, height=40.):
    """A project like every other one: the clean body, its joints, this motion, and the camera of the shot. height: of the animal, in cm."""
    from izanagi.solver.__main__ import _load, _source, _write_mesh
    from izanagi.solver.glb import load_animated_glb
    a, s, T = animal, shot, shot.T
    big = height / np.ptp(a.V[:, 1])
    x = dict(x, C=x["C"] - np.array([0, floor(a, s, x), 0], dtype=x["C"].dtype))
    R, P, C = x["R"].astype(float), big * (x["P"] + x["C"][:, None]).astype(float), big * x["C"].astype(float)
    source = os.path.join(s.folder, "poses", "shot")
    for folder in (out, source):
        shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(out, exist_ok=True)  # a film that is open in a player stays, and with it the folder
    os.makedirs(os.path.join(source, "plate"), exist_ok=True)
    shift = np.array([-a.pos[a.root][0], -a.V[:, 1].min(), -a.pos[a.root][2]])
    V, pos = big * (a.V + shift), big * (a.pos + shift)
    glb = os.path.join(s.folder, "poses", "moving.npz")
    frames = np.stack([big * a.shape(R[t], P[t] / big) for t in range(T)]).astype(np.float32)
    fps = json.load(open(os.path.join(s.folder, "clip.json"))).get("fps", 24.) if os.path.isfile(os.path.join(s.folder, "clip.json")) else 24.
    given = dict(rest=V.astype(np.float32), faces=a.F, fps=fps)
    np.savez(glb, **given, frames=frames[np.unique(np.linspace(0, T - 1, min(T, 14)).astype(int))])  # a few frames are enough for the binding, which starts from this body anyway
    ct = -np.einsum("tab,tb->ta", s.R, C)
    known = dict(R=R, P=P, cam_R=s.R, cam_t=ct, f=s.f, size=np.array([s.W, s.H]))
    np.savez(os.path.join(source, "match.npz"), **known)
    camera = np.zeros((T, 4, 4))
    camera[:, :3, :3], camera[:, 3, :3], camera[:, 3, 3] = np.diag([1., -1, -1]) @ s.R, C, 1
    camera.astype("d").tofile(os.path.join(source, "camera.bin"))
    with open(os.path.join(source, "camera.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=1, frames=T, focal=s.f, width=s.W, height=s.H, fps=fps, arrays=dict(matrix=dict(offset=0, count=16 * T, code="d"))), f, indent=1)
    if s.masks is not None:
        np.savez_compressed(os.path.join(source, "cut.npz"), bits=np.packbits((s.masks > 0).reshape(T, -1), axis=1))
    for t in range(T):
        cv2.imwrite(os.path.join(source, "plate", "plate.%04d.jpg" % (t + 1)), s.picture(t), [cv2.IMWRITE_JPEG_QUALITY, 92])
    about = dict(source=os.path.abspath(glb), clip=None, first=0, backwards=False, still=0, level=None, swap=os.path.abspath(source))
    _write_mesh(out, load_animated_glb(glb), 1., np.zeros(3), dict(about))
    where = {n: q.tolist() for n, q in zip(a.names, pos)}
    with open(os.path.join(out, "skeleton.json"), "w", encoding="utf-8") as f:
        json.dump(dict(type="quadruped", score=1., frame=0, auto=where, joints=[dict(name=n, parent=a.names[p] if p >= 0 else None, position=where[n]) for n, p in zip(a.names, a.parent)]), f, indent=1)
    bodies._solver("bind", "--project", out)
    rig = pickle.load(open(os.path.join(out, "solved.pkl"), "rb"))
    order = [a.names.index(n) for n in rig.names]
    np.savez(glb, **given, frames=frames)
    del frames
    _write_mesh(out, load_animated_glb(glb), 1., np.zeros(3), dict(about))
    points = _load(_source(out, os.path.abspath(glb)), None, 0, False, 0, None)[1]
    rig.weights = a.W[cKDTree(V).query(points)[1]][:, order].copy()
    rig.R, rig.P = R[:, order], P[:, order]
    for folder in (out, source):
        with open(os.path.join(folder, "solved.pkl"), "wb") as f:
            pickle.dump(rig, f)
    bodies.again(out, (R, P, a.names))
    known = dict(np.load(os.path.join(out, "match.npz")))
    np.savez(os.path.join(out, "match.npz"), **dict(known, as_is=1))
    if turntable:
        with open(os.path.join(out, "turntable.json"), "w", encoding="utf-8") as f:
            json.dump(dict(folder=turntable), f)
    bodies._solver("match", "--project", out)
    say("The rig: %s" % out)


def draw(animal, shot, x, frames, path):
    """The model over the picture, to look at."""
    out, size = [], (640, 440)
    for t in frames:
        wx, wy, z = shot.window(t, 1.5)
        z *= 1.5  # 960 x 660 of the window on 640 x 440
        c = cv2.warpAffine(shot.picture(t), np.array([[1 / z, 0, -wx / z], [0, 1 / z, -wy / z]]), size, flags=cv2.INTER_AREA if z > 1 else cv2.INTER_CUBIC)
        X, N = animal.cloud(x["R"][t], x["P"][t], slice(None))
        q, N = X @ shot.R[t].T, N @ shot.R[t].T
        u = ((q[:, :2] / np.maximum(q[:, 2:], .05 * animal.size) * shot.f + shot.half - [wx, wy]) / z).astype(int)
        k = np.flatnonzero((u >= 0).all(1) & (u[:, 0] < size[0]) & (u[:, 1] < size[1]) & (N[:, 2] < .1))
        k = k[np.argsort(-q[k, 2])]
        light, on = np.zeros((size[1], size[0]), np.float32), np.zeros((size[1], size[0]), np.uint8)
        light[u[k, 1], u[k, 0]] = np.clip(.25 + .75 * (N[k] @ np.array([-.45, -.65, -.61])), .1, 1)
        on[u[k, 1], u[k, 0]] = 1
        full = cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
        for r in (5, 13):  # points far apart, on a coarse mesh, are filled up
            wide = cv2.blur(on.astype(np.float32), (r, r))
            light = np.where((on == 0) | (r == 5), cv2.blur(light * on, (r, r)) / np.maximum(wide, 1e-6), light)
            on = np.maximum(on, (wide > 0).astype(np.uint8))
        im = np.where(full[..., None] > 0, light[..., None] * np.array([165, 215, 225]), c).astype(np.uint8)
        for name, v in shot.found.get(t, {}).items():
            if name in MARKS:
                cv2.circle(im, (int((v[0] - wx) / z), int((v[1] - wy) / z)), 4, (60, 60, 255), -1, cv2.LINE_AA)
        pair = np.hstack([c, im])
        write(pair, "%d%s" % (t, "" if t in shot.found else "  (no marks)"), (8, 26), size=.8)
        out.append(pair)
    return sheets(out, path, 2, 4)


def posed(found):
    """The frames with enough marks to say how the body is turned. The others help too, but only once the motion is there."""
    return sorted(t for t, m in found.items() if sum(k in MARKS for k in m) >= 4)


# What SuperAnimal calls them.
SEES = dict(nose="nose", left_eye="left_eye", right_eye="right_eye", left_ear="left_earend", right_ear="right_earend", tail_base="tail_base", tail_tip="tail_end")
for a_, b_ in (("paw", "paw"), ("wrist", "knee"), ("elbow", "thai")):
    SEES.update({"left_front_" + a_: "front_left_" + b_, "right_front_" + a_: "front_right_" + b_})
for a_, b_ in (("back_paw", "paw"), ("hock", "knee"), ("knee", "thai")):
    SEES.update({"left_" + a_: "back_left_" + b_, "right_" + a_: "back_right_" + b_})


def in_order(q, size, pairs):
    """Left and right of a pair of legs change places now and then in what a network sees. Two legs do not jump: of the two ways to name
    them on every frame, the one that moves least through the whole shot, and what the network says itself counts a little."""
    T = len(size)
    move = np.zeros((T, 2, 2))
    for t in range(1, T):
        for a in (0, 1):
            for b in (0, 1):
                for l, r in pairs:
                    was, now = (q[t - 1, l], q[t - 1, r])[::1 - 2 * a], (q[t, l], q[t, r])[::1 - 2 * b]
                    move[t, a, b] += sum(min(np.linalg.norm(u[:2] - v[:2]) / size[t], .25) * min(u[2], v[2]) for u, v in zip(was, now))
    best, back = np.array([0., .04]), np.zeros((T, 2), int)
    for t in range(1, T):
        c = best[:, None] + move[t] + [0., .04]
        back[t], best = c.argmin(0), c.min(0)
    way = np.zeros(T, int)
    way[-1] = best.argmin()
    for t in range(T - 1, 0, -1):
        way[t - 1] = back[t, way[t]]
    for t in np.flatnonzero(way):
        for l, r in pairs:
            q[t, [l, r]] = q[t, [r, l]]
    return int(way.sum())


def first(shot, folder, every=4):
    """The first marks. They are a good guess, on most frames within 3% of the size of the animal: somebody has to look at them."""
    import animalpose
    import models
    weights = models.path("animal", os.environ.get("IZANAGI_MODELS"))
    if not weights:
        raise SystemExit("SuperAnimal is not here. It comes with 'Get IZANAGI ready'. Without it, set the marks yourself: poses.py look")
    if shot.masks is None:
        raise SystemExit("No cut-out here (masks.npy). First: python tools/footage.py cut")
    kept, names = os.path.join(folder, "seen.npz"), animalpose.PARTS
    if os.path.isfile(kept) and len(np.load(kept)["seen"]) == shot.T:
        seen = np.load(kept)["seen"]
    else:
        net, seen, told = animalpose.load(weights), np.zeros((shot.T, len(names), 3)), time.time()
        for t in range(shot.T):
            ys, xs = np.nonzero(shot.masks[t])
            if len(xs) > 200:
                (x0, x1), (y0, y1) = np.percentile(xs, [.5, 99.5]), np.percentile(ys, [.5, 99.5])
                seen[t] = animalpose.look(net, shot.picture(t), (x0, y0, x1 - x0 + 1, y1 - y0 + 1))
            if time.time() - told > 20:
                told = time.time()
                say("SuperAnimal looks at the animal %d/%d" % (t + 1, shot.T))
        np.savez_compressed(kept, seen=seen)
    area = shot.masks.reshape(shot.T, -1).sum(1)
    box = np.array([np.linalg.norm(np.ptp(np.nonzero(m), 1)) if m.any() else 0 for m in shot.masks], float)
    size = np.maximum(gaussian_filter1d(box, 4, mode="nearest"), 1.)
    q, at = seen.copy(), names.index
    q[area < 200] = 0
    swaps = {}
    for part, joints in (("front", ("paw", "knee", "thai")), ("back", ("paw", "knee", "thai"))):
        swaps[part] = in_order(q, size, [(at("%s_left_%s" % (part, j)), at("%s_right_%s" % (part, j))) for j in joints])
    out, doubt = {}, {}
    near = lambda t: [k for k in range(max(0, t - 3), min(shot.T, t + 4)) if k != t]
    for t in range(0, shot.T, every):
        m = {}
        for mark, name in SEES.items():
            j = at(name)
            x, y, sure = q[t, j]
            if sure < .35 or area[t] < 200:
                continue
            k = [n for n in near(t) if q[n, j, 2] > .3]
            if len(k) >= 3:  # where the frames around it have it: a line through them
                line = [np.polyval(np.polyfit(np.array(k) - t, q[k, j, i], 1), 0) for i in (0, 1)]
                far = np.hypot(line[0] - x, line[1] - y) / size[t]
                if far > .10:
                    continue  # it jumps away and comes back
                sure *= 1 - far * 5
            m[mark] = [int(round(x)), int(round(y)), round(float(np.clip(sure, .2, .9)), 2)]
        if all(k in m for k in ("nose", "left_eye", "right_eye")) and min(m["left_eye"][2], m["right_eye"][2]) > .55:
            l, r, n = (np.array(m[k][:2], float) for k in ("left_eye", "right_eye", "nose"))
            if np.linalg.norm(l - r) > .55 * np.linalg.norm((l + r) / 2 - n):  # it looks at the camera: its body hides the root of the tail, and the network puts it on the back
                for k in ("tail_base", "tail_tip"):
                    if k in m:
                        m[k][2] = round(m[k][2] * .3, 2)
        why = []
        for part in ("front", "back"):
            l, r = m.get("left_%s_paw" % part), m.get("right_%s_paw" % part)
            if not l or not r:
                why.append("%s paws: %s" % (part, "one is missing" if l or r else "both are missing"))
            elif np.hypot(l[0] - r[0], l[1] - r[1]) < .05 * size[t]:
                why.append("%s paws: close together, which is which?" % part)
        if m:
            out[t] = m
        if why:
            doubt[t] = ", ".join(why)
    for t, paws in standing(shot, q, size, sorted(out)).items():
        out[t]["stands"] = paws
    return out, doubt, swaps


def standing(shot, q, size, frames):
    """The paws that stay at one place of the ground while the camera moves on."""
    import animalpose
    shot.camera()

    turns = np.ptp(shot.C, 0).max() < 1e-3 * (np.abs(shot.C[:, 1]).max() + 1e-9) or np.abs(shot.C[:, 1]).max() < 1e-6  # a camera that only turns

    def ground(t, x):
        """Where on the ground a pixel is. A camera that only turns sees every place in the same direction, however far it is."""
        ray = shot.R[t].T @ np.array([(x[0] - shot.half[0]) / shot.f, (x[1] - shot.half[1]) / shot.f, 1.])
        if turns:
            return shot.C[t] + ray
        return None if ray[1] * shot.C[t][1] >= 0 else shot.C[t] - ray * shot.C[t][1] / ray[1]
    out = {}
    for t in frames:
        paws = []
        for paw in PAWS:
            j = animalpose.PARTS.index(SEES[paw])
            here = ground(t, q[t, j]) if q[t, j, 2] > .4 else None
            if here is None:
                continue
            away = []
            for n in (t - 3, t - 2, t - 1, t + 1, t + 2, t + 3):
                if 0 <= n < shot.T and q[n, j, 2] > .3:
                    c = shot.R[n] @ here + shot.t[n]
                    if c[2] > 1e-6:
                        away.append((np.linalg.norm(c[:2] / c[2] * shot.f + shot.half - q[n, j, :2]) / size[t] / abs(n - t)))
            if len(away) >= 3 and np.median(away) < .009:
                paws.append(paw)
        if paws:
            out[t] = paws
    return out


def marked(im, window, m):
    """The marks on a picture of grid(): left ones blue, right ones red, a ring around a paw that stands."""
    x, y, s = window
    for k, v in m.items():
        if k in MARKS:
            c = (255, 170, 70) if k.startswith("left") else (90, 90, 255) if k.startswith("right") else (90, 255, 120)
            p = int((v[0] - x) / s), int((v[1] - y) / s)
            cv2.circle(im, p, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(im, p, 3, c, -1, cv2.LINE_AA)
            if k in m.get("stands", ()):
                cv2.circle(im, p, 11, c, 2, cv2.LINE_AA)
            write(im, k.replace("left_", "L ").replace("right_", "R ").replace("_", " "), (p[0] + 7, p[1] - 5), c, .4)
    return im


def read_marks(path, T):
    given = {t: m for t, m in json.load(open(path, encoding="utf-8")).items() if t.isdigit()}
    out = {}
    for t, m in given.items():
        m.pop("also", None)  # that is for tools/repair.py; here the marks alone say everything
        wrong = [k for k in m if k not in MARKS and k not in ("stands", "hidden")] + [k for k in m.get("stands", ()) if k not in PAWS]
        if wrong or not 0 <= int(t) < T:
            raise SystemExit("marks.json, frame %s: %s. The marks are: %s" % (t, "not known: " + ", ".join(wrong) if wrong else "the shot has %d frames" % T, ", ".join(MARKS)))
        out[int(t)] = m
    if len(posed(out)) < 2:
        raise SystemExit("At least two frames with four marks or more are needed. Every fourth to eighth frame is good, closer where it turns fast.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    c = sub.add_parser("look")
    c.add_argument("folder")
    c.add_argument("--frames", default="0:100000:4", help="first:last:step, or 3,17,40")
    c = sub.add_parser("first")
    c.add_argument("folder")
    c.add_argument("--every", type=int, default=4, help="a mark on every fourth frame, or closer where it turns fast")
    c.add_argument("--again", action="store_true", help="over the marks that are there")
    c = sub.add_parser("solve")
    c.add_argument("folder")
    c.add_argument("--body", required=True, help="the clean animal: a .body.npz")
    c.add_argument("--marks")
    c.add_argument("--out")
    c.add_argument("--rounds", type=int, default=500)
    c.add_argument("--no-tracks", action="store_true", help="without TAPNext++")
    c.add_argument("--no-depth", action="store_true", help="without Depth Anything")
    c.add_argument("--height", type=float, default=40., help="of the animal, in cm")
    c.add_argument("--rig-only", action="store_true", help="the motion is there already (poses/motion.npz): only write the project again")
    args = ap.parse_args()
    folder = os.path.join(args.folder, "poses")
    os.makedirs(folder, exist_ok=True)
    marks = getattr(args, "marks", None) or os.path.join(folder, "marks.json")
    shot = Shot(args.folder)
    if args.do == "first":
        if os.path.isfile(marks) and not args.again:
            raise SystemExit("There are marks already: %s. Over them: --again" % marks)
        torch.set_num_threads(max(2, min(8, os.cpu_count() or 2)))
        found, doubt, swaps = first(shot, folder, max(1, args.every))
        with open(marks, "w", encoding="utf-8") as f:
            f.write("{\n" + ",\n".join('"%d": %s' % (t, json.dumps(m)) for t, m in sorted(found.items())) + "\n}\n")
        say("%d frames with %.0f marks each, by SuperAnimal: %s" % (len(found), np.mean([sum(k in MARKS for k in m) for m in found.values()]) if found else 0, marks.replace("\\", "/")))
        for part, n in swaps.items():
            if n:
                say("Left and right of the %s legs were put back in order on %d frames" % (part, n))
        for t, why in sorted(doubt.items()):
            say("  LOOK at frame %d: %s" % (t, why))
        say("These are guesses. Now: poses look, see every mark on its frame, and correct the file. Rolled up, upside down or from behind the network is often wrong")
        return
    if os.path.isfile(marks):
        shot.found = read_marks(marks, shot.T)
    if args.do == "look":
        if ":" in args.frames:
            a, b, step = ([int(v) if v else None for v in args.frames.split(":")] + [1])[:3]
            frames = range(shot.T)[slice(a, b, step)]
        else:
            frames = [int(v) for v in args.frames.split(",")]
        for old in glob.glob(os.path.join(folder, "look_*.jpg")):
            os.remove(old)
        def outlined(t):
            im = shot.picture(t)
            if shot.masks is not None:
                cv2.drawContours(im, cv2.findContours(shot.masks[t], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0], -1, (90, 230, 90), 1)
            return im
        for path in sheets([marked(grid(outlined(t), shot.window(t), t), shot.window(t), shot.found.get(t, {})) for t in frames], os.path.join(folder, "look_%02d.jpg")):
            say(path)
        say("Write what you see to %s: the pixels are the numbers on the lines. Marks: %s" % (marks, ", ".join(MARKS)))
        return
    if not shot.found:
        raise SystemExit("No %s yet: see the top of this file" % marks)
    torch.set_num_threads(max(2, min(8, os.cpu_count() or 2)))
    shot.camera()
    animal, start = Animal(bodies.Body.load(args.body)), time.time()
    table_ = os.path.join(os.path.dirname(os.path.abspath(args.body)), "turntable.npz")
    around = os.path.dirname(table_) if os.path.isfile(table_) and len(np.load(table_)["V"]) == len(animal.V) else None
    last = lambda x: project(animal, shot, x, args.out or os.path.join(args.folder, "izanagi_poses"), around, args.height)
    if args.rig_only:
        return last(dict(np.load(os.path.join(folder, "motion.npz"))))
    ks, L, G, p, w, e = keys(animal, shot)
    way, b = follow(shot, ks, L, G, p), np.arange(len(ks))
    given = table(animal, shot, ks)[1] > 0
    off = np.where(given, e[b, way], 0)
    say("%d keys posed in %.0f s: the marks lie %.1f px off" % (len(ks), time.time() - start, off.sum() / given.sum()))
    for i in np.argsort(-off.max(1))[:5]:
        if off[i].max() > 20:
            say("  LOOK at frame %d: %s is %.0f px off. Left and right swapped, or the wrong place?" % (ks[i], animal.marks[off[i].argmax()], off[i].max()))
    whole = Whole(animal, shot, ks, G[b, way], p[b, way], w[b, way])
    x = whole.solve(args.rounds)
    say("One motion: marks %.1f px off, %.0f s" % (whole.px, time.time() - start))
    more = []
    if shot.masks is not None:
        more.append(Outline(animal, shot))
    if shot.masks is not None and not args.no_depth:
        import relief
        net = relief.load(os.path.join(args.folder, "frames", "f_%04d.png"), shot.masks, args.folder, say)
        if net is not None:
            more.append(Deep(animal, shot, net))
    if not args.no_tracks:
        import models
        weights = models.path("track")
        if weights and os.path.isfile(weights):
            more.append(Tracks(animal, shot, weights, x["R"], x["P"]))
        else:
            say("TAPNext++ is not here (python tools/models.py track): the motion between the keys is guessed")
    if more:
        x = whole.solve(args.rounds, more, .012, x)
        for m in more:
            if isinstance(m, Outline):
                say("Outline: %.1f px off, on %d of %d frames" % (m.last, m.used, shot.T))
            elif isinstance(m, Deep):
                m.find(number(x["R"]), number(x["P"]))
                say("Depth: goes together with the motion on %.0f%% of the frames; %s" % (100 * m.sure, "the wrong part in front on %d" % m.wrong if m.want is not None else "not sure enough here, it was not asked"))
            else:
                say("Followed points: skin %.1f px off, marks %.1f px" % m.last)
    say("The marks lie %.1f px off, paws that stand move %.1f%% of the length of the body, %.0f s" % (whole.px, 100 * whole.slide, time.time() - start))
    np.savez(os.path.join(folder, "motion.npz"), **x, names=animal.names)
    for old in glob.glob(os.path.join(folder, "check_*.jpg")):
        os.remove(old)
    between = sorted(set(ks) | {(a_ + b_) // 2 for a_, b_ in zip(ks, ks[1:]) if b_ - a_ > 3})
    for path in draw(animal, shot, x, between, os.path.join(folder, "check_%02d.jpg")):
        say(path)
    last(x)


if __name__ == "__main__":
    main()
