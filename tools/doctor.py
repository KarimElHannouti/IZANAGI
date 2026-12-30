"""What an animator's eye would stop at, measured, with the cure behind it: python doctor.py --project P

Looks at every frame for the faults that AI motion has again and again: legs that cross or go through each other or through the
belly, feet that slide, float, sink in or stand on their tip, wrists and hocks at a right angle or bent the wrong way, a head that
turns too far, too fast or away from the video, a twisted trunk, legs wrung thin like a cloth, torn or spiky skin, trembling. Writes into P:

    doctor.json     every fault: part, frames, what it is, and what to do about it
    doctor.jpg      the worst ones: the video, the rig on it, and the rig from the front, the side and above, at that frame
    bones.jpg       the bones over the video, large, with the marks and a ruler: what the skin hides
    compare.mp4     the whole shot: the video, the rig on it, and the rig from the side that the video hides, the front, above and behind. For the person too

    python doctor.py --project P [--no-film] [--no-eyes]        --no-eyes: without SuperAnimal, which looks where head and paws are in the video

A number is no judge: a fault that you can see in the video too is no fault. Look at doctor.jpg before you repair anything."""
import argparse
import json
import os
import sys

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
from check import plain, runs  # noqa: E402
from izanagi.bundle import Reader  # noqa: E402
import drawing  # noqa: E402
from views import UP, Body, unit  # noqa: E402

say = lambda *a: print(*a, flush=True)
angle = lambda a, b: np.degrees(np.arccos(np.clip((unit(a) * unit(b)).sum(-1), -1, 1)))
FRONT = ("front_shoulder", "front_elbow", "front_wrist", "front_paw")
HIND = ("hip", "knee", "hock", "paw")
WALK = ("hip", "knee", "ankle", "ball")

# what to do: (when the motion came from ActionMesh, when it came from key poses)
CURE = {
    "cross": ("marks: both paws on these frames, left and right of the animal, and \"apart\": 4000. pins.py --marks, then solver match", "you mixed up left and right on these frames, or left one out: follow each leg from frame to frame, correct marks.json, solve again"),
    "through": ("marks: the paw and the joint above it, on both legs, and \"apart\": 4000", "mark both legs on these frames, the hidden one with 0.3 to 0.5"),
    "belly": ("marks: paw, wrist or hock and elbow or knee of this leg on these frames", "mark paw, wrist or hock of this leg on these frames"),
    "swing": ("marks: the paw and the joint above it on these frames. If the body hides them, where they are likely to be, with 0.3 as the third number", "mark paw, wrist and elbow of this leg on these frames. If the body hides them, where they are likely to be, with 0.3 as the third number"),
    "slide": ("marks: \"planted\": {\"PART\": [[FROM, TO]]}", "add the paw to \"stands\" on the marked frames between FROM and TO"),
    "ground": ("marks: \"planted\": {\"PART\": [[FROM, TO]]}, and one mark on the paw where it lands", "add the paw to \"stands\" on the marked frames between FROM and TO, and mark its front end on the ground"),
    "sole": ("marks: the paw and PART_end (the tip of the toes) on these frames, \"planted\" for the time it stands", "mark the front end of the paw and the wrist or hock on these frames, \"stands\" while it carries"),
    "splay": ("the paw and the joint above it, marked on two or three of these frames, left and right the right way round? If they are, only the depth is wrong: in marks.json \"also\": {\"reset\": [{\"joints\": [the joints of this leg], \"frames\": [FROM, TO]}]}, with a good frame before and after", "mark the paw and the joint above it (front_wrist, hock) on these frames"),
    "bend": ("marks: the joint itself, the one above and the paw on two or three of these frames. If the mesh bends there too, use \"reset\" between two good frames", "mark the joint itself (front_wrist, hock) and the paw on these frames"),
    "head": ("marks: two spots of the face (\"points\" with joint \"head\", eye and nose) on these frames, \"natural\": {\"neck\": 14}; \"roll\" or \"level\" when it lies over", "mark nose, both ears and an eye on these frames, every second one while it turns"),
    "trunk": ("marks: shoulder and hip on these frames, \"trust\": {\"spine\": 60, \"pelvis\": 80}", "four marks or more on these frames: nose, an ear, tail_base and two paws say how the body is turned"),
    "skin": ("the weights or the shape: a new body (body.py), or repair the mesh at this place", "the pose is too far there: look at the joint above it first. If the pose is right, the body needs a cleaner mesh there"),
    "wrung": ("marks: the paw and the joint above it on these frames. Does the paw look the right way? If it does, take its \"planted\" away here, it is turned too far to lie flat", "mark the paw and the joint above it on these frames, left and right the right way round"),
    "jump": ("one or two marks right before and after it. A cut or a dropped frame in the video is no fault of the rig", "correct the marks on the frames next to it: one of them does not agree with its neighbours"),
    "shake": ("marks on a calm frame before and after, \"steady\": 400; \"still\" where the animal hardly moves", "fewer marks and better ones: marks that jump by some pixels from frame to frame make it tremble. Solve again"),
    "limp": ("marks on frames where this leg stands: the paw flat on the ground right below the shoulder, and the wrist or hock straight above it, with 0.3 when the body hides them. The leg on the other side shows how it does it, half a step earlier", "mark paw, wrist and elbow of this leg while it stands, with 0.3 when the body hides them: the paw below the shoulder, the wrist straight above it. The leg on the other side shows how, half a step earlier"),
    "steps": ("marks on this leg where it is farthest in front and farthest behind, as long a step as the leg on the other side, half a step later. 0.3 when the body hides it", "mark the paw of this leg where it is farthest in front and farthest behind, as long a step as the leg on the other side, half a step later. 0.3 when the body hides it"),
    "crab": ("marks: hip and shoulder of both sides on these frames, so that the chest goes where the animal goes", "mark nose, tail_base and all paws on two or three of these frames, the hidden ones with 0.3: they say which way the body points"),
    "picture": ("look at the frame. Marks where it belongs, or auto.py and pins.py --pins for all frames at once (four legs)", "look at the frame. Correct or add marks. \"hidden\": true where somebody is in front"),
}


class Patient(Body):
    def __init__(self, project):
        super().__init__(project)
        self.project = project
        at = {n: i for i, n in enumerate(self.names)}
        self.at = at
        self.owner = self.I[np.arange(len(self.V)), self.W.argmax(1)]
        if not self.legs:  # a person walks on two
            self.legs = {s + "hip": [at[s + q] for q in WALK] for s in ("L_", "R_") if all(s + q in at for q in WALK)}
            self.toes = {l[-1]: at.get(self.names[l[-1]] + "_end", l[-1]) for l in self.legs.values()}
        self.pairs = [(a, "R_" + a[2:]) for a in self.legs if a[0] == "L" and "R_" + a[2:] in self.legs]
        self.keyed = os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(project)), "poses", "shot")) and "poses" in os.path.basename(os.path.abspath(project))
        self.shot = os.path.isfile(os.path.join(project, "cut.npz")) and os.path.isfile(os.path.join(project, "camera.json"))
        if self.shot:
            cam = Reader(project, "camera")
            self.w, self.h, self.f = cam["width"], cam["height"], cam["focal"]
            self.view = np.linalg.inv(np.array(cam.array("matrix")).reshape(-1, 4, 4))
            self.bits = np.load(os.path.join(project, "cut.npz"))["bits"]
            self.T = min(self.T, len(self.view), len(self.bits))
        # a lighter skin, to draw and to ask what is inside of what
        from mesh import lighter, limbs
        self.own, self.G = lighter(self.V, self.F, 6000, limbs(self.names)[self.owner])
        self.lit = np.stack([self.skin(t)[self.own] for t in range(self.T)])
        self.carry = self.owner[self.own]
        self.lying, self.last_ = np.zeros(self.T, bool), (-1, None)

    def normals(self, X):
        from mesh import normals
        return normals(X, self.G)

    def whole(self, t):
        """The whole skin at this frame. Several pictures of one frame ask for it."""
        if self.last_[0] != t:
            self.last_ = t, self.skin(t)
        return self.last_[1]

    def cut(self, t):
        return np.unpackbits(self.bits[t])[:self.w * self.h].reshape(self.h, self.w)

    def see(self, X, t):
        q = np.c_[X, np.ones(len(X))] @ self.view[t]
        return np.stack([self.w / 2 - self.f * q[:, 0] / q[:, 2], self.h / 2 + self.f * q[:, 1] / q[:, 2]], 1), -q[:, 2]

    def plate(self, t):
        for name in ("plate/plate.%04d.jpg", "plate/plate.%04d.png"):
            im = cv2.imread(os.path.join(self.project, name % (t + 1)))
            if im is not None:
                return im if im.shape[:2] == (self.h, self.w) else cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return np.repeat((self.cut(t) * 90 + 40)[..., None], 3, 2).astype(np.uint8)


# ------------------------------------------------------------------ the examination

class Findings(list):
    def __init__(self, b):
        self.b = b

    def note(self, flags, amount, cure, part, what, least=2, gap=3, strong=1.):
        """what: with one %d for the largest amount. strong: how bad an amount of 1 is."""
        amount = np.asarray(amount, float)
        for a, z in runs(flags, gap):
            if z - a + 1 < least:
                continue
            k = a + int(amount[a:z + 1].argmax())
            name = self.b.names[part] if isinstance(part, (int, np.integer)) else part
            todo = CURE[cure][1 if self.b.keyed else 0].replace("PART", name).replace("FROM", str(a)).replace("TO", str(z))
            self.append(dict([("from", a), ("to", z), ("frame", k), ("part", name), ("name", plain(name)), ("kind", cure), ("what", what % round(float(amount[k])) if "%d" in what else what),
                              ("score", float(amount[k]) * strong * min(1.5, .7 + .06 * (z - a + 1))), ("do", todo)]))


def legs(b, out):
    X, still = b.X[:b.T], b.pos
    down = np.zeros((b.T, len(b.names)), bool)
    for a, z, j in b.contacts:
        down[max(0, a):z + 1, j] = True
    across = {}  # from the right hip to the left one, and the same for the shoulders: also when it lies or rolls
    for l, r in b.pairs:
        p, q = b.legs[l][0], b.legs[r][0]
        across[l] = across[r] = unit(X[:, p] - X[:, q]), unit(still[p] - still[q])

    def hinge(u, v, a):
        """How far v is bent from u around the axis a, with its sign, and how far it leaves that plane."""
        flat = lambda w: w - (w * a).sum(-1, keepdims=True) * a
        p, q = unit(flat(u)), unit(flat(v))
        return np.degrees(np.arctan2((np.cross(p, q) * a).sum(-1), (p * q).sum(-1))), np.degrees(np.arcsin(np.clip(np.abs((unit(v) * a).sum(-1)), 0, 1)))
    trunk = np.array([n.startswith(("pelvis", "spine", "chest")) for n in b.names])
    body = np.flatnonzero(trunk[b.carry])
    low = {}
    for k, line in b.legs.items():  # the skin below elbow and knee
        some = np.flatnonzero(np.isin(b.carry, line[2:] + [b.toes[line[-1]]]))
        low[k] = some[::max(1, len(some) // 260)]
    N0 = b.normals(b.V[b.own])

    def inside(X_, N, some, wall):
        """How deep these points lie inside that part of the skin."""
        if len(some) < 5 or len(wall) < 20:
            return 0.
        d, i = cKDTree(X_[wall]).query(X_[some], 4)
        depth = -((X_[some][:, None] - X_[wall][i]) * N[wall][i]).sum(-1)
        near = np.linalg.norm(X_[some][:, None] - X_[wall][i], axis=-1) < .12 * b.size
        depth = np.where(near, depth, -1).min(1)  # all of the skin around says so
        return float(np.sort(depth)[-max(3, len(depth) // 20)])  # a few points, not one
    rest = {}
    every = range(b.T)
    deep = {}
    for l, r in b.pairs:
        rest[l] = max(inside(b.V[b.own], N0, low[l], low[r]), inside(b.V[b.own], N0, low[r], low[l]))
        deep[l] = np.zeros(b.T)
    into = {k: np.zeros(b.T) for k in low}
    home = {k: inside(b.V[b.own], N0, low[k], body) for k in low}
    for t in every:
        N = b.normals(b.lit[t])
        for l, r in b.pairs:
            deep[l][t] = max(inside(b.lit[t], N, low[l], low[r]), inside(b.lit[t], N, low[r], low[l])) - max(rest[l], 0)
        for k in low:
            into[k][t] = inside(b.lit[t], N, low[k], body) - max(home[k], 0)
    for l, r in b.pairs:
        which = "front legs" if "front" in l else "back legs" if b.kind != "biped" else "legs"
        wide = abs(((still[b.legs[l][0]] - still[b.legs[r][0]]) * b.still).sum()) + 1e-6
        a, z = b.legs[l], b.legs[r]
        own = across[l][0]
        gap = np.minimum(((X[:, a[3]] - X[:, z[3]]) * own).sum(1), ((X[:, a[2]] - X[:, z[2]]) * own).sum(1)) / wide
        out.note(gap < -.35, -gap * 100, "cross", which, "cross (%d%% of the width of the body)", 2, strong=.02)
        out.note(deep[l] > .012 * b.size, deep[l] / b.size * 100, "through", which, "go through each other (%d%% of the length of the body)", 2, strong=.6)
    sprawls = {}
    for k, line in b.legs.items():
        own = across[k][1] if k in across else b.still
        sprawls[k] = max(abs(float(np.degrees(np.arcsin(np.clip(unit(still[line[i + 1]] - still[line[i]]) @ own, -1, 1))))) for i in range(3)) > 32  # a lizard: its legs go out to the side
        out.note(into[k] > .03 * b.size, into[k] / b.size * 100, "belly", line[3], "goes into the body (%d%% of its length)", 2, strong=.3)
        if "front" in k and k in across and not sprawls[k] and "chest" in b.names:  # nobody sees it, and there it is out of the way
            flat = lambda v, a: unit(v - (v * a).sum(-1, keepdims=True) * a)
            wide, hips = across[k][0], X[:, b.names.index("pelvis")]
            ahead = flat(X[:, b.names.index("chest")] - hips, wide)
            under = np.cross(wide, ahead)
            under *= np.sign((under * (X[:, line[0]] - X[:, line[3]])).sum(1).mean() or 1) * -1
            leg = X[:, line[3]] - X[:, line[0]]
            back = -np.degrees(np.arctan2((leg * ahead).sum(1), (leg * under).sum(1)))
            out.note((back > 64) & (back < 150) & ~b.lying, back, "swing", line[3], "lies back along the belly (%d degrees)", 3, strong=.03)
    # ---- feet
    soles = {}
    for k, line in b.legs.items():
        j, e = line[3], b.toes[line[3]]
        foot = np.flatnonzero(np.isin(b.owner, [j, e]))
        if len(foot) < 5:
            continue
        foot = foot[np.argsort(b.V[foot, 1])[:max(5, len(foot) // 6)]]
        hp = np.c_[b.V[foot], np.ones(len(foot))]
        sole = np.zeros((b.T, len(foot)))
        for i in range(b.I.shape[1]):
            sole += b.W[foot, i][None] * np.einsum("vb,tvb->tv", hp, b.M[:b.T][:, b.I[foot, i]][..., 1])
        soles[k] = np.median(sole, 1) - np.median(b.V[foot, 1])
    # the ground of the shot: stairs, a slope, or a camera that drifts. All feet share it, so it is no fault of one foot
    low_ = np.min(list(soles.values()), 0) if soles else np.zeros(b.T)
    floor = np.array([np.sort(low_[max(0, t - 12):t + 13])[:7].mean() for t in every])
    floor = gaussian_filter1d(floor, 6, mode="nearest")
    b.floor = floor
    top = b.names.index("pelvis") if "pelvis" in b.names else 0
    b.lying = X[:, top, 1] - floor < .72 * still[top, 1]  # on its belly or on its side
    level = floor - np.median(floor)  # how high it lies as a whole is no fault
    if np.abs(level).max() > .08 * b.size:
        out.append(dict([("from", 0), ("to", b.T - 1), ("frame", int(np.abs(level).argmax())), ("part", "ground"), ("name", "the ground"), ("kind", "floor"), ("score", .9),
                         ("what", "is not level through the shot: up to %d%% of the length of the body" % round(np.ptp(level) / b.size * 100)),
                         ("do", "stairs or a slope: fine, the paws are judged against the ground around them. A flat floor in the video: the camera drifts. On the video it looks right; tell the person, for a shadow or a floor in Maya")]))
    for k, sole in soles.items():
        line = b.legs[k]
        j, e = line[3], b.toes[line[3]]
        toe, flat0, sole = X[:, e] - X[:, j], still[e] - still[j], sole - floor
        stands = down[:, j]
        if not b.contacts:  # nobody said when it stands: low and slow
            v = np.r_[np.linalg.norm(np.diff(X[:, j], axis=0), axis=1), 0] / b.size
            stands = (sole < sole.min() + .03 * b.size) & (v < .012)
        for a, z in runs(stands, 1):
            if z - a < 3:
                continue
            path = gaussian_filter1d(X[a:z + 1, j][:, [0, 2]], 1., axis=0)
            slide = float(np.linalg.norm(np.ptp(path, axis=0)) / b.size * 100)
            f = np.zeros(b.T, bool)
            f[a:z + 1] = True
            if slide > 2.2:
                out.note(f, f * slide, "slide", j, "slides while it stands (%d%% of the length of the body)", 3, strong=.35)
        out.note(stands & (sole > .03 * b.size), sole / b.size * 100, "ground", j, "floats above the ground while it stands (%d%%)", 3, strong=.3)
        out.note(-sole > .03 * b.size, -sole / b.size * 100, "ground", j, "goes into the ground (%d%%)", 3, strong=.35)
        if np.linalg.norm(flat0) > .01 * b.size:
            tilt = lambda x: np.degrees(np.arcsin(np.clip(unit(x)[..., 1], -1, 1)))
            lean = np.abs(tilt(toe) - tilt(flat0))
            other = next((r if l == k else l for l, r in b.pairs if k in (l, r)), None)
            if other in b.legs and still[j][1] - still[b.legs[other][3]][1] > .035 * b.size:  # this body was made with the foot in the air: the other one says how a foot stands
                o = b.legs[other][3]
                lean = np.abs(tilt(toe) - tilt(still[b.toes[o]] - still[o]))
            out.note(stands & (lean > 30), lean, "sole", j, "stands on its tip or its heel (%d degrees)", 4, strong=.05)
            ahead = np.cross(b.side[:b.T], UP)
            flat = lambda x: unit(x * [1, 0, 1])
            away = angle(flat(toe), flat(ahead))
            out.note(stands & (away > 60) & (np.abs(tilt(toe)) < 50), away, "sole", j, "is turned %d degrees away from the body while it stands", 4, strong=.03)
        # ---- the joints of the leg
        for i, q in ((1, "front_elbow" if "front" in k else "knee"), (2, "front_wrist" if "front" in k else "hock" if b.kind != "biped" else "ankle")):
            u, v, u0, v0 = X[:, line[i]] - X[:, line[i - 1]], X[:, line[i + 1]] - X[:, line[i]], still[line[i]] - still[line[i - 1]], still[line[i + 1]] - still[line[i]]
            bow, bow0 = angle(u, v), float(angle(u0, v0))
            quick = np.r_[0, np.abs(np.diff(bow))]
            if i == 2:
                out.note(~stands & (bow > 128) & ~b.lying, bow, "bend", line[i], "is folded to %d degrees", 3, strong=.03)
            if not sprawls[k] and k in across:
                way, off = hinge(u, v, across[k][0])
                way0, _ = hinge(u0, v0, across[k][1])
                good = off < 50  # else the leg lies out to the side, and this says nothing
                more = np.abs((way - way0 + 180) % 360 - 180)
                if i == 2:
                    out.note(stands & good & (more > 48) & ~b.lying, more, "bend", line[i], "is bent %d degrees more than when it stands still, with weight on it", 3, strong=.045)
                if abs(way0) > 14 and (i == 1 or b.kind != "biped"):
                    wrong = -way * np.sign(way0)
                    out.note(good & (wrong > 32) & (wrong < 150) & (stands | (i != 2) | ("front" not in k)), wrong, "bend", line[i], "is bent the wrong way (%d degrees)", 3, strong=.06)  # a front paw that is lifted hangs down that way
            out.note(quick > 42, quick, "jump", line[i], "snaps by %d degrees in one frame", 1, strong=.03)


def walk(b, out):
    """An animal that walks or trots does the same with its left legs as with its right ones, half a step later, and goes
    where its chest points. The camera sees one side; here the other one is held against it."""
    if b.kind != "quadruped" or "chest" not in b.at or "pelvis" not in b.at:
        return
    X, flat = b.X[:b.T], np.array([1., 0, 1])
    chest, hips = X[:, b.at["chest"]], X[:, b.at["pelvis"]]
    ahead, mid = unit((chest - hips) * flat), gaussian_filter1d((chest + hips) / 2, 5, axis=0, mode="nearest")
    way = np.gradient(mid, axis=0) * flat
    speed = np.linalg.norm(way, axis=1) / b.size
    turn = np.abs(np.gradient(np.unwrap(np.arctan2(way[:, 0], way[:, 2]))))
    walks = (speed > .004) & (np.degrees(turn) < 4) & ~b.lying
    down = np.zeros((b.T, len(b.names)), bool)
    for a, z, j in b.contacts:
        down[max(0, a):z + 1, j] = True
    for a, z in runs(walks, 2):
        if z - a < 20:
            continue
        on = np.zeros(b.T, bool)
        on[a:z + 1] = True
        for l, r in b.pairs:
            did = {}
            for k in (l, r):
                line = b.legs[k]
                bones = sum(np.linalg.norm(X[:, line[i + 1]] - X[:, line[i]], axis=1) for i in range(3))
                full = np.linalg.norm(b.pos[line[3]] - b.pos[line[0]]) / sum(np.linalg.norm(b.pos[line[i + 1]] - b.pos[line[i]]) for i in range(3))
                out_ = np.linalg.norm(X[:, line[3]] - X[:, line[0]], axis=1) / bones / full  # 1: as straight as when it stands still
                reach = ((X[:, line[3]] - X[:, line[0]]) * ahead).sum(1) / b.size
                under = on & (np.abs(reach - np.median(reach[on])) < .08)
                stands = under & down[:, line[3]] if (under & down[:, line[3]]).sum() > 5 else under & (X[:, line[3], 1] < np.percentile(X[on, line[3], 1], 45))
                did[k] = out_, stands, reach, np.ptp(np.percentile(reach[on], [4, 96]))
            p, q = (gaussian_filter1d(did[k][2][on], 2) for k in (l, r))
            if np.corrcoef(p, q)[0, 1] > -.2 or min((np.diff(np.sign(v - np.median(v))) != 0).sum() for v in (p, q)) < 2:
                continue  # a gallop, a leap or a single step: there the two legs do not do the same
            for k, o in ((l, r), (r, l)):
                straight, stands, reach, span = did[k]
                other = did[o]
                if stands.sum() > 5 and other[1].sum() > 5:
                    less = 100 * (np.median(other[0][other[1]]) - straight)
                    if np.median(less[stands]) > 10 and np.median(other[0][other[1]]) > .8:
                        out.note(stands & (less > 7), less, "limp", b.legs[k][3], "carries weight on a bent leg (%d%% shorter than the leg on the other side when that one stands)", 3, 6, strong=.12)
                if span < .55 * other[3] and other[3] > .15:
                    out.note(on, np.where(on, 100 * (1 - span / other[3]), 0), "steps", b.legs[k][3], "takes steps that are %d%% shorter than those of the leg on the other side", 10, strong=.03)
        # Across the picture the way is sure; towards the camera it hangs on the distance, and that is a guess.
        if b.shot:
            right = np.linalg.inv(b.view[a:z + 1])[:, 0, :3]
            across = np.zeros(b.T, bool)
            across[a:z + 1] = np.abs((unit(way[a:z + 1]) * right).sum(1)) > .8
        else:
            across = on
        off = angle(ahead, unit(way))
        back = off > 90  # it walks backwards
        spin = np.degrees(np.abs(np.gradient(gaussian_filter1d(np.unwrap(np.arctan2(ahead[:, 0], ahead[:, 2])), 3))))  # turning on the spot is no walk
        off = gaussian_filter1d(np.where(back, 180 - off, off), 4)
        out.note(on & across & (off > 22) & (spin < 2), off, "crab", "trunk", "goes sideways like a crab: the body points %d degrees away from where it walks", 12, strong=.05)


def trunk(b, out):
    at, R = b.at, b.M[:b.T, :, :3, :3]
    R = R / np.maximum(np.linalg.norm(R, axis=-1, keepdims=True), 1e-9)
    turned = lambda a, c: np.einsum("tab,tcb->tac", R[:, a], R[:, c])  # rows are the axes: how a stands to c
    size = lambda M: np.degrees(np.arccos(np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    if "head" in at and "chest" in at:
        h, c = at["head"], at["chest"]
        rel = size(turned(h, c))
        out.note(rel > 118, rel, "head", h, "is turned %d degrees away from the chest: no neck does that", 3, strong=.03)
        v = np.r_[0, size(np.einsum("tab,tcb->tac", R[1:, h], R[:-1, h]))]
        out.note(v > 26, v, "head", h, "turns %d degrees in one frame", 1, strong=.05)
    if "pelvis" in at and "chest" in at:
        M = turned(at["chest"], at["pelvis"])
        line = unit(b.pos[at["chest"]] - b.pos[at["pelvis"]])
        q = np.stack([M[:, 1, 2] - M[:, 2, 1], M[:, 2, 0] - M[:, 0, 2], M[:, 0, 1] - M[:, 1, 0]], 1)
        twist = np.abs(np.degrees(2 * np.arctan2(np.abs((q * line).sum(1)), 1 + np.trace(M, axis1=1, axis2=2))))
        out.note(twist > 48, twist, "trunk", "chest", "is twisted %d degrees against the hips", 3, strong=.04)


def skin(b, out):
    E = np.unique(np.sort(np.r_[b.G[:, [0, 1]], b.G[:, [1, 2]], b.G[:, [2, 0]]], 1), axis=0)
    X0 = b.V[b.own]
    L0 = np.linalg.norm(X0[E[:, 0]] - X0[E[:, 1]], axis=1)
    L0 = np.maximum(L0, .7 * np.median(L0))
    parts = {}
    for t in range(b.T):
        long = np.linalg.norm(b.lit[t][E[:, 0]] - b.lit[t][E[:, 1]], axis=1) / L0
        bad = np.flatnonzero(long > 4.)
        for j, n in zip(*np.unique(b.carry[E[bad, 0]], return_counts=True)):
            if n >= 8:
                parts.setdefault(int(j), np.zeros(b.T))[t] = np.percentile(long[bad][b.carry[E[bad, 0]] == j], 80)
    for j, a in parts.items():
        out.note(a > 0, a * 100, "skin", j, "stretches or tears its skin (%d%%)", 2, strong=.004)


def wrung(b, out):
    """A leg that is turned too far about its own length gets thin, like a cloth that somebody wrings. How thick every piece of a leg is
    around its bone, against the model. A leg that is only bent far gets flat there as well: that is no fault of the motion."""
    def twist(a, c, along):
        q = Rotation.from_matrix(np.einsum("tab,tcb->tac", b.M[:b.T, a, :3, :3], b.M[:b.T, c, :3, :3])).as_quat()
        return np.degrees(2 * np.arctan2(np.abs(q[:, :3] @ along), np.abs(q[:, 3])))
    for line in b.legs.values():
        for h, i, j in zip(line, line[1:], line[2:]):
            k = np.flatnonzero(b.owner == i)
            if len(k) < 60:
                continue
            k = k[np.linspace(0, len(k) - 1, min(len(k), 600)).astype(int)]
            x0, along = b.V[k], unit(b.pos[j] - b.pos[i])
            how = lambda x, u: np.median(np.linalg.norm((x - x.mean(0)) - ((x - x.mean(0)) * u).sum(1, keepdims=True) * u, axis=1))  # around the middle of the skin: a joint need not lie there
            thick, now = max(how(x0, along), 1e-9), np.zeros(b.T)
            for t in range(b.T):
                x = np.einsum("vk,vkc->vc", b.W[k], np.einsum("vb,vkbc->vkc", np.c_[x0, np.ones(len(k))], b.M[t][b.I[k]])[..., :3])
                now[t] = how(x, unit(b.X[t, j] - b.X[t, i]))
            thin, turned = 100 * (1 - now / thick), np.maximum(twist(i, j, along), twist(h, i, unit(b.pos[i] - b.pos[h])))
            out.note((thin > 24) & (turned > 60), thin, "wrung", i, "is wrung like a cloth: %d%% thinner than the model", 1, 3, strong=.09)


def crumpled(b, out):
    """ActionMesh knows how a leg moves better than any outline. One that is folded much more than there was squeezed into the picture."""
    import pickle
    file = os.path.join(b.project, "solved.pkl")
    if b.keyed or not b.shot or not os.path.isfile(file):
        return
    rig = pickle.load(open(file, "rb"))
    if len(rig.P) < b.T:
        return
    for top, line in b.legs.items():
        names = [b.names[j] for j in line]
        if not all(n in rig.names for n in names):
            continue

        def straight(X, q):
            return np.linalg.norm(X[:, q[-1]] - X[:, q[0]], axis=1) / np.maximum(sum(np.linalg.norm(X[:, c] - X[:, a], axis=1) for a, c in zip(q, q[1:])), 1e-9)
        less = 100 * gaussian_filter1d(straight(np.asarray(rig.P, float)[:b.T], [rig.names.index(n) for n in names]) - straight(b.X, line), 1.5, mode="nearest")
        out.note((less > 14) & ~b.lying, less, "bend", names[-1], "sits on a crumpled leg: %d%% shorter from top to paw than ActionMesh had it", 4, 4, strong=.12)
        # out to the side of the body: through the camera that can look right, and only from above one sees it
        other = {"L": "R", "R": "L"}.get(names[0][0], "") + names[0][1:]
        if other in b.at and other in rig.names and len(line) > 2:
            def aside(X, at):
                out_, leg = X[:, at(names[0])] - X[:, at(other)], X[:, at(names[2])] - X[:, at(names[0])]
                return np.degrees(np.arcsin(np.clip((out_ * leg).sum(1) / np.maximum(np.linalg.norm(out_, axis=1) * np.linalg.norm(leg, axis=1), 1e-9), -1, 1)))
            was, now = aside(np.asarray(rig.P, float)[:b.T], rig.names.index), gaussian_filter1d(aside(b.X[:b.T], b.names.index), 1., mode="nearest")
            more = now - np.maximum(30., maximum_filter1d(was, 13, mode="nearest"))
            out.note(more > 15, now, "splay", names[-1], "sticks out to the side by %d degrees, and ActionMesh did not have that: look from above", 3, 4, strong=.08)


def shake(b, out):
    window = lambda q, n: np.convolve(q, np.ones(n), "same")
    ends = [j for j, n in enumerate(b.names) if n in ("head", "chest", "pelvis") or n.endswith(("paw", "ball", "wrist"))]
    for j in ends:
        x = b.X[:b.T, j] / b.size * 100
        fast = np.linalg.norm(x - gaussian_filter1d(x, 1.4, axis=0), axis=1)
        flips = np.r_[False, (np.diff(x, axis=0)[1:] * np.diff(x, axis=0)[:-1]).sum(1) < 0, False]  # there and back again
        flips = window(flips.astype(float), 7) >= 3.5  # again and again: a step turns round once
        rough = gaussian_filter1d(fast * flips, 1.5)
        out.note(rough > .14, rough * 100, "shake", j, "trembles", 6, strong=.05)


def own_place(z, rig, j, at, tracked, f, much, T):
    """SuperAnimal has its own idea of where a knee or an elbow is, the same on every frame. The place on the body, up to `much` away from `at`, that fits what it sees best."""
    pos, ts = np.asarray(rig.pos, float)[j], [t for t in map(int, tracked) if t < T]
    if len(ts) < 12:
        return at
    d = np.zeros(3)
    for _ in range(8):
        A, y = [np.eye(3) / much * 2.], [-d / much * 2.]
        for t in ts:
            M = z["cam_R"][t] @ z["R"][t, j]
            q = M @ (at + d - pos) + z["cam_R"][t] @ z["P"][t, j] + z["cam_t"][t]
            J = np.array([[1, 0, -q[0] / q[2]], [0, 1, -q[1] / q[2]]]) @ M  # in the unit of the rig, at the distance of the animal
            e = (np.array(tracked[str(t)]) - f["mid"]) / f["f"] * q[2] - q[:2]
            w = 1 / np.sqrt(1 + (np.linalg.norm(e) / (.5 * much)) ** 2) / much / np.sqrt(len(ts) / 12)
            A.append(J * w)
            y.append(e * w)
        d = d + np.linalg.lstsq(np.concatenate(A), np.concatenate(y), rcond=None)[0]
    return at + d


def eyes(b, out):
    """SuperAnimal looks where head and paws are in the video. Where the rig is somewhere else, one of the two is wrong."""
    import auto
    import models
    weights = models.path("animal")
    if b.kind != "quadruped" or not b.shot or not weights or not os.path.isfile(weights) or not os.path.isdir(os.path.join(b.project, "plate")):
        return
    kept = os.path.join(b.project, "seen.npz")
    if os.path.isfile(kept):
        found = np.load(kept)["found"]
    else:
        say("looking where the head and the paws are in the video (SuperAnimal)")
        found = auto.seen(b.project, weights, lambda m: None)
        np.savez(kept, found=found)
    try:
        given = auto.pins(b.project, found, lambda *a: None)
    except (KeyError, ValueError, IndexError) as error:
        return say("no look at the video: %s" % error)
    import pickle
    z, rig = np.load(os.path.join(b.project, "match.npz")), pickle.load(open(os.path.join(b.project, "solved.pkl"), "rb"))
    by = {}
    for p in given:  # how far the rig is from there, in the picture
        part, j = p["name"].replace("auto_", ""), rig.names.index(p["joint"])
        if p["joint"].endswith("hip"):  # what it calls a thigh is somewhere on a broad patch of fur: no measure for a joint
            continue
        off, at = by.setdefault("head" if part in auto.HEAD else p["joint"], np.zeros(b.T)), np.array(p["at"], float)
        if part not in auto.HEAD:
            at = own_place(z, rig, j, at, p["tracked"], dict(f=float(z["f"]), mid=np.array([b.w / 2, b.h / 2])), (.08 if p["joint"].endswith("hip") else .035) * b.size, b.T)
        for t, xy in p["tracked"].items():
            t = int(t)
            if t < b.T:
                q = z["cam_R"][t] @ (z["R"][t, j] @ (at - np.asarray(rig.pos)[j]) + z["P"][t, j]) + z["cam_t"][t]
                look = b.see(b.lit[t][::40], t)[0]
                off[t] = max(off[t], np.linalg.norm(q[:2] / q[2] * float(z["f"]) + [b.w / 2, b.h / 2] - xy) / max(np.ptp(look, axis=0).max(), 1) * 100)
    for name, off in by.items():
        out.note(off > 6., off, "head" if name.startswith(("head", "neck")) else "picture", name, "is %d%% of its length away from where SuperAnimal sees it in the video. It can be wrong too: compare with the video", 3, 6, strong=.17)


def overlap(b):
    """How much the rig and the cut-out have in common, on every frame. 1 is all of it; fur and a tail keep the best rigs at .84 to .88."""
    r, out = min(1., 640 / b.w), np.full(b.T, np.nan)
    w, h = int(round(b.w * r)), int(round(b.h * r))
    for t in range(b.T):
        m = cv2.resize(b.cut(t), (w, h), interpolation=cv2.INTER_NEAREST)
        u = (b.see(b.lit[t], t)[0] * r).astype(int)
        on = (u >= 0).all(1) & (u[:, 0] < w) & (u[:, 1] < h)
        a = np.zeros((h, w), np.uint8)
        a[u[on, 1], u[on, 0]] = 1
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        if m.any():
            out[t] = (a & m).sum() / max((a | m).sum(), 1)
    out[b.hidden] = np.nan
    return out


def picture(b, out):
    """How much of the outline fits."""
    import check
    area = np.array([b.cut(t)[::4, ::4].sum() for t in range(b.T)], float)
    size = np.array([cv2.contourArea(cv2.convexHull(np.round(b.see(b.lit[t], t)[0]).astype(np.float32))) / 16 for t in range(b.T)])
    share = area / np.maximum(size, 1)
    b.hidden = share < .4 * np.median(share)  # somebody is in front, or the cut-out lost it: nothing to compare with
    for a, z in runs(b.hidden, 2):
        out.append(dict([("from", a), ("to", z), ("frame", (a + z) // 2), ("part", "cut-out"), ("name", "the cut-out"), ("kind", "hidden"), ("score", .6), ("what", "is empty or much too small here"),
                         ("do", "somebody stands in front, or the cut-out failed: look at the frame. The motion here is a guess, no fault of the rig")]))
    off = []
    for p in check.check(b.project):
        if p["what"] == "off the picture":
            if not b.hidden[p["frame"]]:
                off.append(p)
            continue
        if p["what"] == "goes into the ground" and b.legs:
            continue  # judged above, against the ground of the shot
        if "to the side" in p["what"] and b.lying[p["frame"]]:
            continue  # it lies: its legs lie anywhere
        kind = {"off the picture": "picture", "jumps": "jump", "slides on the ground": "slide", "goes into the ground": "ground"}.get(p["what"], "head" if p["part"] == "head" else "bend" if "to the side" in p["what"] else "trunk")
        out.append(dict(p, kind=kind, do=CURE[kind][1 if b.keyed else 0].replace("PART", p["part"]).replace("FROM", str(p["from"])).replace("TO", str(p["to"])), score=min(float(p["score"]), 9.) * .6))
    while off:  # many parts at once is one fault: the place or the turn of the whole body
        p = off[0]
        same = [q for q in off if abs(q["frame"] - p["frame"]) <= 6]
        off = [q for q in off if q not in same]
        whole = len(same) > 2
        out.append(dict([("from", min(q["from"] for q in same)), ("to", max(q["to"] for q in same)), ("frame", p["frame"]), ("part", "body" if whole else p["part"]), ("name", "the whole body" if whole else p["name"]), ("kind", "picture"),
                         ("what", "is somewhere else than in the video" if whole else "is off the outline in the video"), ("score", min(float(p["score"]), 9.) * .6 + (1.5 if whole else 0)),
                         ("do", ("is it turned the wrong way round, or left and right swapped? " if whole else "") + CURE["picture"][1 if b.keyed else 0])]))


# ------------------------------------------------------------------ pictures

def paint(b, im, q, z, X, eye, light, fine):
    """The whole mesh, not the light one of the examination: that one has holes, and a good rig would look broken."""
    side = np.array([0 if n[:2] not in ("L_", "R_") else 1 if n[0] == "L" else 2 for n in b.names])[b.owner]
    # left: blue, right: red, like the controls in Maya. One look says which leg is which
    colour = np.array([[205, 214, 222], [205, 180, 147], [135, 150, 222]], np.float32)[side]
    return drawing.draw(im, q, z, X, b.F, colour, eye, np.asarray(light, float), fine)


def on_video(b, t, box, size, fine=1.5):
    """The video and the rig on it, cut to this window."""
    x0, y0, z = box
    A = np.array([[1 / z, 0, -x0 / z], [0, 1 / z, -y0 / z]])
    c = cv2.warpAffine(b.plate(t), A, size, flags=cv2.INTER_AREA if z > 1 else cv2.INTER_CUBIC)
    X = b.whole(t)
    q, deep = b.see(X, t)
    eye = unit(np.linalg.inv(b.view[t])[3, :3] - X.mean(0))
    im = paint(b, c, (q - [x0, y0]) / z, deep, X, eye, eye + [0, .6, 0], fine)
    return c, im


def window(b, t, size, room=1.45):
    q, _ = b.see(b.lit[t], t)
    ys, xs = np.nonzero(b.cut(t)[::4, ::4])
    lo, hi = q.min(0), q.max(0)
    if len(xs) > 20:
        lo, hi = np.minimum(lo, [xs.min() * 4, ys.min() * 4]), np.maximum(hi, [xs.max() * 4, ys.max() * 4])
    lo, hi = np.maximum(lo, [-.2 * b.w, -.2 * b.h]), np.minimum(hi, [1.2 * b.w, 1.2 * b.h])
    z = max((hi[0] - lo[0]) / size[0], (hi[1] - lo[1]) / size[1], .2) * room
    mid = (lo + hi) / 2
    return mid[0] - z * size[0] / 2, mid[1] - z * size[1] / 2, z


def free(b, t, way, size, scale=None, fine=1.5):
    """The rig without the video, seen from `way`: front, side, other side, top."""
    side, ahead = b.side[t], np.cross(b.side[t], UP)
    v = unit(dict(front=ahead + .08 * UP, behind=-ahead + .08 * UP, side=side + .06 * UP, other=-side + .06 * UP, top=UP + 1e-3 * ahead, above=UP, half=ahead + .8 * side + .35 * UP)[way])
    right = unit(-side) if way == "top" else unit(ahead) if way == "above" else unit(np.cross(UP, v))
    A = np.stack([right, np.cross(v, right), v])
    X = b.whole(t)
    mid = (X.min(0) + X.max(0)) / 2
    p = (X - mid) @ A.T
    s = scale or .86 * min(size[0] / max(np.ptp(p[:, 0]), 1e-6), size[1] / max(np.ptp(p[:, 1]), 1e-6))
    place = lambda y: np.stack([size[0] / 2 + ((y - mid) @ A.T)[..., 0] * s, size[1] / 2 - ((y - mid) @ A.T)[..., 1] * s], -1)
    q, im = place(X), np.full((size[1], size[0], 3), 30, np.uint8)
    if way not in ("top", "above"):  # the ground
        g = int(np.clip(place(np.array([mid[0], 0., mid[2]]))[1], 0, size[1] - 1))
        im[g:] = 46
        cv2.line(im, (0, g), (size[0], g), (110, 110, 110), 1)
    return paint(b, im, q, -p[:, 2], X, v, np.array([-.45, .6, .65]) @ A, fine)


def write(im, text, at, size=.5, colour=(90, 220, 255)):
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)):
        cv2.putText(im, text, (at[0] + dx, at[1] + dy), 0, size, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(im, text, at, 0, size, colour, 1, cv2.LINE_AA)


def sheet(b, found, path, most=8):
    rows, size = [], (400, 270)
    some = []
    for p in found:  # one picture for one moment, all that is wrong there in its title
        same = next((q for q in some if abs(q["frame"] - p["frame"]) <= 2), None)
        if same:
            if len(same["what"]) < 70:
                same["what"] += ", %s %s" % (p["name"], p["what"].split(" (")[0])
        elif len(some) < most and p["kind"] not in ("hidden", "floor"):
            some.append(dict(p))
    for t in np.linspace(0, b.T - 1, most + 2).round().astype(int)[1:-1]:  # few faults: the rest of the shot, to look at all the same
        if len(some) < most and all(abs(int(t) - p["frame"]) > 3 for p in some):
            some = some + [dict(frame=int(t), name="", what="")]
    for p in some:
        t = p["frame"]
        tiles = list(on_video(b, t, window(b, t, size), size)) if b.shot else []
        tiles += [free(b, t, w, size) for w in ("front", "side", "top")]
        im = np.hstack(tiles)
        write(im, "frame %d  %s %s" % (t, p["name"], p["what"]), (10, 24), .62)
        rows.append(im)
    im = np.vstack(rows)
    for k, word in enumerate((["the video", "the rig on it"] if b.shot else []) + ["from its front", "its left side", "from above"]):
        write(im, word, (k * size[0] + 10, size[1] - 10), .45, (210, 210, 210))
    cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 92])


def hidden_side(b):
    """On every frame, the side of the animal that the camera does not see: there nobody notices a fault."""
    eye = np.linalg.inv(b.view[:b.T])[:, 3, :3]
    left = ((eye - (b.lit[:b.T].min(1) + b.lit[:b.T].max(1)) / 2) * b.side[:b.T]).sum(1) > 0
    return np.where(uniform_filter1d(left.astype(float), 41, mode="nearest") > .5, "other", "side")


def film(b, path, found=()):
    if not b.shot:
        return None
    hidden = hidden_side(b)
    size = (640, 400)
    fps = Reader(b.project, "camera").data.get("fps", 24.)
    boxes = np.array([window(b, t, size, 1.35) for t in range(b.T)])  # follows calmly
    mid = np.stack([boxes[:, 0] + boxes[:, 2] * size[0] / 2, boxes[:, 1] + boxes[:, 2] * size[1] / 2, boxes[:, 2]], 1)
    mid = gaussian_filter1d(mid, 8, axis=0, mode="nearest")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size[0] * 3, size[1] * 2))
    s = .8 * size[0] / max(np.ptp(b.lit[t], axis=0).max() for t in range(0, b.T, 4))
    for t in range(b.T):
        x, y, z = mid[t]
        c, r = on_video(b, t, (x - z * size[0] / 2, y - z * size[1] / 2, z), size)
        im = np.vstack([np.hstack([c, r, free(b, t, hidden[t], size, s)]), np.hstack([free(b, t, w, size, s) for w in ("front", "above", "behind")])])
        for k, word in enumerate(("your video", "the rig on it", "its %s side, hidden in your video" % ("right" if hidden[t] == "other" else "left"), "from its front", "from above", "from behind")):
            write(im, word, (12 + k % 3 * size[0], 24 + k // 3 * size[1]), .55, (230, 230, 230))
        write(im, "frame %d" % t, (size[0] - 100, 24), .5)
        out.write(im)
    out.release()
    return path


def examine(project, look=True, movie=True):
    b = Patient(project)
    found = Findings(b)
    if b.legs:
        legs(b, found)
        walk(b, found)
        crumpled(b, found)
        wrung(b, found)
    trunk(b, found)
    skin(b, found)
    shake(b, found)
    if b.shot:
        picture(b, found)
        if look:
            eyes(b, found)
    kept = []
    for p in sorted(found, key=lambda p: -p["score"]):  # one line for one fault
        if not any(p["kind"] == q["kind"] and p["part"] == q["part"] and p["from"] <= q["to"] + 3 and q["from"] <= p["to"] + 3 for q in kept):
            kept.append({k: (v if isinstance(v, (str, int)) else round(float(v), 2)) for k, v in p.items() if k != "tip"})
    kept = [p for p in kept if p["score"] > .5]
    if b.shot and not b.hidden.all():
        o = overlap(b)
        middle, worst = np.nanmedian(o), int(np.nanargmin(o))  # the middle one: where somebody walks in front, a frame says nothing
        say("The rig and the cut-out overlap by %.0f%%, and by %.0f%% on the weakest frame, %d.%s" % (100 * middle, 100 * o[worst], worst, "" if middle > .82 else
            " That is not good yet, whatever the list says: a good fit has 84% or more, a thin animal or a lizard has less. LOOK at the paws on the video, they can be beside the real ones. "
            "Does no pose fit? Then the body has other proportions than the animal: a new body, or key poses"))
    json.dump(kept, open(os.path.join(project, "doctor.json"), "w", encoding="utf-8"), indent=1)
    sheet(b, kept, os.path.join(project, "doctor.jpg"))
    if b.shot:
        import bones
        frames = sorted(set([p["frame"] for p in kept if p["kind"] not in ("floor", "skin")][:8] + [int(t) for t in np.linspace(0, b.T - 1, 4)]))
        bones.draw(b, frames, os.path.join(project, "bones.jpg"), bones.marks_of(project))
    return kept, film(b, os.path.join(project, "compare.mp4"), kept) if movie else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--no-film", dest="film", action="store_false")
    ap.add_argument("--no-eyes", dest="eyes", action="store_false")
    a = ap.parse_args()
    kept, movie = examine(a.project, a.eyes, a.film)
    for k, p in enumerate(kept[:20], 1):
        say("%2d. frames %d-%d, worst %d: %s %s  (%.1f)" % (k, p["from"], p["to"], p["frame"], p["name"], p["what"], p["score"]))
        say("      %s" % p["do"])
    if len(kept) > 20:
        say("... and %d smaller ones, in doctor.json" % (len(kept) - 20))
    say("%d faults to look at. A fault that the video shows too is none." % len(kept) if kept else "No fault that can be measured. Now use your eyes.")
    say("Frames count from 0 here, like the marks. In Maya the shot begins where the time range of the person begins, mostly at frame 1 or 1000: `build` says the first frame. Add that when you name a frame to the person.")
    say("LOOK at %s" % os.path.join(a.project, "doctor.jpg").replace("\\", "/"))
    if os.path.isfile(os.path.join(a.project, "bones.jpg")):
        say("LOOK at %s: the bones over the video, and the marks. A knee where the hock should be, or left for right, is plain to see there. Other frames: python tools/bones.py --project %s --frames 8,20,31" % (os.path.join(a.project, "bones.jpg").replace("\\", "/"), a.project.replace("\\", "/")))
    if movie:
        say("Show the person: %s" % movie.replace("\\", "/"))
