"""A new body for a motion: the mesh of ActionMesh is thrown away, only the way it moved stays.

Both meshes get their joints. Every bone of the clean model is turned to where the same bone of the old one pointed, frame after
frame, and its feet are put where the old feet were. The clean model is not bent and not melted: it moves on its own skin weights.

    python body.py --mesh animated.glb --clean dog.glb --type quadruped        repaired.npz next to animated.glb takes its place
    python body.py --onto izanagi_animated --clean dog.glb --out izanagi_new_body      the same for a rig that was locked to its footage first. An animal on
                                                                               four legs takes the animation of ActionMesh as it is: retarget.py
    python body.py --keep animated.glb --name "lean dog" --type quadruped      a good mesh goes on the shelf, for the next time
    python body.py --shelf                                                     what is there"""
import argparse
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
sys.path.insert(0, SCRIPTS)
from izanagi.solver.glb import load_animated_glb
from izanagi.solver.rig import exp_map
from izanagi.solver.volume import weld

TRUNK = ("pelvis", "spine", "chest", "scapula", "clavicle", "coxa")
say = lambda m: print(m, flush=True)


def shelf():
    """The folders with good bodies: the ones that came with IZANAGI, and the ones that a person kept."""
    return [os.path.join(os.path.dirname(HERE), "bodies"), os.environ.get("IZANAGI_BODIES") or os.path.join(os.path.expanduser("~"), ".izanagi", "bodies")]


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


class Body:
    """A mesh with its joints, its weights and its motion, in the space of its file."""

    def __init__(self, names, parent, pos, left, weights, V, F, R=None, P=None, kind="", fps=24., scale=1.):
        self.names, self.parent, self.pos, self.left, self.weights = list(names), list(parent), np.asarray(pos, float), np.asarray(left, float), np.asarray(weights, float)
        self.V, self.F, self.R, self.P, self.kind, self.fps = np.asarray(V, float), np.asarray(F), R, P, str(kind), float(fps)
        self.at = {n: i for i, n in enumerate(self.names)}
        self.children = [[c for c, p in enumerate(self.parent) if p == j] for j in range(len(self.names))]

    def save(self, path, moving=False):
        more = dict(R=self.R, P=self.P, fps=self.fps) if moving else {}
        np.savez_compressed(path, **more, names=self.names, parent=self.parent, pos=self.pos.astype(np.float32), left=self.left, weights=np.round(self.weights, 3).astype(np.float16),
                            V=self.V.astype(np.float32), F=self.F.astype(np.int32), kind=self.kind)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        w = d["weights"].astype(float)
        return cls([str(n) for n in d["names"]], d["parent"].tolist(), d["pos"], d["left"], w / np.maximum(w.sum(1, keepdims=True), 1e-9), d["V"], d["F"],
                   *((d["R"], d["P"]) if "R" in d else (None, None)), kind=str(d["kind"]), fps=d["fps"] if "fps" in d else 24.)


def of_project(project, source=None):
    """The body of a rig that was made already."""
    from izanagi.solver.__main__ import _load
    info = json.load(open(os.path.join(project, "mesh.json")))
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    anim, V, F, seam, *_ = _load(source or info["source"], info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
    level, scale, offset = np.eye(3) if info.get("level") is None else np.asarray(info["level"], float), info["scale"], np.asarray(info["offset"])
    back = lambda x: (x / scale - offset) @ level
    kind = json.load(open(os.path.join(project, "skeleton.json")))["type"]
    V, F, W = _fine(anim, V, F, seam, rig.weights)
    return Body(rig.names, rig.parent, back(rig.pos), level.T @ rig.left, W, V @ level, F, level.T @ rig.R @ level, back(rig.P), kind, anim.fps)


def _fine(anim, V, F, seam, W):
    """The solver joins points that lie close together. That leaves edges with three faces, which Maya's Retopologize refuses: back to the points of the file."""
    X, G, own = weld(np.asarray(anim.rest, float), np.asarray(anim.faces), 1e-6)
    G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]
    return X, G, W[seam[np.unique(own, return_index=True)[1]]]


def read(path, kind="auto", motion=True, log=say):
    """The joints and weights of a mesh: found like those of every other one."""
    with tempfile.TemporaryDirectory() as folder:
        source = path
        anim = load_animated_glb(path) if motion else load_animated_glb(path, still=1)
        if anim.num_frames < 2 or not motion:  # a model that stands still: its shape alone says where the joints are
            source = os.path.join(folder, "still.npz")
            from mesh import whole
            V, F = whole(*weld(np.asarray(anim.rest, float), np.asarray(anim.faces), 1e-5)[:2])  # without the scraps that float around a model from a photo
            np.savez(source, rest=V.astype(np.float32), faces=F, fps=24., frames=np.repeat(V[None].astype(np.float32), 2, 0))
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([SCRIPTS] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
        flags = dict(creationflags=0x08000000) if os.name == "nt" else {}
        out = os.path.join(folder, "rig")
        for command in (["detect", "--glb", source, "--project", out, "--type", kind, "--height", "100"], ["bind", "--project", out]):
            run = subprocess.Popen([sys.executable, "-u", "-m", "izanagi.solver"] + command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **flags)
            tail = []
            for line in iter(run.stdout.readline, b""):
                tail.append(line.decode("utf-8", "replace").rstrip())
                if "[IZANAGI]" in tail[-1] and "Done" not in tail[-1]:
                    log(tail[-1].replace("[IZANAGI] ", "  "))
            if run.wait():
                raise SystemExit("\n".join(tail[-12:]))
        body = of_project(out, source)
    if not motion:
        body.R = body.P = None
    return body


def whole_turn(old, new):
    """How the body of `new` turns to lie like that of `old`."""
    last = [n for n in new.names if n in old.at][-1]
    return basis(_bone(old, "pelvis", "head" if "head" in old.at and "head" in new.at else last), old.left) @ basis(_bone(new, "pelvis", "head" if "head" in old.at and "head" in new.at else last), new.left).T


def basis(d, left):
    side = unit(left - d * (left @ d))
    return np.stack([d, side, np.cross(d, side)], 1)


def _bone(b, a, c):
    return unit(b.pos[b.at[c]] - b.pos[b.at[a]])


def _nose(b):
    """Which way the face points: from the skull to the point of the head that is furthest from it, between the ears. The joint at the
    end of the head is found by rule, and on a melted head, or one that looks down, it may sit on the forehead."""
    if b.kind not in ("quadruped", "dinosaur", "bird") or not all(n in b.at for n in ("head", "pelvis")) or len(b.V) < 100:
        return None
    j = b.at["head"]
    head, back = b.pos[j], b.pos[b.parent[j]]
    X = b.V[b.weights[:, j] > .5] - head
    if len(X) < 50:
        return None
    size = np.percentile(np.linalg.norm(X, axis=1), 95)
    ok = (np.abs(X @ unit(b.left)) < .3 * size) & (X @ unit(head - back) > -.25 * size)
    if ok.sum() < 30:
        return None
    X = X[ok]
    r = np.linalg.norm(X, axis=1)
    return unit(X[r > np.percentile(r, 97)].mean(0))


def _back(b):
    """Which way the trunk points: along the skin of the back, from the hips to the withers. The joints inside may lie high in the one and low in the other."""
    if b.kind not in ("quadruped", "dinosaur") or len(b.V) < 100 or not all(n in b.at for n in ("pelvis", "head")):
        return None
    ahead = (b.pos[b.at["head"]] - b.pos[b.at["pelvis"]]) * [1, 0, 1]
    ahead = unit(ahead - unit(b.left) * (unit(b.left) @ ahead) * [1, 0, 1])
    X = b.V[b.weights[:, [j for j, n in enumerate(b.names) if n.startswith(("pelvis", "spine", "chest"))]].sum(1) > .8]
    if len(X) < 200:
        return None
    X = X - X.mean(0)
    a, line = X @ ahead, []
    for q in np.linspace(np.percentile(a, 10), np.percentile(a, 90), 14):
        near = np.abs(a - q) < .04 * np.ptp(a)
        if near.sum() > 5:
            line.append((q, np.percentile(X[near, 1], 97)))
    slope = np.polyfit(*np.array(line).T, 1)[0]
    return unit(ahead + slope * np.array([0, 1., 0]))


def _with_neck(b, n):
    """Which line a bone of the trunk goes with: a hump in the back of the old mesh is no reason to bend the back of the new one."""
    neck = next((k for k in ("neck_01", "neck", "head") if k in b.at), None)
    if n.startswith(TRUNK) or n[2:].startswith(TRUNK):
        return ("pelvis", neck) if "pelvis" in b.at and neck else None
    if n.startswith("neck") and "head" in b.at and neck != "head":
        return neck, "head"
    return None


def _head(b):
    """The skin of the head, with its ears and its jaw."""
    j = b.at["head"]
    return b.V[b.weights[:, [k for k in range(len(b.names)) if _under(b, k, j)]].sum(1) > .5]


def _face_on_face(old, new, start):
    """(turn, size, how far apart): the head of `new` laid on the head of `old`. `start`: how the whole body turns. In the first frame of a shot the head
    may look to the side, so that no rule about the middle of the body finds the nose."""
    from scipy.spatial import cKDTree
    if old.kind == "spider" or not all("head" in b.at and len(b.V) > 500 for b in (old, new)):
        return None
    Q, P = _head(old), _head(new)
    if min(len(P), len(Q)) < 300:
        return None
    r = np.random.default_rng(0)
    Q, P = (X[r.choice(len(X), min(len(X), 2400), replace=False)] - X.mean(0) for X in (Q, P))
    big = np.sqrt((Q ** 2).sum(1).mean())
    ratio = big / np.sqrt((P ** 2).sum(1).mean())

    def lay(R, s, t, rounds, P, Q, tree, sized):
        for _ in range(rounds):
            Y = s * P @ R.T + t
            a, b = tree.query(Y)[1], cKDTree(Y).query(Q)[1]
            A, B = np.r_[P, P[b]], np.r_[Q[a], Q]
            d = np.linalg.norm(np.r_[Y, Y[b]] - B, axis=1)
            w = (d <= np.percentile(d, 85)).astype(float)[:, None]
            ma, mb = (w * A).sum(0) / w.sum(), (w * B).sum(0) / w.sum()
            u, e, v = np.linalg.svd((w * (B - mb)).T @ (A - ma))
            k = np.array([1, 1, np.sign(np.linalg.det(u @ v))])
            R = (u * k) @ v
            s = float(np.clip((e * k).sum() / (w * (A - ma) ** 2).sum(), .75 * ratio, 1.33 * ratio)) if sized else s
            t = mb - s * R @ ma
        Y = s * P @ R.T + t
        a, b = np.sort(tree.query(Y)[0]), np.sort(cKDTree(Y).query(Q)[0])
        return .5 * (a[:int(.85 * len(a))].mean() + b[:int(.85 * len(b))].mean()), R, s, t
    few, tries = cKDTree(Q[:500]), []
    for yaw in range(-75, 76, 15):
        for nod in (-30, 0, 30):
            R = exp_map(np.array([[0, np.radians(yaw), 0]]))[0] @ exp_map(np.radians(nod) * np.asarray(old.left, float)[None])[0] @ start
            tries.append((*lay(R, ratio, np.zeros(3), 10, P[:500], Q[:500], few, False), len(tries)))
    tries.sort(key=lambda a: (a[0], a[4]))
    tree = cKDTree(Q)
    ends = [lay(R, s, t, 40, P, Q, tree, True) for _, R, s, t, _ in tries[:5]]
    faces = _nose(old), _nose(new)
    if all(f is not None for f in faces):  # a melted lump fits a head any way round: unless they are the same head, the joints have to say about the same
        rule = basis(faces[0], old.left) @ basis(faces[1], new.left).T
        ends.append(lay(rule, ratio, np.zeros(3), 40, P, Q, tree, True))
        apart = lambda R: np.degrees(np.arccos(np.clip((np.trace(R.T @ rule) - 1) / 2, -1, 1)))
        ends = [e for e in ends if apart(e[1]) < 50 or e[0] < .04 * big]
        if not ends:
            return None
    off, R, s, _ = min(ends, key=lambda a: a[0])
    return R, s, off / big


def _long(b, line):
    return sum(np.linalg.norm(b.pos[b.at[q]] - b.pos[b.at[p]]) for p, q in zip(line, line[1:]))


def _size(old, new):
    """How much larger the old animal is, by the bones of its legs and its trunk."""
    pairs = [(np.linalg.norm(old.pos[old.at[n]] - old.pos[old.at[new.names[new.parent[j]]]]), np.linalg.norm(new.pos[j] - new.pos[new.parent[j]]))
             for j, n in enumerate(new.names) if new.parent[j] >= 0 and n in old.at and new.names[new.parent[j]] in old.at and not re.search("end|head|ear|coxa|scapula|tail|palp", n)]
    a, c = np.array(pairs).T
    return (a * c).sum() / (c * c).sum()


def shaped(new, old, head=None, log=say):
    """`new` with the proportions of the animal in the footage: the trunk, the neck, the legs and the tail as long as there, the head as large. The same
    animal in two videos of an AI is never built quite the same, and one that is too short does not cover the picture. Its own forms and details stay."""
    if new.kind not in ("quadruped", "dinosaur"):
        return new
    s, J = _size(old, new), len(new.names)
    ratio, wide = np.ones(J), np.ones(J)
    said, keep = [], lambda r, most=1.35: float(np.clip(r, 1 / most, most))

    def part(name, lines):
        lines = [l for l in lines if len(l) > 1 and all(n in new.at and n in old.at for n in l)]
        if lines:
            r = keep(np.mean([_long(old, l) / max(_long(new, l), 1e-9) for l in lines]) / s, 1.8 if name == "tail" else 1.35)
            for l in lines:
                for n in l[:-1]:
                    ratio[new.at[n]] = r
            said.append("%s %.2f" % (name, r))
    neck = next((n for n in ("neck_01", "neck", "head") if n in new.at and n in old.at), None)
    up = lambda n, top: [] if n not in new.at else (lambda l: l[::-1])(_up(new, new.at[n], top))
    if neck:
        part("trunk", [up(neck, "pelvis")])
        if neck != "head":
            part("neck", [up("head", neck)])
    limbs = [[new.names[k] for k in l] for l in _limbs(new, old)]
    if limbs:  # by the hind legs, all of them: where the shoulder of a front leg sits under the skin is a guess in both meshes
        hind = [l for l in limbs if "front" not in l[0]] or limbs
        r = keep(sum(_long(old, l) for l in hind) / max(sum(_long(new, l) for l in hind), 1e-9) / s)
        for l in limbs:
            for n in l[:-1]:
                ratio[new.at[n]] = r
        said.append("legs %.2f" % r)
    tail = [n for n in new.names if n.startswith("tail")]
    part("tail", [tail])

    def thick(lines, most, places):
        """How thick the old body is along a line of joints, against the new one."""
        def round_(b, line):
            k = [b.at[n] for n in line]
            on = np.flatnonzero(b.weights[:, k].sum(1) > .6)
            at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b.pos[k], axis=0), axis=1))]
            far, place = np.full(len(on), np.inf), np.zeros(len(on))
            for i, (p, q) in enumerate(zip(k, k[1:])):
                u, x = b.pos[q] - b.pos[p], b.V[on] - b.pos[p]
                m = np.clip(x @ u / (u @ u), 0, 1)
                d = np.linalg.norm(x - m[:, None] * u, axis=1)
                near = d < far
                far[near], place[near] = d[near], ((at[i] + m * (at[i + 1] - at[i])) / at[-1])[near]
            return np.array([np.percentile(far[np.argsort(np.abs(place - q))[:max(60, len(on) // 40)]], 60) for q in places])
        g = np.clip(round_(old, lines[0]) / np.maximum(round_(new, lines[1]), 1e-9) / s, *most)
        return np.convolve(np.pad(g, 1, mode="edge"), [.25, .5, .25], "valid")
    both = [[n for n in b.names if n.startswith("tail")] for b in (old, new)]
    if min(len(l) for l in both) > 3:  # as thick as there, from its root to its tip
        g = thick(both, (.55, 1.5), np.linspace(0, 1, len(tail))[:-1] + .5 / (len(tail) - 1))
        wide[[new.at[n] for n in tail[:-1]]], wide[new.at[tail[-1]]] = g, g[-1]
        said.append("the tail %s times as thick from root to tip" % " ".join("%.2f" % x for x in g))
    if neck:
        line = up(neck, "pelvis")
        there = _up(old, old.at[neck], "pelvis")[::-1]
        if len(line) > 1 and len(there) > 1 and there[0] == "pelvis":
            g = 1 + .25 * (thick((there, line), (.72, 1.4), np.linspace(0, 1, len(line))[:-1] + .5 / (len(line) - 1)) - 1)  # fur and the depth of the joints fool this: a part of it
            wide[[new.at[n] for n in line[:-1]]] = g
            said.append("the trunk %s times as thick from the hips on" % " ".join("%.2f" % x for x in g))
    even = np.ones(J)
    if head is not None and "head" in new.at:
        k = float(np.clip(head / s, .7, 1.4))
        even[[j for j in range(J) if _under(new, j, new.at["head"])]] = k
        said.append("head %.2f" % k)
    def built():
        A = np.tile(np.eye(3), (J, 1, 1))
        for j in range(J):
            kids = [k for k in new.children[j] if "ear" not in new.names[k]]
            if even[j] != 1:
                A[j] *= even[j]
            elif (ratio[j] != 1 or wide[j] != 1) and kids:
                line = [k for k in kids if ratio[k] != 1 or not new.names[j].startswith(TRUNK)] or kids
                ahead = [k for k in line if new.names[k].startswith(("spine", "chest", "neck", "head"))] or line
                u = unit(new.pos[max(ahead, key=lambda k: np.linalg.norm(new.pos[k] - new.pos[j]))] - new.pos[j])
                A[j] = wide[j] * np.eye(3) + (ratio[j] - wide[j]) * np.outer(u, u)
        pos = new.pos.copy()
        for j, p in enumerate(new.parent):
            if p >= 0:
                pos[j] = pos[p] + A[p] @ (new.pos[j] - new.pos[p])
        return A, pos
    A, pos = built()
    feet = [[l for l in limbs if ("front" in l[0]) == f] for f in (False, True)] if limbs else [[], []]
    if all(feet):  # it stands on level ground as before: a longer back lifts one pair of feet
        lie = lambda X: np.mean([X[new.at[l[-1]], 1] for l in feet[1]]) - np.mean([X[new.at[l[-1]], 1] for l in feet[0]])
        for _ in range(4):
            tall = np.mean([pos[new.at[l[0]], 1] - pos[new.at[l[-1]], 1] for l in feet[1]])
            grow = float(np.clip(1 + (lie(pos) - lie(new.pos)) / max(tall, 1e-9), .85, 1.15))
            for l in feet[1]:
                for n in l[:-1]:
                    ratio[new.at[n]] = np.clip(ratio[new.at[n]] * grow, .7, 1.5)
            A, pos = built()
        # The front legs between that and what the old mesh shows; the rest is a little tilt of the whole body.
        mine = keep(sum(_long(old, l) for l in feet[1]) / max(sum(_long(new, l) for l in feet[1]), 1e-9) / s)
        for l in feet[1]:
            for n in l[:-1]:
                ratio[new.at[n]] = .5 * (ratio[new.at[n]] + mine)
        A, pos = built()
        spot = [np.mean([pos[new.at[l[-1]]] for l in q], 0) for q in feet]
        way = (spot[1] - spot[0]) * [1, 0, 1]
        nod = float(np.clip(np.arctan2(lie(pos) - lie(new.pos), np.linalg.norm(way)), -.12, .12))
        axis = unit(np.cross([0, 1., 0], way))
        N_ = exp_map(nod * axis[None])[0]
        A, pos = N_ @ A, (pos - spot[0]) @ N_.T + spot[0]
        said.append("front legs %.2f, stands %.0f degrees tilted" % (ratio[new.at[feet[1][0][0]]], np.degrees(nod)))
    def skin(A, pos):
        V = np.zeros_like(new.V)
        for j in np.flatnonzero(new.weights.max(0) > 1e-4):
            V += new.weights[:, j:j + 1] * ((new.V - new.pos[j]) @ A[j].T + pos[j])
        return V
    V = skin(A, pos)
    if len(tail) > 3 and all(feet):  # a longer tail may not reach into the ground while the animal stands: its first bones carry it higher
        k = [new.at[n] for n in tail]
        on = new.weights[:, k].sum(1) > .5
        base, low = V[~on, 1].min(), lambda V: V[on, 1].min()
        high = min(.12 * (pos[new.at["pelvis"], 1] - base), max(0., new.V[on, 1].min() - new.V[~on, 1].min()) + .04 * (pos[new.at["pelvis"], 1] - base))
        back = pos[k[-1]] - pos[k[0]]
        side = unit(np.cross(back * [1, 0, 1], [0, 1., 0]))  # a turn about it carries the tail up
        turn, flat = 0., (A, pos)
        while low(V) < base + high and turn < np.radians(70):
            turn += np.radians(2.5)
            A, pos = flat[0].copy(), flat[1].copy()
            for i, j in enumerate(k):
                A[j] = exp_map(turn * min(1., (i + 1) / 4.) * side[None])[0] @ flat[0][j]
                if i:
                    p = new.parent[j]
                    pos[j] = pos[p] + A[p] @ (new.pos[j] - new.pos[p])
            V = skin(A, pos)
        if turn:
            said.append("the tail carried %.0f degrees higher when it stands" % np.degrees(turn))
    log("the proportions of the footage, against its own: " + ", ".join(said))
    return Body(new.names, new.parent, pos, new.left, new.weights, V, new.F, None, None, new.kind, new.fps)


def _up(b, j, top):
    out = [b.names[j]]
    while b.names[j] != top and b.parent[j] >= 0:
        j = b.parent[j]
        out.append(b.names[j])
    return out


def onto(old, new, log=say, face=None, s=None):
    """(R, P, s): how the joints of `new` go when it moves like `old`."""
    J, T = len(new.names), len(old.R)
    if old.kind in ("serpent", "octopus", "generic") or new.kind in ("serpent", "octopus", "generic"):
        raise SystemExit("ERROR: A new body works for people and for animals with legs, not for a snake, an octopus or an unknown creature.")
    same = [n for n in new.names if n in old.at]
    if old.kind != new.kind or len(same) < .5 * min(J, len(old.names)):
        raise SystemExit("ERROR: These two are not the same kind of animal (%s, %s): take a clean model of the same kind." % (old.kind, new.kind))
    turn, source = np.zeros((J, 3, 3)), np.zeros(J, int)
    backs = _back(old), _back(new)
    # The front of a spider is one hard piece, and it is what these meshes have torn: it goes with the trunk.
    stiff = lambda n: old.kind == "spider" and ("palp" in n or n.startswith("head"))
    tails = [[j for j, n in enumerate(b.names) if n.startswith("tail")] for b in (old, new)]
    for j, n in enumerate(new.names):
        p, a, c = new.parent[j], None, None
        kids = new.children[j]
        if j in tails[1] and len(tails[0]) > 1 and len(tails[1]) > 1:  # as far along the tail, however many bones it has
            k = min(len(tails[0]) - 2, int(round(tails[1].index(j) * (len(tails[0]) - 1) / (len(tails[1]) - 1))))
            source[j] = tails[0][k]
            a = unit(old.pos[tails[0][k + 1]] - old.pos[tails[0][k]])
            c = unit(new.pos[kids[0]] - new.pos[j]) if kids else None
        elif n in old.at and not stiff(n):
            source[j] = old.at[n]
            line = _with_neck(new, n)
            if line and all(k in old.at for k in line):
                a, c = _bone(old, *line), _bone(new, *line)
                if line[0] == "pelvis" and all(b is not None for b in backs):  # half by the joints, half by the skin
                    a, c = unit(a + backs[0]), unit(c + backs[1])
            else:
                go = [k for k in kids if new.names[k] in old.at and "ear" not in new.names[k]]
                if go:
                    go = max(go, key=lambda k: np.linalg.norm(new.pos[k] - new.pos[j]))
                    a, c = _bone(old, n, new.names[go]), unit(new.pos[go] - new.pos[j])
        else:  # an ear, a jaw: with what it sits on, below
            turn[j], source[j] = turn[p], source[p]
            continue
        turn[j] = (turn[p] if p >= 0 else basis(_bone(old, "pelvis", same[-1]), old.left) @ basis(_bone(new, "pelvis", same[-1]), new.left).T) if a is None or c is None else basis(a, old.left) @ basis(c, new.left).T
    faces = _nose(old), _nose(new)
    if "head" in new.at and "head" in old.at and (face is not None or all(f is not None for f in faces)):
        j = new.at["head"]
        turn[j] = face if face is not None else basis(faces[0], old.left) @ basis(faces[1], new.left).T
        for k in range(J):  # ears and jaw sit on it
            if new.names[k] not in old.at or "ear" in new.names[k] or new.names[k].startswith("head"):
                p = k
                while p >= 0 and p != j:
                    p = new.parent[p]
                if p == j and k != j:
                    turn[k], source[k] = turn[j], source[j]
    R = old.R[:, source] @ turn
    s = s or _size(old, new)

    def forward(R):
        P = np.zeros((T, J, 3))
        for j, p in enumerate(new.parent):
            if p >= 0:
                P[:, j] = P[:, p] + s * R[:, p] @ (new.pos[j] - new.pos[p])
        return P
    P = forward(R)
    limbs = _limbs(new, old)
    middle = [n for n in ("pelvis", "neck_01", "neck", "chest") if n in old.at and n in new.at] + [new.names[l[0]] for l in limbs]
    root = np.mean([old.P[:, old.at[n]] - P[:, new.at[n]] for n in middle], 0)
    # An animal with longer legs is a taller animal: its body goes up, by the same amount all the way.
    if limbs:
        feet = np.stack([(P[:, l[-1]] + root)[:, 1] - old.P[:, old.at[new.names[l[-1]]], 1] for l in limbs], 1)
        root[:, 1] -= np.median(feet)
    P += root[:, None]
    reach = [_reach(new, old, R, P, l, s) for l in limbs]
    if limbs:
        log("the feet are put where the old ones were: %.1f%% of the leg off before, %.1f%% after" % tuple(100 * np.mean(reach, 0)))
    return R, P, s


def _limbs(new, old):
    """The chains from a hip or a shoulder to a foot, as joints of the new body."""
    out = []
    for j, n in enumerate(new.names):
        if re.search(r"(paw|foot|ankle|wrist)$", n) and n in old.at and not (n.endswith("front_wrist")):
            line, k = [j], new.parent[j]
            while k >= 0 and new.names[k] in old.at and re.search("knee|hock|elbow|wrist|hip|shoulder|ankle", new.names[k]):
                line.append(k)
                k = new.parent[k]
            if len(line) > 2 and "wing" not in n:
                out.append(line[::-1])
    return out


def _reach(new, old, R, P, line, s):
    """The foot at the end of `line` goes to where the old foot was: every joint above it turns a little, as little as it takes."""
    goal = old.P[:, old.at[new.names[line[-1]]]]
    long = s * sum(np.linalg.norm(new.pos[b] - new.pos[a]) for a, b in zip(line, line[1:]))
    # A foot that is out of reach: the leg stretches a little towards it, but it does not go straight like a stick.
    root = P[:, line[0]]
    now, far = np.linalg.norm(P[:, line[-1]] - root, axis=1), np.linalg.norm(goal - root, axis=1)
    most = np.maximum(now + .35 * (.97 * long - now), .5 * long)
    goal = root + (goal - root) * np.minimum(1, most / np.maximum(far, 1e-9))[:, None]
    wish = old.P[:, old.at[new.names[line[-1]]]]
    miss = lambda: np.linalg.norm(wish - P[:, line[-1]], axis=1).mean() / long
    before = miss()
    foot = R[:, line[-1]].copy()
    below = [j for j in range(len(new.names)) if _under(new, j, line[-1])]
    T, inner = len(R), line[1:-1]
    for _ in range(16):
        e = P[:, line[-1]]
        r = goal - e
        r *= np.minimum(1, .12 * long / np.maximum(np.linalg.norm(r, axis=1), 1e-9))[:, None]
        # The hip turns any way, a knee only in the plane of its leg: that is how the controls of a rig bend it.
        axis = np.cross(P[:, line[1]] - P[:, line[0]], P[:, line[2]] - P[:, line[1]])
        size = np.linalg.norm(axis, axis=1, keepdims=True)
        side = R[:, line[0]] @ np.asarray(new.left, float)
        axis = np.where(size > .02 * long ** 2, axis / np.maximum(size, 1e-12) * np.sign((axis * side).sum(1, keepdims=True) + 1e-12), side)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        A = [np.broadcast_to(np.eye(3)[k], (T, 3)) for k in range(3)] + [axis] * len(inner)
        at = [line[0]] * 3 + inner
        M = np.stack([np.cross(a, e - P[:, j]) for a, j in zip(A, at)], 2)  # (T, 3, turns)
        f = np.linalg.solve(M @ M.transpose(0, 2, 1) + (.04 * long) ** 2 * np.eye(3), r[:, :, None])
        q = (M.transpose(0, 2, 1) @ f)[:, :, 0]
        total = np.zeros_like(r)
        for j in line[:-1]:
            for k in range(len(at)):
                if at[k] == j:
                    total = total + q[:, k:k + 1] * A[k]
            R[:, j] = exp_map(total) @ R[:, j]
        for a, b in zip(line, line[1:]):
            P[:, b] = P[:, a] + s * np.einsum("tab,b->ta", R[:, a], new.pos[b] - new.pos[a])
    R[:, line[-1]] = foot
    for j in below:
        if j != line[-1]:
            P[:, j] = P[:, new.parent[j]] + s * np.einsum("tab,b->ta", R[:, new.parent[j]], new.pos[j] - new.pos[new.parent[j]])
    return before, miss()


def _under(b, j, top):
    while j >= 0 and j != top:
        j = b.parent[j]
    return j == top


def posed(b, R, P, s=1.):
    """The skin at one frame."""
    out = np.zeros_like(b.V)
    for j in np.flatnonzero(b.weights.max(0) > 1e-4):
        out += b.weights[:, j:j + 1] * (s * (b.V - b.pos[j]) @ R[j].T + P[j])
    return out


def dress(mesh, clean, out, kind="auto", picture=None):
    say("the motion of the old mesh:")
    known = os.path.splitext(mesh)[0] + ".motion.npz"
    old = Body.load(known) if os.path.isfile(known) and os.path.getmtime(known) > os.path.getmtime(mesh) else None
    if old is None or kind not in ("auto", old.kind):
        old = read(mesh, kind)
        if kind not in ("auto", old.kind):
            raise SystemExit("ERROR: These two are not the same kind of animal (your mesh is no %s): take a clean model of the same kind." % kind)
        old.save(known, True)  # a second try with another body does not read it again
    if clean.lower().endswith(".body.npz"):
        new = Body.load(clean)
    else:
        say("the joints of the clean model:")
        new = read(clean, old.kind, motion=False)
        keep(new, os.path.splitext(os.path.basename(clean))[0], os.path.join(os.path.dirname(os.path.abspath(out)), "for_the_shelf"))  # when the person likes it
    R, P, s = onto(old, new)
    frames = np.stack([posed(new, R[t], P[t], s) for t in range(len(R))]).astype(np.float32)
    np.savez(out, rest=frames[0], faces=new.F, fps=old.fps, frames=frames)
    if picture:
        from mesh import draw, sides
        draw(frames[0].astype(float), new.F, sides(frames[0].astype(float)), picture)
    say("The new body moves: %s" % out)


def _tool(name, *args):
    """Another tool of this folder. When it fails, the body stays as it was before."""
    run = subprocess.run([sys.executable, "-u", os.path.join(HERE, name)] + list(args), env=os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         **(dict(creationflags=0x08000000) if os.name == "nt" else {}))
    for line in run.stdout.decode("utf-8", "replace").splitlines():
        if line.strip() and not line.startswith("  legs "):
            say(line.rstrip())
    return run.returncode == 0


def _solver(*args):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([SCRIPTS] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    flags = dict(creationflags=0x08000000) if os.name == "nt" else {}
    run = subprocess.Popen([sys.executable, "-u", "-m", "izanagi.solver"] + list(args), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **flags)
    for line in iter(run.stdout.readline, b""):
        say(line.decode("utf-8", "replace").rstrip())
    if run.wait():
        raise SystemExit(run.returncode)


def swap(project, clean, out, proportions=True):
    """The rig `project`, locked to its footage, with another body: `out` is a project like every other one, with the same camera."""
    import shutil
    from izanagi.solver.__main__ import _load, _source, _write_mesh
    known = dict(np.load(os.path.join(project, "match.npz")))
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    kind = json.load(open(os.path.join(project, "skeleton.json")))["type"]
    info = json.load(open(os.path.join(project, "mesh.json")))
    _, V, F, *_ = _load(_source(project, info["source"]), info.get("clip"), info.get("first", 0), info.get("backwards", False), info.get("still", 0), info.get("level"), info.get("last"))
    old = Body(rig.names, rig.parent, rig.pos, rig.left, rig.weights, (V + np.asarray(info["offset"])) * info["scale"], F, known["R"], known["P"], kind, info["fps"])
    if clean.lower().endswith(".body.npz"):
        new = Body.load(clean)
    else:
        say("the joints of the clean model:")
        new = read(clean, kind, motion=False)
    if proportions and kind == "quadruped":  # the animation of ActionMesh as it is, on the clean skin
        import retarget
        try:
            retarget.retarget(project, new, out)
            around(clean, new, out)
            return
        except (ValueError, IndexError, KeyError, np.linalg.LinAlgError) as error:
            say("That did not work here (%s): the new body goes bone by bone instead" % error)
    face = _face_on_face(old, new, whole_turn(old, new)) if kind in ("quadruped", "dinosaur") else None
    if face is not None:
        say("the head lies on the head of the footage, %.1f%% of its size apart" % (100 * face[2]))
        face = face if face[2] < .16 else None
    s = _size(old, new)
    if proportions:
        new = shaped(new, old, face and face[1])
    R, P, s = onto(old, new, face=None if face is None else face[0], s=s)
    place = s * new.V
    shift = np.array([-s * new.pos[0, 0], -place[:, 1].min(), -s * new.pos[0, 2]])
    place, joints = place + shift, s * new.pos + shift
    glb = os.path.join(os.path.dirname(os.path.abspath(out)), os.path.basename(os.path.abspath(out))[len("izanagi_"):] + ".npz") if os.path.basename(os.path.abspath(out)).startswith("izanagi_") else os.path.abspath(out) + ".npz"
    frames = np.stack([posed(new, R[t], P[t], s) for t in range(len(R))]).astype(np.float32)
    np.savez(glb, rest=place.astype(np.float32), faces=new.F, fps=info["fps"], frames=frames)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out, exist_ok=True)  # a film that is open in a player stays, and with it the folder
    _write_mesh(out, load_animated_glb(glb), 1., np.zeros(3), dict(source=glb, clip=None, first=0, backwards=False, still=0, level=None, swap=os.path.abspath(project)))
    where = {n: x.tolist() for n, x in zip(new.names, joints)}
    with open(os.path.join(out, "skeleton.json"), "w", encoding="utf-8") as f:
        json.dump(dict(type=kind, score=1., frame=0, auto=where, joints=[dict(name=n, parent=new.names[p] if p >= 0 else None, position=where[n]) for n, p in zip(new.names, new.parent)]), f, indent=1)
    np.savez(os.path.join(out, "swap.npz"), names=new.names, R=R, P=P)
    _solver("bind", "--project", out)
    again(out, (R, P, new.names))
    around(clean, new, out)
    if proportions and kind in ("quadruped", "dinosaur"):  # it was put where the old one was; now it goes to the picture itself
        _tool("closer.py", "--project", out)
        _solver("match", "--project", out)
        _tool("closer.py", "--project", out, "--paws")
        rig, moved = pickle.load(open(os.path.join(out, "solved.pkl"), "rb")), np.load(os.path.join(out, "match.npz"))
        if len(rig.weights) != len(place):
            return
        skin = Body(rig.names, rig.parent, rig.pos, rig.left, rig.weights, place, new.F)
        frames = np.stack([posed(skin, moved["R"][t], moved["P"][t]) for t in range(len(moved["R"]))]).astype(np.float32)
        np.savez(glb, rest=place.astype(np.float32), faces=new.F, fps=info["fps"], frames=frames)  # the joints may be moved and bound again: it starts from here then
    say("The new body moves: %s" % glb)


def around(clean, new, out):
    """A body from a 360 video: texture.py paints it from there."""
    path = os.path.join(os.path.dirname(os.path.abspath(clean)), "turntable.npz")
    if os.path.isfile(path) and len(np.load(path)["V"]) == len(new.V):
        with open(os.path.join(out, "turntable.json"), "w", encoding="utf-8") as f:
            json.dump(dict(folder=os.path.dirname(path)), f)


def again(project, motion=None):
    """The camera of the footage for a new body whose rig was bound (again). motion: how its joints go; without it, as the mesh goes."""
    import shutil
    source = json.load(open(os.path.join(project, "mesh.json")))["swap"]
    source = source if os.path.isdir(source) else os.path.join(os.path.dirname(os.path.abspath(project)), os.path.basename(source.replace("\\", "/")))
    known = dict(np.load(os.path.join(source, "match.npz")))
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    before = pickle.load(open(os.path.join(source, "solved.pkl"), "rb")).names
    if motion:
        order = [list(motion[2]).index(n) for n in rig.names]
        known["R"], known["P"] = motion[0][:, order], motion[1][:, order]
    else:
        known["R"], known["P"] = rig.R, rig.P
    if "contacts" in known:
        known["contacts"] = np.array([(a, b, rig.names.index(before[j])) for a, b, j in known["contacts"].astype(int) if before[j] in rig.names], int).reshape(-1, 3)
    np.savez(os.path.join(project, "match.npz"), **known)
    for name in ("cut.npz", "camera.json", "camera.bin"):
        if os.path.isfile(os.path.join(source, name)):
            shutil.copyfile(os.path.join(source, name), os.path.join(project, name))
    if os.path.isdir(os.path.join(source, "plate")) and not os.path.isdir(os.path.join(project, "plate")):
        shutil.copytree(os.path.join(source, "plate"), os.path.join(project, "plate"))


def keep(b, name, folder=None):
    """A good mesh goes on the shelf."""
    from mesh import normals, picture
    import cv2
    import pictures  # noqa: F401, E402  (folders with accents)
    folder = folder or shelf()[1]
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%s_%s" % (b.kind, re.sub(r"[^A-Za-z0-9-]+", "-", name).strip("-") or "body"))
    b.save(path + ".body.npz")
    front = unit(np.cross(b.left, [0, 1., 0]))
    cv2.imwrite(path + ".jpg", picture(b.V, b.F, normals(b.V, b.F), front * .7 + b.left * .7 + np.array([0, .25, 0]), 320, 240), [cv2.IMWRITE_JPEG_QUALITY, 90])
    say("Kept: %s" % path)


def listed():
    out = []
    for folder in shelf():
        for path in sorted(glob.glob(os.path.join(folder, "*.body.npz"))):
            kind, name = os.path.basename(path)[:-9].split("_", 1)
            out.append(dict(kind=kind, name=name.replace("-", " "), body=path, picture=path[:-9] + ".jpg"))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh")
    ap.add_argument("--clean", help="a clean model of the same kind of animal (GLB, or a body from the shelf)")
    ap.add_argument("--type", default="auto")
    ap.add_argument("--out")
    ap.add_argument("--picture")
    ap.add_argument("--keep", help="a good mesh, or the folder of a finished rig, to put on the shelf")
    ap.add_argument("--name", default="")
    ap.add_argument("--onto", help="a rig that is locked to its footage: it gets the body --clean, in the folder --out")
    ap.add_argument("--again", help="the folder of such a rig, after its joints were moved and bound")
    ap.add_argument("--own-proportions", action="store_true", help="with --onto: the clean animal keeps its own proportions, not those of the animal in the footage")
    ap.add_argument("--shelf", action="store_true")
    a = ap.parse_args()
    if a.shelf:
        for b in listed():
            say("%-10s %-20s %s" % (b["kind"], b["name"], b["body"]))
    elif a.onto and a.clean:
        swap(a.onto, a.clean, a.out or os.path.join(os.path.dirname(os.path.abspath(a.onto)), "izanagi_new_body"), not a.own_proportions)
    elif a.again:
        again(a.again)
    elif a.keep:
        keep(of_project(a.keep) if os.path.isdir(a.keep) else read(a.keep, a.type), a.name or os.path.splitext(os.path.basename(a.keep.rstrip("/\\")))[0])
    elif a.mesh and a.clean:
        folder = os.path.dirname(os.path.abspath(a.mesh))
        dress(a.mesh, a.clean, a.out or os.path.join(folder, "repaired.npz"), a.type, a.picture or os.path.join(folder, "mesh_from_all_sides.jpg"))
    else:
        ap.error("--mesh and --clean, or --onto and --clean, or --keep, or --shelf")
