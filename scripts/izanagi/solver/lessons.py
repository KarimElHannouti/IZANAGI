"""What IZANAGI learns from the rigs a person says are right: where their joints really are, and how soft their skin is.

Every approved rig is a lesson: the joints IZANAGI found by itself, the joints as the person left them, and the same for the
weights. A Gaussian process turns the lessons into corrections for the next rig: one lesson is enough to copy a habit to a
body that looks alike, more lessons teach how it goes with the shape, and a body that looks like none of them is left as it
was found. The lessons are files on this computer (IZANAGI_LESSONS); nothing is sent anywhere."""
import glob
import json
import os
import re
import time

import numpy as np

UP = np.array([0., 1., 0.])
WORDS = re.compile(r"^([LR]_)?(.*)$")
MOST = .35  # a correction is never more than this part of the bones next to the joint


def folder():
    return os.environ.get("IZANAGI_LESSONS") or os.path.join(os.path.expanduser("~"), ".izanagi", "lessons")


def _base(name):
    return WORDS.match(name).group(2)


def _common(name):
    """What the same joint is called on every limb: the knee of a third leg is a knee."""
    return re.sub(r"_?\d+", "", re.sub(r"^(front_|leg\d_|arm\d_)", "", _base(name)))


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _next(names, parents):
    """The joint that goes on from every joint: on its own limb, or along the back."""
    out = []
    for j, n in enumerate(names):
        kids = [c for c, p in enumerate(parents) if p == j]
        same = [c for c in kids if names[c][:2] == n[:2] or names[c][1:2] != "_" and n[1:2] != "_"]
        order = ("spine", "chest", "neck", "head")
        pick = same or kids
        out.append(min(pick, key=lambda c: (next((i for i, w in enumerate(order) if names[c].startswith(w)), 9), names[c])) if pick else None)
    return out


class Shape:
    """A skeleton as the lessons see it: for every joint its own axes and unit of length, and numbers that say what kind of
    joint on what kind of body it is. Left and right are mirror images, so each teaches the other."""

    def __init__(self, kind, names, parents, pos, verts):
        from scipy.spatial import cKDTree
        self.kind, self.names = kind, list(names)
        self.parents = [None if p is None or p == -1 else p if isinstance(p, (int, np.integer)) else self.names.index(p) for p in parents]
        self.pos = np.asarray(pos, float)
        J, on = len(self.names), _next(self.names, self.parents)
        self.size = float(np.ptp(verts, axis=0).max())
        pairs = [(j, self.names.index("R_" + n[2:])) for j, n in enumerate(self.names) if n.startswith("L_") and "R_" + n[2:] in self.names]
        left = np.mean([self.pos[a] - self.pos[b] for a, b in pairs], 0) * [1, 0, 1] if pairs else np.array([1., 0, 0])
        left = _unit(left) if np.linalg.norm(left) > 1e-6 else np.array([1., 0, 0])
        ahead = np.cross(left, UP)
        tree = cKDTree(verts)
        self.near = tree.query(self.pos, min(12, len(verts)))[0].reshape(J, -1).mean(1)
        low, tall = verts[:, 1].min(), max(np.ptp(verts[:, 1]), 1e-9)
        self.axes, self.unit, self.x = np.zeros((J, 3, 3)), np.ones(J), np.zeros((J, 6))
        for j in range(J):
            p, n = self.parents[j], on[j]
            a = self.pos[j] - self.pos[p] if p is not None else None
            b = self.pos[n] - self.pos[j] if n is not None else None
            la, lb = (np.linalg.norm(v) if v is not None else 0. for v in (a, b))
            whole = (la + lb) * (1 if la and lb else 2) or .1 * self.size
            along = _unit((a if a is not None else 0) + (b if b is not None else 0)) if la + lb > 1e-9 else UP
            up = UP - (UP @ along) * along
            if np.linalg.norm(up) < .3:  # a leg that stands: its front instead
                up = ahead - (ahead @ along) * along
            up = _unit(up)
            out = np.cross(along, up)
            side = -1. if self.names[j].startswith("R_") else 1.
            say = out @ left * side if abs(out @ left) > abs(out @ ahead) else out @ ahead
            self.axes[j] = along, up, out if say >= 0 else -out
            self.unit[j] = whole
            bend = np.arccos(np.clip(_unit(a) @ _unit(b), -1, 1)) / np.pi if la > 1e-9 and lb > 1e-9 else 0.
            self.x[j] = la / whole, 2 * bend, 2 * min(self.near[j] / whole, 1.), 2 * whole / self.size, .5 * (self.pos[j][1] - low) / tall, whole / tall / 2

    def inward(self, j, move):
        """A correction in the joint's own axes and unit."""
        return self.axes[j] @ move / self.unit[j]

    def outward(self, j, y):
        y = np.array(y, float)
        y[0] = np.clip(y[0], -MOST, MOST)
        side = np.linalg.norm(y[1:])
        room = min(MOST, .9 * self.near[j] / self.unit[j])  # sideways it stays inside of the body
        if side > room:
            y[1:] *= room / side
        return self.axes[j].T @ y * self.unit[j]


# ------------------------------------------------------------------ the process that learns

class Habit:
    """Gaussian process over all joints of all lessons. rows: (kind, name, features, lesson), y: (n, d). Knees learn from
    knees: every kind of joint is a small process of its own, and they share how far a habit reaches."""

    def __init__(self, rows, y, scale):
        self.scale = np.asarray(scale, float)
        y = np.asarray(y, float) / scale
        self.words = {}
        self.common, self.name, self.kind, self.x, self.of = self._read(rows)
        self.groups = [np.flatnonzero(self.common == c) for c in np.unique(self.common)]
        self.y = y
        parts = [(self._same(g, g), ((self.x[g][:, None] - self.x[g][None]) ** 2).sum(-1), y[g]) for g in self.groups]
        self.set = .4, .5, .2
        if len(np.unique(self.of)) > 2:  # enough rigs to see how far a habit reaches
            self.set = max(((w, a, n) for w in (.2, .4, .8) for a in (.3, .6, .9) for n in (.1, .2, .4)), key=lambda s: self._likely(parts, *s))
        wide, always, noise = self.set
        self.inverse = [np.linalg.inv(same * (always + (1 - always) * np.exp(-d / (2 * wide ** 2))) + noise ** 2 * np.eye(len(d))) for same, d, _ in parts]
        self.answer = [inv @ part[2] for inv, part in zip(self.inverse, parts)]

    def _code(self, word):
        return self.words.setdefault(word, len(self.words))

    def _read(self, rows):
        return (np.array([self._code("c:" + _common(r[1])) for r in rows]), np.array([self._code("n:" + _base(r[1])) for r in rows]),
                np.array([self._code("k:" + r[0]) for r in rows]), np.array([r[2] for r in rows], float).reshape(len(rows), -1), np.array([self._code("l:" + str(r[3])) for r in rows]))

    def _same(self, a, b):
        return (.5 + .5 * (self.name[a][:, None] == self.name[b][None])) * (.15 + .85 * (self.kind[a][:, None] == self.kind[b][None]))

    @staticmethod
    def _likely(parts, wide, always, noise):
        """How well these numbers explain the lessons. How large the habits are comes out by itself."""
        n, log, fit = 0, 0., 0.
        for same, d, y in parts:
            K = same * (always + (1 - always) * np.exp(-d / (2 * wide ** 2))) + noise ** 2 * np.eye(len(d))
            log += np.linalg.slogdet(K)[1]
            fit = fit + np.einsum("nd,nd->d", y, np.linalg.solve(K, y))
            n += len(y)
        return float(-.5 * n * np.log(np.maximum(fit / n, 1e-6)).sum() - .5 * len(fit) * log)

    def ask(self, rows):
        """(n, d) corrections for joints it has not seen."""
        common, name, kind, x, _ = self._read(rows)
        out, (wide, always, _) = np.zeros((len(rows), self.y.shape[1])), self.set
        for g, answer in zip(self.groups, self.answer):
            q = np.flatnonzero(common == self.common[g[0]])
            if not len(q):
                continue
            same = (.5 + .5 * (name[q][:, None] == self.name[g][None])) * (.15 + .85 * (kind[q][:, None] == self.kind[g][None]))
            d = ((x[q][:, None] - self.x[g][None]) ** 2).sum(-1)
            out[q] = same * (always + (1 - always) * np.exp(-d / (2 * wide ** 2))) @ answer
        return out * self.scale

    def unseen(self):
        """(n, d) what it would have said about every joint, had it never seen that rig."""
        out = np.zeros_like(self.y)
        for g, inv, answer in zip(self.groups, self.inverse, self.answer):
            for lesson in np.unique(self.of[g]):
                b = np.flatnonzero(self.of[g] == lesson)
                out[g[b]] = self.y[g[b]] - np.linalg.solve(inv[np.ix_(b, b)], answer[b])
        return out * self.scale


# ------------------------------------------------------------------ lessons on disk

def load():
    out = []
    for file in sorted(glob.glob(os.path.join(folder(), "*.npz"))):
        try:
            z = np.load(file)
            out.append(dict(json.loads(str(z["about"])), file=file, **{k: z[k] for k in z.files if k != "about"}))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(out, key=lambda l: l.get("when", 0))


def _joint_rows(lessons):
    rows, y, own = [], [], []
    for l in lessons:
        s = Shape(l["kind"], l["names"], l["parents"], l["auto"], l["verts"])
        for j, n in enumerate(l["names"]):
            if np.isfinite(l["right"][j]).all():
                rows.append((l["kind"], n, s.x[j], l["id"]))
                y.append(s.inward(j, l["right"][j] - l["auto"][j]))
                own.append((l, s, j))
    return rows, np.array(y), own


def _skin_rows(lessons):
    rows, y = [], []
    for l in lessons:
        if "soft" not in l or not len(l["soft"]):
            continue
        s = Shape(l["kind"], l["names"], l["parents"], l["auto"], l["verts"])
        for j, a, b in l["soft"]:
            rows.append((l["kind"], l["names"][int(j)], s.x[int(j)], l["id"]))
            y.append((np.log(max(a, .05)), b))
    return rows, np.array(y)


def save(kind, names, parents, auto, right, verts, soft=(), about=None, motion=None):
    """One approved rig. The same project approved again replaces its earlier lesson. motion: see moves.lesson()."""
    os.makedirs(folder(), exist_ok=True)
    verts = np.asarray(verts, np.float32)
    keep = verts[np.linspace(0, len(verts) - 1, min(len(verts), 4000)).astype(int)]
    about = dict(about or {}, kind=kind, names=list(names), parents=[None if p is None or p == -1 else p if isinstance(p, str) else names[p] for p in parents], when=time.time())
    about["id"] = re.sub(r"\W+", "_", str(about.get("id") or "%d" % time.time()))[-80:]
    more = {}
    if motion:
        about.update(move_names=motion["names"], move_top=motion["top"])
        more = {k: v for k, v in motion.items() if k.startswith("move_")}
    path = os.path.join(folder(), about["id"] + ".npz")
    np.savez_compressed(path, about=np.array(json.dumps(about)), auto=np.asarray(auto, float), right=np.asarray(right, float), verts=keep, soft=np.asarray(soft, float).reshape(-1, 3), **more)
    return path


def forget(which=None):
    """The last lesson, or all of them."""
    gone = load() if which == "all" else load()[-1:]
    for l in gone:
        os.remove(l["file"])
    return len(gone)


# ------------------------------------------------------------------ using them

def progress(lessons=None):
    """How far the joints are from where the person wants them, without and with the lessons, every rig judged by what the
    other ones teach: (before, after) in parts of the size; None with fewer than two rigs."""
    lessons = load() if lessons is None else lessons
    if len(lessons) < 2:
        return None
    rows, y, own = _joint_rows(lessons)
    if not len(rows):
        return None
    said, before, after = Habit(rows, y, .1).unseen(), {}, {}
    for (l, shape, j), v in zip(own, said):
        want = l["right"][j] - l["auto"][j]
        before.setdefault(l["id"], []).append(np.linalg.norm(want) / shape.size)
        after.setdefault(l["id"], []).append(np.linalg.norm(want - shape.outward(j, v)) / shape.size)
    return float(np.mean([np.mean(v) for v in before.values()])), float(np.mean([np.mean(v) for v in after.values()]))


def joints(kind, names, parents, pos, verts, log=print):
    """The joints IZANAGI found, moved to where the approved rigs say they belong."""
    lessons = load()
    pos = np.asarray(pos, float)
    rows, y, _ = _joint_rows(lessons)
    if not len(rows):
        return pos
    alike = [l for l in lessons if l["kind"] == kind]
    told = progress(alike) if len(alike) > 2 else None
    if told and told[1] > told[0]:
        log("Your %d approved rigs of this kind do not agree with each other yet: the joints stay where IZANAGI found them" % len(alike))
        return pos
    shape = Shape(kind, names, parents, pos, verts)
    said = Habit(rows, y, .1).ask([(kind, n, x, "") for n, x in zip(names, shape.x)])
    new = pos + np.array([shape.outward(j, v) for j, v in enumerate(said)])
    moved = np.linalg.norm(new - pos, axis=1) / shape.size
    if moved.max() < .002:
        return pos
    far = [j for j in np.argsort(-moved)[:3] if moved[j] > .002]
    log("Learned from %d of your rigs: %d joints moved, most of all %s" % (len(lessons), (moved > .002).sum(), ", ".join("%s (%.1f%%)" % (names[j], 100 * moved[j]) for j in far)))
    return new


def _odds(r):
    r = np.clip(r, 1e-4, 1 - 1e-4)
    return np.log(r / (1 - r))


def softness(parents, auto, right):
    """For every joint and the one above it, how the person changed the border between them: [(joint, a, b)], where the odds
    of the lower joint's share became a * odds + b. auto, right: (V, J) weights."""
    out = []
    for j, p in enumerate(parents):
        if p is None or p < 0:
            continue
        s0, s1 = auto[:, j] + auto[:, p], right[:, j] + right[:, p]
        on = (s0 > .6) & (s1 > .6)
        r0, r1 = auto[on, j] / s0[on], right[on, j] / s1[on]
        ok = (r0 > .03) & (r0 < .97)
        if ok.sum() < 12:
            continue
        x, y = _odds(r0[ok]), _odds(np.clip(r1[ok], .004, .996))
        w = np.ones(len(x))
        for _ in range(6):
            A = np.stack([x, np.ones(len(x))], 1)
            a, b = np.linalg.solve((A * w[:, None]).T @ A + np.diag([.5, .5]), (A * w[:, None]).T @ y + np.array([.5, 0]))
            w = 1 / (1 + ((y - a * x - b) / .7) ** 2)
        out.append((j, float(np.clip(a, .2, 5)), float(np.clip(b, -4, 4))))
    return out


def soften(parents, W, changes):
    """W (V, J) with the borders between joints moved and softened as in softness()."""
    W = np.array(W, float)
    for j, a, b in sorted(changes):
        p, j = parents[int(j)], int(j)
        if p is None or p < 0:
            continue
        s = W[:, j] + W[:, p]
        on = np.flatnonzero((s > .05) & (W[:, j] > 1e-3) & (W[:, p] > 1e-3))
        r = 1 / (1 + np.exp(-np.clip(a * _odds(W[on, j] / s[on]) + b, -30, 30)))
        W[on, j], W[on, p] = r * s[on], (1 - r) * s[on]
    return W


def skin(kind, names, parents, pos, verts, W, log=print):
    """Weights with the softness of the approved rigs, and what was changed."""
    lessons = load()
    rows, y = _skin_rows(lessons)
    if not len(rows):
        return W, []
    shape = Shape(kind, names, parents, pos, verts)
    want = Habit(rows, y, np.array([.35, .8])).ask([(kind, n, x, "") for n, x in zip(names, shape.x)])
    changes = [(j, float(np.clip(np.exp(v[0]), .3, 3)), float(np.clip(v[1], -2.5, 2.5))) for j, v in enumerate(want)
               if shape.parents[j] is not None and (abs(v[0]) > .04 or abs(v[1]) > .08)]
    if not changes:
        return W, []
    log("Learned from your rigs: the skin at %d joints is as soft as you like it" % len(changes))
    return soften(shape.parents, W, changes), changes


def compose(first, then):
    """What two changes of the same borders do together."""
    a = {int(j): (x, y) for j, x, y in first}
    out = []
    for j, x, y in then:
        p, q = a.get(int(j), (1., 0.))
        out.append((int(j), x * p, x * q + y))
    return out


def report(log=print):
    lessons = load()
    if not lessons:
        log("Lessons: none yet. IZANAGI works by its own rules.")
        return
    kinds = {}
    for l in lessons:
        kinds[l["kind"]] = kinds.get(l["kind"], 0) + 1
    log("Lessons: %d approved rigs (%s)" % (len(lessons), ", ".join("%d %s" % (n, k) for k, n in sorted(kinds.items()))))
    for kind in sorted(kinds):
        told = progress([l for l in lessons if l["kind"] == kind])
        if told and told[0] > 1e-4:
            better = 100 * (1 - told[1] / told[0])
            log("On a %s it has not seen: joints %.2f%% of the size off by its own rules, %.2f%% with your lessons (%s)" % (
                kind, 100 * told[0], 100 * told[1], "%.0f%% closer to yours" % better if better > 0 else "no better yet"))
        moving = [l for l in lessons if l["kind"] == kind and "move_y" in l]
        if moving:
            from . import moves
            keep = sorted(moves.habits(moving, kind))
            told = moves.progress(moving) if len(moving) > 2 else None
            log("Its motion, from %d clip%s: %s%s" % (len(moving), "s" * (len(moving) > 1), "habits in %s" % ", ".join("the height of the body" if k == "height" else k for k in keep) if keep else "nothing yet that comes back in more than one clip",
                                                     "; on a clip it has not seen %.1f degrees off without them, %.1f with them" % told if told and keep else ""))


# ------------------------------------------------------------------ rigs that were made elsewhere

def same_joints(shape, names, parents, pos, reach=.55):
    """Which joint of another rig is which of ours: along every limb, in the order of the limb, close to where IZANAGI has it.
    names, parents, pos: the other rig. Returns {our joint: its joint}."""
    pos = np.asarray(pos, float)
    J, out = len(shape.names), {}
    under = np.eye(len(pos), dtype=bool)  # under[a, b]: b hangs on a
    order = sorted(range(len(pos)), key=lambda j: _depth(parents, j))
    for j in order[::-1]:
        if parents[j] is not None and parents[j] >= 0:
            under[parents[j]] |= under[j]
    on = _next(shape.names, shape.parents)
    starts = [j for j in range(J) if shape.parents[j] is None or on[shape.parents[j]] != j]
    for start in starts:
        chain, j = [], start
        while j is not None:
            chain.append(j)
            j = on[j]
        far = np.array([np.linalg.norm(pos - shape.pos[j], axis=1) / (reach * shape.unit[j]) for j in chain])
        # the cheapest way down the other rig's hierarchy; a joint it does not have costs 1
        best = {None: (0., [])}
        for i in range(len(chain)):
            new = {}
            for last, (cost, way) in best.items():
                keep = new.get(last)
                if keep is None or cost + 1 < keep[0]:
                    new[last] = (cost + 1, way + [None])
                for k in np.flatnonzero(far[i] < 1):
                    k = int(k)
                    if last is None or last != k and under[last, k]:
                        c = cost + far[i, k]
                        if k not in new or c < new[k][0]:
                            new[k] = (c, way + [k])
            best = new
        _, way = min(best.values(), key=lambda b: b[0])
        for j, k in zip(chain, way):
            if k is not None and k not in out.values():
                out[j] = k
    return out


def _depth(parents, j):
    n = 0
    while parents[j] is not None and parents[j] >= 0:
        j, n = parents[j], n + 1
    return n


def own_weights(names, parents, pos, points, faces):
    """The skin IZANAGI gives a body of which it knows no motion: (V, J)."""
    from . import rig as rigging, skintest
    from .volume import Volume
    rig = rigging.Rig(list(names), [None if p is None else names[p] for p in parents], pos)
    near = rigging.drop_islands(rig, rigging.bone_distances(rig, Volume(points, faces), points), faces)
    W = rigging.smooth_weights(rigging.prior_weights(rig, near), faces, 3)
    W = rigging.limit_influences(rigging.diffuse(rigging.smooth_weights(W, faces, 3), points, faces, .032 * np.ptp(points, axis=0).max()), 8, .0005)
    W = skintest.even(points, faces, skintest.relax(points, faces, rig.names, rig.parent, rig.pos, W)[0])
    return W[:, [rig.names.index(n) for n in names]]


def compare_skin(shape, right, same, parents, theirs, points, faces):
    """softness() between the weights of another rig (V, its joints) and the ones IZANAGI would have made on its joints."""
    ours = own_weights(shape.names, shape.parents, right, points, faces)
    known = {k: j for j, k in same.items()}

    def up(j, chain, has):  # the nearest joint above, or this one, that both rigs have
        while j is not None and j >= 0:
            if j in has:
                return j
            j = chain[j]
        return None
    top = min(same, key=lambda j: _depth(shape.parents, j))
    a, b = np.zeros_like(ours), np.zeros_like(ours)
    for j in range(ours.shape[1]):
        q = up(j, shape.parents, same)
        a[:, top if q is None else q] += ours[:, j]
    for k in range(theirs.shape[1]):
        q = up(k, parents, known)
        b[:, top if q is None else known[q]] += theirs[:, k]
    above = [up(shape.parents[j], shape.parents, same) if j in same else None for j in range(len(shape.names))]
    direct = [q if q is not None and shape.parents[j] == q else None for j, q in enumerate(above)]  # a border over a joint that is missing says nothing
    return softness(direct, a, b)


def feed(kind, front, names, parents, pos, verts, faces, title, weights=None, log=print):
    """Another rig, a finished one: IZANAGI finds its own joints in the same mesh, and learns from the difference.
    weights: (V, its joints), to learn how soft its skin is as well."""
    from .skeleton import detect
    from .volume import weld
    verts = np.asarray(verts, float)
    points, triangles, whole = weld(verts, np.asarray(faces))
    if len(points) < 200:
        raise ValueError("This mesh is too simple: too different from what IZANAGI makes.")
    frames = np.repeat(points[None].astype(np.float32), 3, 0)
    found = detect(points, triangles, frames, kind, front, .07, None, log)
    shape = Shape(found["kind"], found["names"], found["parents"], found["positions"], points)
    same = same_joints(shape, names, parents, pos)
    right = np.full((len(shape.names), 3), np.nan)
    for j, k in same.items():
        right[j] = pos[k]
    log("Recognised %d of %d joints: %s" % (len(same), len(shape.names), ", ".join("%s = %s" % (shape.names[j], names[k]) for j, k in list(same.items())[:12])))
    if shape.kind == "generic" or len(same) < max(8, .4 * len(shape.names)):
        raise ValueError("This rig is too different from what IZANAGI makes: nothing to learn from it.")
    soft = ()
    if weights is not None:
        first = np.unique(whole, return_index=True)[1]
        at = np.where(np.isfinite(right), right, shape.pos)
        less = lambda v: np.sign(v) * max(abs(v) - .3, 0.)  # without its motion our own skin is known no better than this
        soft = [(j, float(np.exp(less(np.log(a)))), float(less(b))) for j, a, b in compare_skin(shape, at, same, parents, np.asarray(weights, float)[first], points, triangles)]
        log("Its skin is different at %d of the %d borders between joints that it shares with ours" % (sum(abs(np.log(a)) > .1 or abs(b) > .2 for _, a, b in soft), len(soft)))
    save(shape.kind, shape.names, shape.parents, shape.pos, right, points, soft, dict(id="fed_" + title, made=title))
    return len(same)
