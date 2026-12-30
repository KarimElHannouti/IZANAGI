"""Centre lines + motion -> a named skeleton (biped, quadruped, or any creature)."""
import itertools

import numpy as np
from scipy.spatial import cKDTree

from . import anatomy as bones
from . import dinosaur, octopus, spider
from .volume import Volume, centre_tree

UP = np.array([0., 1., 0.])


# ------------------------------------------------------------------ rigid fits

def rigid(src, dst, w):
    """Best rotations and translations of weighted points.
    src (V,3), dst (T,V,3), w (S,V) -> R (T,S,3,3), t (T,S,3)."""
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    cs = w @ src
    cd = np.einsum("sv,tvc->tsc", w, dst)
    H = np.einsum("sv,tva,vb->tsab", w, dst, src, optimize=True) - np.einsum("tsa,sb->tsab", cd, cs)
    H += 1e-9 * np.eye(3) * (np.abs(H).max() + 1e-12)
    U, _, Vt = np.linalg.svd(H)
    D = np.tile(np.eye(3), H.shape[:2] + (1, 1))
    D[..., 2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    return R, cd - np.einsum("tsab,sb->tsa", R, cs)


def angle(R):
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


# ------------------------------------------------------------------ paths

class Path:
    """A smoothed centre line, sampled uniformly, with the vertices around it."""

    def __init__(self, points, radius, cells, n=60):
        p = points.copy()
        for _ in range(6):
            p[1:-1] = .5 * p[1:-1] + .25 * (p[:-2] + p[2:])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        self.length, self.cells = max(s[-1], 1e-9), cells
        self.s_cells = s / self.length
        self.u = np.linspace(0, 1, n)
        self.p = np.stack([np.interp(self.u, self.s_cells, p[:, c]) for c in range(3)], 1)
        self.r = np.interp(self.u, self.s_cells, radius)

    def at(self, u):
        return np.array([np.interp(u, self.u, self.p[:, c]) for c in range(3)])


class Tree:
    def __init__(self, vol, branches):
        self.vol = vol
        self._up, self._paths, self._lines = {}, {}, {}
        cells, parent, start = [], [], {}
        for k, b in enumerate(branches):
            for i, c in enumerate(b.cells):
                if k and i == 0:
                    continue
                if i == 0:
                    parent.append(-1)
                elif i == 1 and k:
                    parent.append(start[(b.parent, b.at)])
                else:
                    parent.append(len(cells) - 1)
                start[(k, i)] = len(cells)
                cells.append(c)
            if k:
                start[(k, 0)] = start[(b.parent, b.at)]
        self.cells, self.parent = np.array(cells), parent
        self.leaves = [start[(0, 0)]] + [start[(k, len(b.cells) - 1)] for k, b in enumerate(branches)]
        self.points = vol.points[self.cells]
        self.radius = vol.radius[self.cells]

    def up(self, n):
        if n not in self._up:
            out = [n]
            while self.parent[out[-1]] >= 0:
                out.append(self.parent[out[-1]])
            self._up[n] = out
        return self._up[n]

    def path(self, a, b):
        if (a, b) not in self._paths:
            self._paths[a, b] = self._path(a, b)
        return self._paths[a, b]

    def _path(self, a, b):
        A, B = self.up(a), self.up(b)
        common = set(A) & set(B)
        i = next(i for i, n in enumerate(A) if n in common)
        j = B.index(A[i])
        return A[: i + 1] + B[:j][::-1]

    def meet(self, a, b, c):
        """The node where the paths between three nodes meet: the deepest pairwise ancestor."""
        return max((self._top(a, b), self._top(a, c), self._top(b, c)), key=lambda n: len(self.up(n)))

    def _top(self, a, b):
        return min(self.path(a, b), key=lambda n: len(self.up(n)))

    def line(self, a, b, n=60):
        if (a, b, n) not in self._lines:
            self._lines[a, b, n] = self._line(a, b, n)
        return self._lines[a, b, n]

    def _line(self, a, b, n):
        ids = self.path(a, b)
        if len(ids) < 2:
            ids = ids * 2
        return Path(self.points[ids], self.radius[ids], self.cells[ids], n)


# ------------------------------------------------------------------ recognising the body

class Body:
    kind, raptor, arms = "generic", False, None
    score = 0.
    sprawled = False  # legs out to the sides, as in a lizard


def recognise(tree, kind="auto", many=True):
    """The assignment of the tips to legs, arms, head and tail with the best symmetry."""
    leaves, best = tree.leaves, Body()
    size = np.ptp(tree.vol.points, axis=0).max()
    if kind in ("auto", "serpent"):
        snake = _serpent(tree, kind == "serpent")
        if snake is not None:
            return snake
    if kind == "octopus" or kind == "auto" and many:
        soft = octopus.recognise(tree, kind == "octopus")
        if soft is not None:
            return soft
    if kind == "spider" or kind == "auto" and many:
        many = spider.recognise(tree, kind == "spider")
        if many is not None:
            return many
    if len(leaves) < 3 or kind == "generic":
        return best
    pairs = []
    for a, b in itertools.combinations(leaves, 2):
        others = [x for x in leaves if x not in (a, b)]
        meets = [tree.meet(a, b, x) for x in others]
        m = max(set(meets), key=meets.count)
        la, lb = tree.line(m, a, 20), tree.line(m, b, 20)
        sym = np.exp(-abs(la.length - lb.length) / (.12 * (la.length + lb.length)))
        sym *= np.exp(-1.5 * np.abs(np.log((la.r[4:] + 1e-9) / (lb.r[4:] + 1e-9))).mean())
        across = (la.at(.45) - lb.at(.45)) * [1, 0, 1]
        spread = np.linalg.norm(across)
        if min(la.length, lb.length) < .12 * size or spread < 1e-6:
            continue
        drop = (la.p[0][1] - la.p[-1][1] + lb.p[0][1] - lb.p[-1][1]) / (la.length + lb.length)
        pairs.append(dict(a=a, b=b, m=m, sym=sym, len=la.length + lb.length, across=across / spread, spread=across, drop=drop,
                          low=min(la.p[-1][1], lb.p[-1][1])))
    floor = tree.points[:, 1].min()

    def consider(score, **found):
        nonlocal best
        if score > best.score:
            best = Body()
            best.__dict__.update(found, score=score)

    for P, Q in itertools.permutations(pairs, 2):
        if {P["a"], P["b"]} & {Q["a"], Q["b"]}:
            continue
        axis = tree.points[Q["m"]] - tree.points[P["m"]]
        dist = np.linalg.norm(axis)
        if dist < .08 * size:
            continue
        axis /= dist
        # Left against right, whatever the stride: the part of each pair's spread that is
        # perpendicular to the trunk.
        flat = unit(axis * [1, 0, 1]) if np.linalg.norm(axis * [1, 0, 1]) > .5 else np.zeros(3)
        sides = [pair["spread"] - flat * (pair["spread"] @ flat) for pair in (P, Q)]
        width = [np.linalg.norm(x) for x in sides]
        if min(width) < .02 * size:
            continue
        lateral = unit(sides[0] + np.sign(sides[0] @ sides[1] or 1) * sides[1])
        stride = np.prod([w / np.linalg.norm(pair["spread"]) for w, pair in zip(width, (P, Q))]) ** .25
        fit = P["sym"] * Q["sym"] * abs(unit(sides[0]) @ unit(sides[1])) * (1 - abs(axis @ lateral)) ** 2 * stride
        fit *= (P["len"] + Q["len"]) / size
        rest = [x for x in leaves if x not in (P["a"], P["b"], Q["a"], Q["b"])]
        # Where the other tips join the trunk: 0 at the P limbs, 1 at the Q limbs.
        trunk = tree.path(P["m"], Q["m"])
        joins = {x: trunk.index(tree.meet(P["m"], Q["m"], x)) / (len(trunk) - 1.) for x in rest}
        beyond_q = [x for x in rest if joins[x] > .7]
        beyond_p = [x for x in rest if joins[x] < .3]
        if not beyond_q:
            continue
        reach = {x: tree.line(Q["m"], x).length for x in beyond_q}
        if axis[1] > .55 and kind in ("auto", "biped"):  # upright: P legs, Q arms
            head = max(beyond_q, key=lambda x: tree.points[x][1])
            tail = max(beyond_p, key=lambda x: tree.line(P["m"], x).length, default=None)
            up = np.clip(P["drop"], .05, 1) * (1 if P["low"] - floor < .15 * size else .5)
            consider(fit * up * 1.5, kind="biped", legs=P, arms=Q, head=head, tail=tail, lateral=lateral)
        if axis[1] < .75 and kind in ("auto", "quadruped"):  # P hind legs, Q front legs
            # The nose is on the symmetry plane, ears and horns are not.
            head = max(beyond_q, key=lambda x: reach[x] - 3 * abs((tree.points[x] - tree.points[Q["m"]]) @ lateral))
            tail = max(beyond_p, key=lambda x: tree.line(P["m"], x).length, default=None)
            hr = tree.line(Q["m"], head)
            headness = np.median(hr.r) * (1.2 + tree.points[head][1] / size - floor / size)
            if tail is not None:
                tr = tree.line(P["m"], tail)
                headness /= headness + np.median(tr.r) * (1.2 + tree.points[tail][1] / size - floor / size)
            else:
                headness = .4
            down = np.clip(P["drop"], .05, 1) * np.clip(Q["drop"], .05, 1)
            # A lizard, a crocodile or a turtle: the legs go out sideways, but their feet are still the lowest part.
            under = [np.mean([(tree.points[pair["m"]][1] - tree.points[pair[k]][1]) / max(tree.points[pair["m"]][1] - floor, 1e-9) for k in "ab"]) for pair in (P, Q)]
            flat = max(tree.points[P["m"]][1], tree.points[Q["m"]][1]) - floor < .22 * size and min(width) > .8 * (tree.points[Q["m"]][1] - floor)
            sprawl = .85 * np.clip(under[0], 0, 1) ** .5 * np.clip(under[1], 0, 1) ** .5 if flat else 0.
            consider(fit * max(down, sprawl) * headness * 2.2, kind="quadruped", legs=P, arms=Q, head=head, tail=tail, sprawled=bool(sprawl > down))
    if kind in ("auto", "bird"):
        _bird(tree, pairs, leaves, size, consider, 1.4 if kind == "bird" else 1.)
        _perched(tree, pairs, leaves, size, floor, consider, 1.4 if kind == "bird" else 1.)
    if kind in ("auto", "biped") and best.score < .25:  # legs and head only (birds, fused arms)
        for P in pairs:
            rest = [x for x in leaves if x not in (P["a"], P["b"])]
            head = max(rest, key=lambda x: tree.points[x][1])
            if tree.points[head][1] < tree.points[P["m"]][1]:
                continue
            low = [x for x in rest if x != head and tree.meet(P["m"], x, head) == P["m"]]
            tail = max(low, key=lambda x: tree.line(P["m"], x).length, default=None)
            consider(.35 * P["sym"] * np.clip(P["drop"], .05, 1) * P["len"] / size, kind="biped", legs=P, arms=None, head=head, tail=tail)
    if best.score < (.12 if kind == "auto" else .01):
        best = Body()
    return best


def _serpent(tree, asked):
    """One long body and nothing else: a snake, an eel, a worm. The thicker end is the head."""
    if len(tree.leaves) < 2:
        return None
    a, b = max(itertools.combinations(tree.leaves, 2), key=lambda q: tree.line(*q).length)
    line = tree.line(a, b)
    thick = float(np.median(line.r))
    on = set(tree.path(a, b))
    aside = 0.
    for leaf in tree.leaves:
        if leaf not in (a, b):
            way = tree.path(leaf, a)
            k = next(i for i, n in enumerate(way) if n in on)
            aside = max(aside, tree.line(way[k], leaf).length - tree.radius[way[k]])
    if not asked and (line.length < 17 * thick or aside > .09 * line.length):
        return None
    n = len(line.u)
    head, tail = line.r[-n // 6:].mean(), line.r[:n // 6].mean()
    if tail > head:
        a, b = b, a
    body = Body()
    body.kind, body.score, body.head, body.tail = "serpent", 1., b, a
    return body


SEGMENT = 2.6  # length of a bone of a snake, in radii of its body


def _serpent_skeleton(tree, body, verts, frames):
    """Joints at equal steps along the body: a root a little behind the middle, a chain to the head, a chain
    to the tip of the tail."""
    line = tree.line(body.tail, body.head, 240)
    # A snake goes where its head points: the motion has the last word when the ends look alike.
    n = len(line.u)
    ends = line.r[-n // 6:].mean() / max(line.r[:n // 6].mean(), 1e-9)
    if ends < 1.25:
        near = np.linalg.norm(verts[:, None] - line.p[None, ::12], axis=2).argmin(1)
        middle = np.stack([frames[:, near == k].mean(1) for k in range(len(line.p[::12])) if (near == k).any()], 1)
        ahead = np.diff(middle, axis=1).mean(1)
        steps = np.diff(middle.mean(1), axis=0)
        if (steps * ahead[:-1]).sum() < 0:
            line = tree.line(body.head, body.tail, 240)
    thick = float(np.median(line.r))
    skull = float(np.clip(1 - 3.4 * thick / line.length, .8, .96))
    root = .42
    count = lambda part: int(np.clip(round(part * line.length / (SEGMENT * thick)), 4, 14))
    sk, front, back = Skeleton(), count(skull - root), count(root)
    sk.add("pelvis", None, line.at(root))
    previous = "pelvis"
    for i in range(1, front):
        previous = sk.add("spine_%02d" % i, previous, line.at(root + (skull - root) * i / front))
    sk.add("head", previous, line.at(skull))
    sk.add("head_end", "head", line.at(.992))
    previous = "pelvis"
    for i in range(back):
        previous = sk.add("tail_%02d" % (i + 1), previous, line.at(root * (1 - (i + .35) / (back + .35))))
    sk.add("tail_end", previous, line.at(.006))
    return sk


def _bird(tree, pairs, leaves, size, consider, gain):
    """Wings: the widest symmetric pair, thin sheets across a level trunk."""
    vol = tree.vol
    for Q in pairs:
        flat = Q["spread"] * [1, 0, 1]
        wing = [tree.line(Q["m"], Q[k]) for k in "ab"]
        # Sheets: much more surface around the wing's line than its thickness explains.
        thin = np.mean([np.median(w.r[10:45]) for w in wing]) / size
        # Ears start on the head: what counts is the length outside the body.
        if min(w.length * (1 - emergence(w)) for w in wing) < .26 * size or thin > .035:
            continue
        lateral = unit(flat)
        rest = [x for x in leaves if x not in (Q["a"], Q["b"])]
        middle = [x for x in rest if abs((tree.points[x] - tree.points[Q["m"]]) @ lateral) < .09 * size
                  and tree.line(Q["m"], x).length > .16 * size]
        for head, tail in itertools.permutations(middle, 2):
            h, t = tree.points[head] - tree.points[Q["m"]], tree.points[tail] - tree.points[Q["m"]]
            opposite = -unit(h) @ unit(t)
            if opposite < .3 or abs(unit(h * [1, 0, 1]) @ lateral) > .5:
                continue
            best_legs, legs_score = None, 0.
            for P in pairs:
                if {P["a"], P["b"]} & {Q["a"], Q["b"], head, tail}:
                    continue
                away = (tree.points[P["a"]] + tree.points[P["b"]]) / 2 - tree.points[Q["m"]]
                near = max(abs((tree.points[P[k]] - tree.points[Q["m"]]) @ lateral) for k in "ab")
                value = P["sym"] * np.clip(unit(away) @ unit(t), 0, 1) * (near < .16 * size)
                if value > max(legs_score, .25):
                    best_legs, legs_score = P, value
            hl, tl = tree.line(Q["m"], head), tree.line(Q["m"], tail)
            bulk = np.median(hl.r[-20:]) / (np.median(hl.r[-20:]) + np.median(tl.r[-20:]))
            score = 1.1 * Q["sym"] * opposite * (.4 + .6 * legs_score) * (.5 + bulk) * Q["len"] / size
            consider(gain * score, kind="bird", legs=best_legs, arms=Q, head=head, tail=tail, lateral=lateral)


def _perched(tree, pairs, leaves, size, floor, consider, gain):
    """A bird on its feet with folded wings: two legs under a level body, a head at one end and a tail
    at the other."""
    for P in pairs:
        if P["drop"] < .3 or P["low"] - floor > .1 * size:
            continue
        lateral = unit(P["spread"] * [1, 0, 1])
        start = tree.points[P["m"]]
        rest = [x for x in leaves if x not in (P["a"], P["b"])]
        for head, tail in itertools.permutations(rest, 2):
            h, t = tree.points[head] - start, tree.points[tail] - start
            hf, tf = h * [1, 0, 1], t * [1, 0, 1]
            if min(np.linalg.norm(hf), np.linalg.norm(tf)) < .15 * size or tree.points[tail][1] - floor < .15 * size:
                continue
            opposite = -unit(hf) @ unit(tf)
            if opposite < .5 or abs(unit(tf) @ lateral) > .5 or h[1] < t[1] - .1 * size:
                continue
            hl = tree.line(P["m"], head)
            bulk = np.median(hl.r[-15:]) / size
            consider(gain * .6 * P["sym"] * opposite * (.4 + min(np.linalg.norm(t), .5 * size) / size) * (.5 + min(6 * bulk, .6)) * (1 + .5 * unit(h)[1]),
                     kind="bird", legs=P, arms=None, head=head, tail=tail, lateral=lateral)


# ------------------------------------------------------------------ joints along a limb

class Motion:
    """Rigid motion of the slices around a path."""

    def __init__(self, vol, verts, vertex_cells, frames, all_cells):
        self.verts, self.frames = verts, frames
        # Every vertex belongs to its nearest centre-line cell, measured inside the body.
        from scipy.sparse.csgraph import dijkstra
        _, _, src = dijkstra(vol.graph, directed=False, indices=np.unique(all_cells), min_only=True, return_predecessors=True)
        self.owner = src[vertex_cells]

    def slices(self, path, width=.07):
        """Per sample of the path: rotations and translations over time, and support."""
        s = np.full(len(self.verts), np.nan)
        order = np.argsort(path.cells)
        i = np.searchsorted(path.cells[order], self.owner).clip(0, len(order) - 1)
        hit = path.cells[order][i] == self.owner
        s[hit] = path.s_cells[order][i[hit]]
        ids = np.nonzero(hit)[0]
        if len(ids) < 12:
            return None
        if len(ids) > 3000:
            ids = np.random.default_rng(0).choice(ids, 3000, replace=False)
        w = np.exp(-.5 * ((path.u[:, None] - s[ids][None]) / width) ** 2) + 1e-6
        R, t = rigid(self.verts[ids], self.frames[:, ids], w)
        return R, t

    def bend(self, path, half=.09):
        """(n,) RMS bending angle in degrees at every sample, or None."""
        fit = self.slices(path)
        if fit is None:
            return None, None
        R = fit[0]
        n = len(path.u)
        k = max(1, int(round(half * n)))
        lo, hi = np.arange(n) - k, np.arange(n) + k
        ok = (lo >= 0) & (hi < n)
        out = np.zeros(n)
        rel = np.swapaxes(R[:, lo[ok]], -1, -2) @ R[:, hi[ok]]
        ang = np.degrees(angle(rel))
        out[ok] = np.sqrt((ang ** 2).mean(0))
        return out, fit


def curvature(path, half=.07):
    n = len(path.u)
    k = max(1, int(round(half * n)))
    out = np.zeros(n)
    for i in range(k, n - k):
        a, b = unit(path.p[i] - path.p[i - k]), unit(path.p[i + k] - path.p[i])
        out[i] = np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
    return out


def emergence(path):
    """Where a limb leaves the body: its radius falls to the limb's own."""
    n = len(path.u)
    own = np.median(path.r[int(.3 * n): int(.75 * n)])
    fat = np.nonzero(path.r[: n // 2] > 1.35 * own)[0]
    return float(path.u[fat[-1]]) if len(fat) else .04


def place(paths, bends, priors, sigma, starts):
    """Fractions of the joints on one limb or a symmetric pair of limbs (their evidence is
    summed). priors: fractions between the start of the limb and its tip."""
    grid = np.linspace(0, 1, 101)
    evidence = np.zeros(len(grid))
    for path, bend, start in zip(paths, bends, starts):
        u = start + grid * (1 - start)
        curve = np.interp(u, path.u, curvature(path))
        evidence += 1.1 * np.minimum(curve / 40, 1.3) / len(paths)
        if bend is not None:
            b = np.interp(u, path.u, bend)
            evidence += 3.5 * b / max(b[8:].max(), 12.) / len(paths)
    evidence *= np.clip((grid - .05) / .12, 0, 1)  # the first joint's own bending
    # Two joints must not share one bend: only its peak counts fully.
    around = np.array([evidence[max(0, i - 9): i + 10].max() for i in range(len(grid))])
    evidence *= np.clip((evidence / np.maximum(around, 1e-9) - .75) / .25, .15, 1)
    gap = 10
    score = [evidence - .5 * ((grid - m) / s) ** 2 for m, s in zip(priors, sigma)]
    best, back = score[0].copy(), []
    best[:gap] = -1e9
    for sc in score[1:]:
        run, arg = np.full(len(grid), -1e9), np.zeros(len(grid), int)
        top = 0
        for i in range(gap, len(grid)):
            if best[i - gap] > best[top]:
                top = i - gap
            run[i], arg[i] = best[top], top
        back.append(arg)
        best = run + sc
    best[96:] = -1e9
    i = int(best.argmax())
    out = [i]
    for arg in back[::-1]:
        i = arg[i]
        out.append(i)
    return [grid[i] for i in out[::-1]]


# ------------------------------------------------------------------ skeleton

LEG = dict(names=["hip", "knee", "ankle", "ball", "toe_end"], priors=[.40, .79, .93], sigma=[.07, .06, .035])
ARM = dict(names=["shoulder", "elbow", "wrist", "hand_end"], priors=[.42, .78], sigma=[.07, .06])
HIND = dict(names=["hip", "knee", "hock", "paw", "paw_end"], priors=[.32, .66, .90], sigma=[.13, .11, .04])
# Legs out to the sides: upper bone, lower bone and foot are about as long as each other.
HIND_OUT = dict(HIND, priors=[.38, .70, .86], sigma=[.08, .07, .05])
FRONT = dict(names=["front_shoulder", "front_elbow", "front_wrist", "front_paw", "front_paw_end"], priors=[.32, .66, .88], sigma=[.11, .11, .05])


FRONT_OUT = dict(FRONT, priors=[.38, .70, .86], sigma=[.08, .07, .05])


class Skeleton:
    def __init__(self):
        self.names, self.parents, self.pos = [], [], []

    def add(self, name, parent, p):
        self.names.append(name)
        self.parents.append(parent)
        self.pos.append(np.asarray(p, float))
        return name

    def get(self, name):
        return self.pos[self.names.index(name)]


def _on_fours(tree, body, frames):
    """It begins on four legs, and its front feet come down to the ground: not a man, not a bird, not a raptor."""
    if body.kind != "quadruped" or not body.arms or body.score < .12:
        return False
    y, ground = tree.points[:, 1], tree.points[:, 1].min()
    leg, tips = y[body.legs["m"]] - ground, [tree.points[body.arms[k]] for k in "ab"]
    if max(p[1] for p in tips) - ground > .5 * leg:
        return False
    skin = [np.linalg.norm(frames[0] - p, axis=1).argmin() for p in tips]
    return (frames[:, skin, 1] - frames[:, :, 1].min(1)[:, None]).min(0).max() < .2 * leg


def _stands(tree, body, pose, frames):
    """How far the animal is from standing on its four legs, on every frame: feet in the air, and legs swung to the front or the back, in lengths of a leg. Each foot is held against its own calm place."""
    near = lambda p, n: np.argsort(np.linalg.norm(pose - p, axis=1))[:n]
    top = {k: frames[:, near(tree.points[pair["m"]], 200)].mean(1) for k, pair in (("legs", body.legs), ("arms", body.arms))}
    ahead = (top["arms"] - top["legs"]) * [1, 0, 1]
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    ground, out = frames[:, :, 1].min(1), []
    for k, pair in (("legs", body.legs), ("arms", body.arms)):
        for side in "ab":
            foot = frames[:, near(tree.points[pair[side]], 12)].mean(1)
            d = foot - top[k]
            long, high, on = np.median(np.linalg.norm(d, axis=1)), foot[:, 1] - ground, (d * ahead).sum(1)
            low = np.percentile(high, 15)
            calm = np.median(on[high <= np.percentile(high, 50)])
            out.append(np.maximum(high - low, 0) / long + .5 * np.abs(on - calm) / long)
    return np.max(out, 0)


def _carried(vol, pose, rest, pos):
    """Joints of one pose in the rest pose: carried there by the surface of the same part of the body."""
    cells, w = vol.nearest(pose), []
    for x, k in zip(pos, vol.nearest(pos)):
        d = vol.distances([k])[cells] + .3 * np.linalg.norm(pose - x, axis=1)
        near = max(1.6 * vol.radius[k], np.sort(d)[min(14, len(d) - 1)])
        w.append(np.exp(-(d / near) ** 2 * 1.5) + 1e-12)
    R, t = rigid(pose, rest[None].astype(float), np.array(w))
    return np.einsum("sab,sb->sa", R[0], pos) + t[0]


def _steadier(verts, faces, frames, c, tree, body, names, pos, detail, facing, frame_ids, log):
    """The mesh may begin in the middle of a run: a leg folded in the air, its hoof right next to another one. Its joints are found much better where the animal stands on it, so the legs are
    read there, on up to three calm frames, and carried back."""
    off = _stands(tree, body, frames[c], frames)
    if off[0] <= .12:
        return pos
    chosen = []
    for k in np.argsort(off):
        if off[k] < .6 * off[0] and all(abs(k - q) > 2 for q in chosen) and len(chosen) < 6:
            chosen.append(int(k))
    legs = [i for i, n in enumerate(names) if n[:2] in ("L_", "R_") and any(w in n for w in ("hip", "knee", "hock", "paw", "front_", "scapula"))]
    leg = np.median([np.linalg.norm(pos[names.index(s + "hip")] - pos[names.index(s + "paw")]) for s in ("L_", "R_")])
    found, read, knobs = [], [], []
    for k in chosen:
        pose = frames[k].astype(float)
        vol = Volume(pose, faces)
        other = Tree(vol, centre_tree(vol, detail))
        b = recognise(other, "quadruped")
        if b.kind != "quadruped" or not b.arms or b.sprawled or b.score < .5 * body.score:
            continue
        motion = Motion(vol, pose, vol.nearest(pose), frames, other.cells)
        sk = _template(other, motion, b, facing)
        if any(names[i] not in sk.names for i in legs):
            continue
        try:
            knob = {}
            p = bones.quadruped(sk.names, np.array(sk.pos), other, b, pose, faces, lambda m: None, motion, knob)
        except (ValueError, IndexError, KeyError):
            continue
        p = _carried(vol, pose, frames[0], p)[[sk.names.index(names[i]) for i in legs]]
        if np.median(np.linalg.norm(p - pos[legs], axis=1)) > .25 * leg:  # it took other parts for the legs, or left for right
            continue
        found.append(p)
        knobs.append(knob)
        read.append(int(frame_ids[k]) if frame_ids is not None else k)
        if len(found) == 3:
            break
    if not found:
        return pos
    log("A leg is in the air where the mesh begins: the joints of the legs are read where the animal stands, on frame%s %s" % ("s" if len(read) > 1 else "", ", ".join(map(str, read))))
    pos, found = pos.copy(), np.array(found)
    for a, i in enumerate(legs):
        with_ = [bool(q.get("front_shoulder" if "front" in names[i] else "hip")) for q in knobs]  # the joint above the hoof: from the frames where it shows
        pos[i] = np.median(found[with_, a] if "paw" in names[i] and any(with_) else found[:, a], 0)
    if c == 0:  # a foot that hangs folded in the air shows where it bends
        ground = verts[:, 1].min()
        for pair, high, low in ((body.legs, "hock", "paw"), (body.arms, "front_wrist", "front_paw")):
            for side in ("L_", "R_"):
                up, paw, end = (names.index(side + n) for n in (high, low, low + "_end"))
                tip = min((pair[k] for k in "ab"), key=lambda q: np.linalg.norm(tree.points[q] - pos[end]))
                p = tree.line(pair["m"], tip).p
                p = p[np.linalg.norm(p - pos[up], axis=1).argmin():]
                if tree.points[tip][1] - ground < .1 * leg or len(p) < 5:
                    continue
                way = tree.points[tip] - pos[up]
                along = np.clip((p - pos[up]) @ way / (way @ way), 0, 1)
                bow = np.linalg.norm(p - pos[up] - along[:, None] * way, axis=1)
                if bow.max() > .1 * np.linalg.norm(way) and .4 < along[bow.argmax()] < .95:
                    pos[paw] = p[bow.argmax()]
    return pos


def detect(verts, faces, frames, kind="auto", front="auto", detail=.07, frame_ids=None, log=print):
    """Skeleton in the rest pose.

    verts/faces: welded rest mesh; frames: (T, V, 3) poses of the same vertices (frame 0 = rest).
    """
    candidates = _spread(frames, 7)
    best, most, fours = {}, 0, None
    for c in candidates:
        vol = Volume(frames[c].astype(float), faces)
        tree = Tree(vol, centre_tree(vol, detail))
        found = [recognise(tree, "quadruped" if kind == "dinosaur" else kind)]
        if kind == "auto" and found[0].kind in ("spider", "octopus"):  # a running horse with its neck and tail out can look like one, for a moment
            most += 1
            found.append(recognise(tree, kind, False))
        for body in found:
            many = body is found[0] and len(found) > 1
            score = body.score * (1.25 if c == 0 else 1.)  # the rest pose, unless another is clearer
            score /= 1 + 100 * _touching(verts, frames[c])  # limbs that touch read as one
            if c == 0 and _on_fours(tree, body, frames):
                fours = score, c, vol, tree, body
            if many not in best or score > best[many][0]:
                best[many] = (score, c, vol, tree, body)
    score, c, vol, tree, body = best[2 * most > len(candidates) or False not in best]
    if fours and fours[4].tail is not None and kind == "auto" and body.kind in ("biped", "bird"):  # a dog in a leap stands up like a man, or like a bird: it did not begin that way
        score, c, vol, tree, body = fours
    small = None  # the arms of a raptor whose hands lie against the body
    if kind == "dinosaur" or (kind == "auto" and not fours and (body.kind == "generic" or body.score < .3)):
        lowest = tree.points[:, 1].min()
        clear = body.arms and body.kind == "quadruped" and min(tree.points[body.arms[k]][1] for k in "ab") - lowest > .3 * (tree.points[body.legs["m"]][1] - lowest)
        if not clear:
            for k in candidates:
                other = Volume(frames[k].astype(float), faces)
                branches, found = Tree(other, centre_tree(other, detail)), Body()
                small = dinosaur.rescue(branches, found, frames[k].astype(float), faces)
                if small is not None:
                    c, vol, tree, body = k, other, branches, found
                    log("The arms are folded against the body: found by their thickness")
                    break
    source = int(frame_ids[c]) if frame_ids is not None else c
    log("Body type: %s (score %.2f), read on frame %d, %d extremities" % (body.kind, body.score, source, len(tree.leaves)))
    # A body like a four-legged one, but the hands are off the ground: a raptor.
    if body.kind == "quadruped" and body.arms and not body.sprawled and kind in ("auto", "dinosaur"):
        y, ground = tree.points[:, 1], tree.points[:, 1].min()
        hands = min(y[body.arms["a"]], y[body.arms["b"]]) - ground
        body.raptor = kind == "dinosaur" or bool(hands > .3 * (y[body.legs["m"]] - ground) and body.tail is not None and not fours)
        body.raptor = body.raptor or small is not None
        if body.raptor:
            log("It walks on two legs, hands off the ground: a dinosaur")
    pose = frames[c].astype(float)
    motion = Motion(vol, pose, vol.nearest(pose), frames, tree.cells)
    facing = None
    if front != "auto":
        facing = {"+x": [1, 0, 0], "-x": [-1, 0, 0], "+z": [0, 0, 1], "-z": [0, 0, -1]}[front]
        facing = np.array(facing, float)
    def bird():
        if body.arms:
            return _bird_skeleton(tree, motion, body, facing)
        sk = Skeleton()
        for name, parent, p in bones.perched(tree, body, pose, faces):
            sk.add(name, parent, p)
        return sk
    build = {"generic": lambda: _generic(tree, motion), "bird": bird, "serpent": lambda: _serpent_skeleton(tree, body, pose, frames),
             "spider": lambda: spider.skeleton(tree, motion, body, log), "octopus": lambda: octopus.skeleton(tree, motion, body, log)}
    sk = build.get(body.kind, lambda: _template(tree, motion, body, facing))()
    pos = np.array(sk.pos)
    if body.sprawled:
        log("Legs out to the sides, as in a lizard")
    if body.kind == "quadruped" and body.arms and not body.sprawled:
        try:
            pos = bones.quadruped(sk.names, pos, tree, body, pose, faces, log, motion)
        except (ValueError, IndexError, KeyError) as error:
            log("Joints stay on the centre lines (%s)" % error)
    if small is not None:
        for side, chain in small.items():
            for name, p in zip(("shoulder", "elbow", "wrist", "paw", "paw_end"), chain):
                pos[sk.names.index("%s_front_%s" % (side, name))] = p
            i, chest = sk.names.index(side + "_scapula"), pos[sk.names.index("chest")]
            pos[i] = chest + (chain[0] - chest) * [.7, .35, .4]
    if body.kind == "biped":
        pos = bones.biped(sk.names, pos, pose, faces)
    if c != 0:
        pos = _carried(vol, pose, frames[0], pos)
    if body.kind == "quadruped" and body.arms and not body.sprawled and not body.raptor and small is None:
        pos = _steadier(verts, faces, frames, c, tree, body, sk.names, pos, detail, facing, frame_ids, log)
    if body.kind == "quadruped" and not body.sprawled and not body.raptor:
        pos = anatomy(sk.names, pos)
    if body.kind not in ("generic", "serpent", "octopus"):
        pos = symmetric(sk.names, sk.parents, pos)
    return dict(kind="dinosaur" if body.raptor else body.kind, names=sk.names, parents=sk.parents, positions=pos, frame=source, score=float(body.score))


def _touching(rest, pose, near=.02, apart=.1):
    """The share of the surface that touches a part of the body it is far from in the rest pose."""
    size = np.ptp(rest, axis=0).max()
    pairs = cKDTree(pose).query_pairs(near * size, output_type="ndarray")
    far = np.linalg.norm(rest[pairs[:, 0]] - rest[pairs[:, 1]], axis=1) > apart * size
    return len(np.unique(pairs[far])) / len(rest)


def _spread(frames, k):
    """Frames as different as possible from each other, the rest pose first."""
    flat = frames[:, :: max(1, frames.shape[1] // 400)].reshape(len(frames), -1)
    chosen, dist = [0], np.full(len(frames), np.inf)
    for _ in range(min(k, len(frames)) - 1):
        dist = np.minimum(dist, np.linalg.norm(flat - flat[chosen[-1]], axis=1))
        chosen.append(int(dist.argmax()))
    return sorted(set(chosen))


def _pivot(motion, fit, path, u, reach=.13):
    """The point that moves equally with the slices on both sides of a joint, kept near the
    centre line where the motion does not determine it (along a hinge, say)."""
    p0 = path.at(u)
    if fit is None:
        return p0
    R, t = fit
    a, b = np.abs(path.u - max(0, u - reach)).argmin(), np.abs(path.u - min(1, u + reach)).argmin()
    A = (R[:, a] - R[:, b]).reshape(-1, 3)
    y = (t[:, b] - t[:, a]).reshape(-1) - A @ p0
    r = np.interp(u, path.u, path.r)
    lam = len(R) * .06
    x = np.linalg.solve(A.T @ A + lam * np.eye(3), A.T @ y)
    n = np.linalg.norm(x)
    return p0 + x * min(1., .6 * r / max(n, 1e-12))


def _limb(sk, tree, motion, spec, root, tips, sides, parents, prefix_joint=None):
    """Both limbs of a symmetric pair."""
    paths = [tree.line(root, tip) for tip in tips]
    data = [motion.bend(p) for p in paths]
    starts = [emergence(p) for p in paths]
    if spec["names"][0] == "hip":  # thighs are thick: the hip sits inside the body
        starts = [min(s, .85 * p.r[0] / p.length) for s, p in zip(starts, paths)]
    starts = [float(np.clip(np.mean(starts), .03, .4))] * len(paths)
    # The first joint: where the limb leaves the body, moved to the bending seen there.
    shift = []
    for p, (bend, _), s in zip(paths, data, starts):
        if bend is None:
            continue
        lo, hi = max(.02, s - .08), s + .1
        g = np.linspace(lo, hi, 19)
        e = np.interp(g, p.u, bend)
        shift.append(g[(e / max(e.max(), 10.) - .5 * ((g - s) / .06) ** 2).argmax()])
    if shift:
        starts = [float(np.mean(shift))] * len(paths)
    fractions = place(paths, [d[0] for d in data], spec["priors"], spec["sigma"], starts)
    for path, (bend, fit), start, side, parent in zip(paths, data, starts, sides, parents):
        names = [side + "_" + n for n in spec["names"]]
        us = [start] + [start + f * (1 - start) for f in fractions]
        previous = parent
        for name, u in zip(names, us):
            previous = sk.add(name, previous, _pivot(motion, fit, path, u))
        sk.add(names[-1], previous, path.at(.985))


def _template(tree, motion, body, facing):
    sk = Skeleton()
    P, Q = body.legs, body.arms
    pts = tree.points
    biped = body.kind == "biped"
    hips = pts[P["m"]]
    chest_node = Q["m"] if Q else None
    # Facing: a biped by its toes, a quadruped by its spine.
    if facing is None:
        if biped:
            across = np.cross(P["across"] if Q is None else body.lateral, UP)
            vote = 0.
            for tip in (P["a"], P["b"]):
                foot = tree.line(P["m"], tip)
                vote += (foot.at(1.) - foot.at(.86)) @ across / foot.length
            facing = across * (np.sign(vote) or 1)
        else:
            facing = pts[Q["m"]] - hips
    facing = unit(facing * [1, 0, 1])
    left = np.cross(UP, facing)

    def sided(pair):
        a, b = pair["a"], pair["b"]
        la, lb = tree.line(pair["m"], a), tree.line(pair["m"], b)
        return (a, b) if (la.at(.4) - lb.at(.4)) @ left > 0 else (b, a)

    head_line = tree.line(chest_node if Q else P["m"], body.head)
    if biped:
        legs = [tree.line(P["m"], tip) for tip in sided(P)]
        s = np.mean([emergence(l) for l in legs])
        mid = (legs[0].at(s) + legs[1].at(s)) / 2
        width = np.linalg.norm(legs[0].at(s) - legs[1].at(s))
        spine = tree.line(P["m"], chest_node if Q else body.head)
        top = spine.p[-1] if Q else spine.at(.6)
        base = mid + unit(top - mid) * .3 * width
        base = spine.p[np.linalg.norm(spine.p - base, axis=1).argmin()] * .5 + base * .5
        i0 = np.linalg.norm(spine.p - base, axis=1).argmin() / (len(spine.u) - 1.)
        end = 1. if Q else .6
        sk.add("pelvis", None, base)
        previous = "pelvis"
        for name, share in (("spine_01", .24), ("spine_02", .50), ("chest", .76)):
            previous = sk.add(name, previous, spine.at(i0 + (end - i0) * share))
        line = head_line if Q else tree.line(P["m"], body.head)
        u0 = 0. if Q else .6
        thin = _neck(line, u0)
        sk.add("neck", "chest", line.at(max(u0 + .06, thin - .1)))
        sk.add("head", "neck", line.at(min(.8, thin + .1)))
        sk.add("head_end", "head", line.at(.98))
        shoulder_level = head_line.at(.02)
    else:
        spine = tree.line(P["m"], chest_node)
        sk.add("pelvis", None, spine.p[0])
        sk.add("spine_01", "pelvis", spine.at(.33))
        sk.add("spine_02", "spine_01", spine.at(.67))
        sk.add("chest", "spine_02", spine.p[-1])
        bend, fit = motion.bend(head_line)
        start = float(np.clip(emergence(head_line), .1, .4))
        skull, = place([head_line], [bend], [.62], [.12], [start])
        skull = start + skull * (1 - start)
        previous, count = "chest", 5 if body.raptor else 2  # a long neck gets a spline as well
        for i in range(count):
            previous = sk.add("neck_%02d" % (i + 1), previous, head_line.at(start + (skull - start) * i / count))
        sk.add("head", previous, head_line.at(skull))
        sk.add("head_end", "head", head_line.at(.98))
        shoulder_level = None
    _limb(sk, tree, motion, LEG if biped else HIND_OUT if body.sprawled else HIND, P["m"], sided(P), "LR", ["pelvis", "pelvis"])
    if Q:
        before = len(sk.names)
        parents = ["L_clavicle", "R_clavicle"] if biped else ["L_scapula", "R_scapula"]
        _limb(sk, tree, motion, ARM if biped else FRONT_OUT if body.sprawled else FRONT, Q["m"], sided(Q), "LR", parents)
        tail_part = sk.names[before:], sk.parents[before:], sk.pos[before:]
        sk.names, sk.parents, sk.pos = sk.names[:before], sk.parents[:before], sk.pos[:before]
        for side in "LR":
            sh = tail_part[2][tail_part[0].index(side + ("_shoulder" if biped else "_front_shoulder"))]
            if biped:
                sk.add(side + "_clavicle", "chest", shoulder_level + .28 * (sh - shoulder_level))
            else:
                c = sk.get("chest")
                sk.add(side + "_scapula", "chest", c + (sh - c) * [.7, .1, .3])
        sk.names += tail_part[0]
        sk.parents += tail_part[1]
        sk.pos += tail_part[2]
    if body.tail is not None:
        tail = tree.line(P["m"], body.tail)
        s = float(np.clip(emergence(tail), .08, .12 if body.sprawled else .45))  # a lizard's tail is as thick as its body
        trunk = np.linalg.norm(sk.get("chest") - sk.get("pelvis")) if "chest" in sk.names else head_line.length
        count = int(np.clip(round(7 * tail.length * (1 - s) / max(trunk, 1e-9)), 6 if body.raptor else 3, 9))  # enough to curl
        previous = "pelvis"
        for i in range(count):
            previous = sk.add("tail_%02d" % (i + 1), previous, tail.at(s + (1 - s) * i / count))
        sk.add("tail_end", previous, tail.at(.985))
    used = {P["a"], P["b"], body.head, body.tail} | ({Q["a"], Q["b"]} if Q else set())
    if not body.raptor:  # what is left on a raptor are its claws
        _extras(sk, tree, [x for x in tree.leaves if x not in used], used, left, motion)
    return sk


WING = dict(names=["wing_shoulder", "wing_elbow", "wing_wrist", "wing_tip", "wing_end"], priors=[.28, .56, .8], sigma=[.09, .09, .06])
# The part of the leg that shows: its middle joint is the bird's heel, which bends backwards.
BIRD_LEG = dict(names=["hip", "knee", "ankle", "ball", "toe_end"], priors=[.33, .66, .76], sigma=[.12, .08, .04])


def _bird_skeleton(tree, motion, body, facing):
    sk, pts, Q, P = Skeleton(), tree.points, body.arms, body.legs
    centre = pts[Q["m"]]
    facing = pts[body.head] - centre if facing is None else facing
    left = np.cross(UP, unit(facing * [1, 0, 1]))
    sided = lambda pair: (pair["a"], pair["b"]) if (tree.line(pair["m"], pair["a"]).at(.6) - tree.line(pair["m"], pair["b"]).at(.6)) @ left > 0 else (pair["b"], pair["a"])
    trunk = tree.line(Q["m"], P["m"] if P else body.tail)
    hips = trunk.at(.92) if P and trunk.length > .06 * tree.line(Q["m"], body.head).length else tree.line(Q["m"], body.tail).at(.25)
    sk.add("pelvis", None, hips)
    sk.add("spine_01", "pelvis", (hips + centre) / 2)
    sk.add("chest", "spine_01", centre)
    neck = tree.line(Q["m"], body.head)
    s = float(np.clip(emergence(neck), .12, .45))
    count = 2 if neck.length * (1 - s) < 9 * np.median(neck.r) else 4
    previous = "chest"
    for i in range(count):
        previous = sk.add("neck_%02d" % (i + 1), previous, neck.at(s + (.82 - s) * i / count))
    sk.add("head", previous, neck.at(.82))
    sk.add("head_end", "head", neck.at(.985))
    before = len(sk.names)
    _limb(sk, tree, motion, WING, Q["m"], sided(Q), "LR", ["L_clavicle", "R_clavicle"])
    wings = sk.names[before:], sk.parents[before:], sk.pos[before:]
    sk.names, sk.parents, sk.pos = sk.names[:before], sk.parents[:before], sk.pos[:before]
    for side in "LR":
        sk.add(side + "_clavicle", "chest", centre + .4 * (wings[2][wings[0].index(side + "_wing_shoulder")] - centre))
    sk.names += wings[0]
    sk.parents += wings[1]
    sk.pos += wings[2]
    if P:
        _limb(sk, tree, motion, BIRD_LEG, P["m"], sided(P), "LR", ["pelvis", "pelvis"])
    tail = tree.line(P["m"] if P else Q["m"], body.tail)
    s = float(np.clip(emergence(tail), .3, .6))
    sk.add("tail_01", "pelvis", tail.at(s))
    sk.add("tail_02", "tail_01", tail.at((1 + s) / 2))
    sk.add("tail_end", "tail_02", tail.at(.985))
    return sk  # feathers follow the wing and the tail: they get no joints of their own


def _neck(line, u0):
    lo, hi = u0 + .1 * (1 - u0), u0 + .65 * (1 - u0)
    ids = np.nonzero((line.u >= lo) & (line.u <= hi))[0]
    r = line.r[ids] / line.r[ids].max() + .8 * ((line.u[ids] - (u0 + .28 * (1 - u0))) / (1 - u0)) ** 2
    return float(line.u[ids[r.argmin()]])


GAP = .075  # how far an extra limb stands out, as a fraction of the size


def _extras(sk, tree, leaves, used, left, motion):
    """Ears, horns, wings, extra limbs: chains on the closest joint."""
    done = [n for n in used if n is not None]
    centre = sk.pos[0]
    groups = {}
    for leaf in leaves:
        paths = [tree.path(leaf, d) for d in done]
        on = set().union(*[set(tree.path(a, b)) for a, b in itertools.combinations(done, 2)])
        node = next(n for n in tree.path(leaf, done[0]) if n in on)
        line = tree.line(node, leaf)
        s = float(np.clip(emergence(line), .05, .5))
        # A stub that never moves on its own (a hump, a saddle) is part of the body.
        free = line.length * (1 - s) / np.median(line.r[line.u >= s])
        fit = motion.slices(line)
        own = 0. if fit is None else np.degrees(angle(np.swapaxes(fit[0][:, 3], -1, -2) @ fit[0][:, -8])).max()
        if free < 5 or free < 6 and own < 12:
            continue
        # A bump along a bone that already exists (a flank, an elbow) is no limb of its own.
        tip, size = line.at(.985), np.ptp(tree.points, axis=0).max()
        gap = min(_to_segment(tip, sk.pos[i], sk.get(p)) for i, p in enumerate(sk.parents) if p is not None)
        if gap < GAP * size:
            continue
        # An end joint carries nothing: its parent does.
        d = np.linalg.norm(np.array(sk.pos) - line.p[0], axis=1)
        for i, n in enumerate(sk.names):
            if n.endswith("_end"):
                d[i] = np.inf
        parent = sk.names[int(d.argmin())]
        word = "ear" if parent == "head" and leaf_up(line) else "limb"
        offset = (line.at(.7) - centre) @ left
        if (parent in ("head", "head_end") or parent.startswith("neck")) and abs(offset) >= .12 * line.length and line.length < .3 * size:
            # On a head, ears and horns come in pairs. A lock of a mane or a ruffled cheek on one side only is no limb.
            other = line.at(.985) - 2 * ((line.at(.985) - centre) @ left) * left
            if not any(np.linalg.norm(tree.points[l] - other) < .4 * line.length for l in leaves if l != leaf):
                continue
        side = "M" if abs(offset) < .12 * line.length else ("L" if offset > 0 else "R")
        low, height = tree.points[:, 1].min(), np.ptp(tree.points[:, 1])
        if side != "M" and line.p[-1][1] - low < .16 * height and np.linalg.norm(line.p[-1] - line.p[0]) > .3 * height:
            # One more leg: hip, knee, foot, with IK.
            key = side + "_mid"
            groups[key] = groups.get(key, 0) + 1
            mark = "mid" + (str(groups[key]) if groups[key] > 1 else "")
            spec = dict(names=[mark + n for n in ("_hip", "_knee", "_foot", "_foot_end")], priors=[.4, .82], sigma=[.12, .07])
            _limb(sk, tree, motion, spec, node, [leaf], [side], [parent])
            continue
        base = side + "_" + word
        groups[base] = groups.get(base, 0) + 1
        if groups[base] > 1:
            base += str(groups[base])
        count = 2 if word == "ear" else 3
        previous = parent
        for i in range(count):
            previous = sk.add("%s_%02d" % (base, i + 1), previous, line.at(s + (1 - s) * i / count))
        sk.add(base + "_end", previous, line.at(.985))


def _to_segment(x, a, b):
    d = b - a
    t = np.clip((x - a) @ d / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(x - a - t * d)


def leaf_up(line):
    return line.p[-1][1] > line.p[0][1]


def _generic(tree, motion):
    """Any other shape: a root in the middle and one chain per extremity."""
    sk = Skeleton()
    centre = tree.points.mean(0) * 0 + np.average(tree.points, axis=0, weights=tree.radius ** 2)
    score = np.linalg.norm(tree.points - centre, axis=1) - .5 * tree.radius
    root = int(score.argmin())
    sk.add("root", None, tree.points[root])
    joint_of, order = {root: "root"}, sorted(tree.leaves, key=lambda l: -tree.line(root, l).length)
    for k, leaf in enumerate(order):
        ids = tree.path(root, leaf)
        i = max(i for i, n in enumerate(ids) if n in joint_of)
        line = tree.line(ids[i], leaf)
        bend, fit = motion.bend(line)
        s = float(np.clip(emergence(line), .04, .45))
        count = int(np.clip(round(line.length * (1 - s) / (5 * np.median(line.r) + 1e-9)) + 1, 2, 6))
        tip, low = line.p[-1], tree.points[:, 1].min()
        height = np.ptp(tree.points[:, 1])
        leg = tip[1] - low < .14 * height and line.p[0][1] - tip[1] > .3 * line.length and ids[i] == root or \
            tip[1] - low < .14 * height and line.p[0][1] - tip[1] > .5 * line.length
        if leg:
            count = 3
        us = [s]
        if count > 1:
            priors = [i / count for i in range(1, count)]
            us += [s + f * (1 - s) for f in place([line], [bend], priors, [.35 / count] * (count - 1), [s])]
        previous, base = joint_of[ids[i]], ("leg%s" if leg else "chain%s") % chr(65 + k % 26)
        s_ids = np.linspace(0, 1, len(ids) - i)
        for j, u in enumerate(us):
            previous = sk.add("%s_%02d" % (base, j + 1), previous, _pivot(motion, fit, line, u))
            for n, x in zip(ids[i:], s_ids):
                if x >= u:
                    joint_of[n] = previous
        sk.add(base + "_end", previous, line.at(.985))
    return sk


def symmetric(names, parents, positions):
    """Left and right are found separately, from what each one does in the video. An animal has
    the same bones on both sides: hips and shoulders are mirrored, bone lengths made equal, and
    the joints between moved as little as that takes."""
    from scipy.optimize import least_squares
    names, x = list(names), np.array(positions, float)
    index = {n: i for i, n in enumerate(names)}
    if "pelvis" not in index or "chest" not in index:
        return x
    parent = [None if p is None else index.get(p, p) if isinstance(p, str) else p for p in parents]
    forward = x[index["chest"]] - x[index["pelvis"]]
    if abs(forward[1]) > 1.5 * np.hypot(forward[0], forward[2]):  # upright: across the hips
        if "L_hip" not in index:
            return x
        across = x[index["L_hip"]] - x[index["R_hip"]]
        forward = np.cross(across, [0, 1., 0])
    forward[1] = 0
    forward = unit(forward)
    B = np.stack([np.cross([0, 1., 0], forward), [0, 1., 0], forward])
    old = x.copy()
    for n in names:
        if n[:2] != "L_" or "R_" + n[2:] not in index:
            continue
        l, r = index[n], index["R_" + n[2:]]
        p = parent[l]
        if p is None or p < 0 or p != parent[r]:
            continue
        a, b = B @ (old[l] - old[p]), B @ (old[r] - old[p]) * [-1, 1, 1]
        m = .5 * (a + b)
        m[0] = max(m[0], .5 * abs(a[0] - b[0]) * .5)
        x[l], x[r] = x[p] + B.T @ m, x[p] + B.T @ (m * [-1, 1, 1])
    # Chains below: equal lengths, ends where they were.
    chains = {}
    for side in "LR":
        for i, n in enumerate(names):
            p = parent[i]
            if n[:2] == side + "_" and p is not None and p >= 0 and names[p][:2] == side + "_":
                chains.setdefault(side, []).append(i)
    pairs = [(i, index["R_" + names[i][2:]]) for i in chains.get("L", []) if "R_" + names[i][2:] in index]
    if not pairs:
        return x
    length = {}
    for l, r in pairs:
        m = .5 * (np.linalg.norm(x[l] - x[parent[l]]) + np.linalg.norm(x[r] - x[parent[r]]))
        length[l] = length[r] = m
    free = [i for q in pairs for i in q]
    has_child = {p for p in parent if p is not None}
    stiff = np.array([1. if i in has_child and not any(parent[k] == i and k not in has_child for k in range(len(names))) else 6. for i in free])
    at = {i: k for k, i in enumerate(free)}
    size = np.ptp(x, axis=0).max()

    def residual(v):
        y = x.copy()
        y[free] = v.reshape(-1, 3)
        stretch = [(np.linalg.norm(y[i] - y[parent[i]]) - length[i]) * 12 for i in free]
        return np.r_[((y[free] - old[free]) * stiff[:, None]).ravel(), stretch] / size
    x[free] = least_squares(residual, x[free].ravel(), max_nfev=60).x.reshape(-1, 3)
    return x


def anatomy(names, positions):
    """The centre line of the body dips where the front legs meet: on a slim animal the chest
    would hang between the legs, and the shoulder sit on the elbow. The chest goes back on the
    line of the spine, and the shoulder up into the body."""
    x, index = np.array(positions, float), {n: i for i, n in enumerate(names)}
    need = ("spine_02", "chest", "neck_01", "neck_02")
    if any(n not in index for n in need):
        return x
    a, c, b, b2 = [x[index[n]] for n in need]
    line = b - a
    s = float(np.clip((c - a) @ line / max(line @ line, 1e-12), .35, .7))
    sag = (a + s * line)[1] - c[1]
    if sag > .04 * np.ptp(x, axis=0).max():
        old = c.copy()
        x[index["chest"]] = [.5 * (c[0] + (a + s * line)[0]), (a + s * line)[1], .5 * (c[2] + (a + s * line)[2])]
        lift = x[index["chest"]] - old
        for side in "LR":
            i = index.get(side + "_scapula")
            if i is not None:
                x[i] += lift
    c = x[index["chest"]]
    forward = unit((x[index["neck_01"]] - x[index["spine_02"]]) * [1, 0, 1])
    for side in "LR":
        ids = [index.get("%s_%s" % (side, n)) for n in ("scapula", "front_shoulder", "front_elbow", "front_wrist")]
        if None in ids:
            continue
        blade, shoulder, elbow, wrist = ids
        lower = np.linalg.norm(x[wrist] - x[elbow])
        if np.linalg.norm(x[shoulder] - x[elbow]) < .55 * lower:
            up = np.array([0, 1., 0]) + .45 * forward
            x[shoulder] = x[elbow] + unit(up) * min(.8 * lower, .75 * max(c[1] - x[elbow][1], .3 * lower) / unit(up)[1])
            x[blade] = c + (x[shoulder] - c) * [.8, .1, .15]
    # Fur and a leg stretched back hide the knee: the centre line runs straight, or even bends
    # the wrong way. Knees point forward and elbows backward on every four-legged animal.
    for side in "LR":
        for (top, mid, low), way in ((("hip", "knee", "hock"), 1), (("front_shoulder", "front_elbow", "front_wrist"), -1)):
            ids = [index.get("%s_%s" % (side, n)) for n in (top, mid, low)]
            if None in ids:
                continue
            a, b, d = x[ids]
            u = unit(d - a)
            out = way * forward
            out = unit(out - u * (out @ u))
            length = np.linalg.norm(b - a) + np.linalg.norm(d - b)
            bulge = (b - a) @ out
            if bulge < .1 * length:
                x[ids[1]] = b + out * (.1 * length - bulge)
    return x
