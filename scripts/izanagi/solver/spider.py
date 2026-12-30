"""Many legs around one body: a spider (four pairs, and its palps in front of them) or an insect (three pairs, and its
feelers). The legs come first here: they tell where the middle of the body is, its axis, and what is left of it."""
import numpy as np

UP = np.array([0., 1., 0.])
# Coxa, femur, tibia, metatarsus, tarsus: the riggers' leg of four bones that hangs on one more, like the front leg of a cat.
LEG = dict(names=["hip", "knee", "hock", "paw", "paw_end"], priors=[.28, .65, .87], sigma=[.07, .07, .05])
PALP = dict(names=["01", "02", "03", "end"], priors=[.33, .68], sigma=[.08, .08])


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _reach(tree):
    """(leaves, nodes) lengths of the way from every tip to every node."""
    n = len(tree.points)
    long = np.array([0. if p < 0 else np.linalg.norm(tree.points[i] - tree.points[p]) for i, p in enumerate(tree.parent)])
    kids = [[] for _ in range(n)]
    for i, p in enumerate(tree.parent):
        if p >= 0:
            kids[p].append(i)
    out = np.zeros((len(tree.leaves), n))
    for k, leaf in enumerate(tree.leaves):
        stack, seen = [(leaf, 0.)], np.zeros(n, bool)
        while stack:
            i, d = stack.pop()
            if seen[i]:
                continue
            seen[i], out[k, i] = True, d
            stack += [(c, d + long[c]) for c in kids[i]]
            if tree.parent[i] >= 0:
                stack.append((tree.parent[i], d + long[i]))
    return out


class Limb:
    def __init__(self, tree, hub, leaf):
        from .skeleton import emergence
        self.leaf, self.line = leaf, tree.line(hub, leaf)
        # Outside of the body from where nothing further out is any thicker: the first bones of a tarantula are
        # thicker than the rest of the leg, and an abdomen can lie against them.
        r = self.line.r
        later = np.maximum.accumulate(r[::-1])[::-1]
        gap = max(2, len(r) // 12)
        thin = np.flatnonzero((r[:-gap] <= 1.25 * later[gap:]) & (r[:-gap] < .7 * r[:len(r) // 2].max()))
        out = self.line.u[thin[0]] if len(thin) else 1.
        n = len(self.line.u)
        self.thick = float(np.median(self.line.r[int(.35 * n):int(.8 * n)]))
        self.begin(float(np.clip(min(emergence(self.line), out), .03, .45)))

    def begin(self, start):
        self.start = start
        self.free = self.line.length * (1 - self.start)
        self.base, self.tip = self.line.at(self.start), self.line.at(1.)
        self.mid = self.line.at(self.start + .35 * (1 - self.start))


def limbs(tree):
    """Where the ways to most tips meet, and the long thin parts that leave from there."""
    hub = int(_reach(tree).sum(0).argmin())
    found = sorted((Limb(tree, hub, l) for l in tree.leaves if l != hub), key=lambda l: -l.free)
    if len(found) < 6:
        return hub, []
    thick, long = np.median([l.thick for l in found[:6]]), np.median([l.free for l in found[:6]])
    out = []
    for l in found:
        if l.free < .38 * long or l.free < 7 * l.thick or l.thick > 1.6 * thick:
            continue
        own = tree.path(hub, l.leaf)
        own = own[int(l.start * len(own)):]
        if any(len(set(own) & set(tree.path(hub, o.leaf))) > .4 * len(own) for o in out):
            continue  # a claw, a hair, a split foot
        out.append(l)
    return hub, out


def trunk(tree, legs):
    """Voxels of the body without its limbs."""
    from scipy.spatial import cKDTree
    p = tree.vol.points
    keep = np.ones(len(p), bool)
    for l in legs:
        on = l.line.u >= l.start
        near = cKDTree(l.line.p[on]).query(p, distance_upper_bound=2.2 * l.thick)[0]
        keep &= ~np.isfinite(near)
    return p[keep]


def lean(verts, faces, frames, detail=.07):
    """The turn that puts a model upright that came out of the generator leaning, or None: its feet stand on one plane.
    Two or three are in the air at any time, others the next moment, so all frames are asked."""
    from scipy.spatial import cKDTree
    from .volume import Volume, centre_tree
    from .skeleton import Tree
    vol = Volume(np.asarray(verts, float), faces)
    tree = Tree(vol, centre_tree(vol, detail))
    legs = sorted(limbs(tree)[1], key=lambda l: -l.free)[:8]
    if len(legs) < 6:
        return None
    near = cKDTree(verts)
    tips = np.stack([frames[:, near.query(l.tip, 20)[1]].mean(1) for l in legs], 1).astype(float)
    spread = tips - tips.mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("tki,tkj->tij", spread, spread))[1][:, :, 0]
    n *= np.sign(n[:, 1:2])
    n = _unit(np.median(n, 0))
    angle = np.degrees(np.arccos(np.clip(n[1], -1, 1)))
    if not 6 < angle < 50:
        return None
    v, c = np.cross(n, UP), n[1]
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def recognise(tree, asked=False):
    """The pairs of legs from front to back, the pair of palps, the axis of the body; or None."""
    from .skeleton import Body
    size = np.ptp(tree.vol.points, axis=0).max()
    hub, legs = limbs(tree)
    if len(legs) < 6:
        return None
    centre = tree.points[hub]
    flesh = trunk(tree, legs)
    # Palps or feelers are the two shortest, next to four pairs of legs or well shorter than three.
    legs = sorted(legs, key=lambda l: -l.free)[:10]
    short, usual = [], np.median([l.free for l in legs[:-2]])
    if len(legs) == 10 or len(legs) == 8 and max(l.free for l in legs[-2:]) < .6 * usual:
        legs, short = legs[:-2], legs[-2:]
    elif len(legs) % 2:
        legs = legs[:-1]
    if len(flesh) < 30:
        return None
    flat = (flesh - flesh.mean(0))[:, [0, 2]]
    w, V = np.linalg.eigh(flat.T @ flat)
    long = np.array([V[0, 1], 0, V[1, 1]])
    stretch = 1 - np.sqrt(max(w[0], 0) / max(w[1], 1e-12))
    best = None
    for a in np.radians(np.arange(0, 180, 3)):
        ahead = np.array([np.sin(a), 0, np.cos(a)])
        left = np.cross(UP, ahead)
        for shift in (-.05, 0., .05):
            side = np.array([(l.mid - centre) @ left - shift * size for l in legs])
            turn = np.array([np.arctan2(abs(s), (l.mid - centre) @ ahead) for l, s in zip(legs, side)])
            L, R = ([i for i in np.argsort(turn) if (side[i] > 0) == s] for s in (True, False))
            while len(L) != len(R):  # one leg out of sight or one part too many
                many = L if len(L) > len(R) else R
                if len(many) < 4:
                    break
                many.remove(min(many, key=lambda i: legs[i].free))
            if len(L) != len(R) or len(L) < 3:
                continue
            p = np.array([[(legs[i].base - centre, legs[i].mid - centre) for i in s] for s in (L, R)])  # (2, pairs, 2, 3)
            x, z = p @ left, p @ ahead
            middle = np.median(x[0] + x[1]) / 2
            off = np.abs(x[0] + x[1] - 2 * middle) + np.abs(z[0] - z[1])
            free = np.array([[legs[i].free for i in s] for s in (L, R)])
            cost = float(off.mean() / np.median(free) + .5 * (np.abs(free[0] - free[1]) / free.sum(0)).mean())
            cost += .5 * stretch * (1 - abs(ahead @ long)) + .12 * (len(legs) - 2 * len(L))
            apart = float(((x[0, :, 1] - x[1, :, 1]) / free.sum(0)).min())  # a neck and a tail are no pair of legs
            if best is None or cost < best[0]:
                best = cost, ahead, left, L, R, centre + middle * left, apart
    if best is None:
        return None
    cost, ahead, left, L, R, middle, apart = best
    # All legs leave the body at about the same distance from its middle: an abdomen hides where the last ones do.
    far = 1.2 * np.median([l.start * l.line.length for l in legs])
    for l in legs:
        if l.start * l.line.length > far:
            l.begin(far / l.line.length)
    if not asked:  # legs that go out to all sides and down to the ground, two by two: four-legged animals stand on theirs
        down = np.mean([(legs[i].base - legs[i].tip)[1] > .06 * legs[i].free for i in L + R])
        out = np.mean([np.linalg.norm((legs[i].tip - legs[i].base)[[0, 2]]) / legs[i].free for i in L + R])
        if cost > .5 or down < .7 or out < .42 or apart < .15:
            return None
    # The legs stand on the front part of the body: behind them hangs the abdomen.
    bases = np.mean([legs[i].base for i in L + R], 0)
    if (bases - flesh.mean(0)) @ ahead < 0:
        ahead, left, L, R = -ahead, -left, R[::-1], L[::-1]
    pairs = [(legs[a], legs[b]) for a, b in zip(L, R)]
    body = Body()
    body.palps = None
    if len(short) < 2:  # curled up or half sunk into the head: in front of the legs a shorter one counts too
        usual, thick = np.median([l.free for q in pairs for l in q]), np.median([l.thick for q in pairs for l in q])
        rest = [Limb(tree, hub, l) for l in tree.leaves if l != hub and l not in [x.leaf for q in pairs for x in q]]
        rest = [l for l in rest if l.free > max(.3 * usual, 5 * l.thick) and l.thick < 1.6 * thick and (l.tip - bases) @ ahead > .12 * size]
        short = sorted(rest, key=lambda l: -l.free)[:2]
    if len(short) == 2:  # one on each side of the head
        a, b = sorted(short, key=lambda l: -((l.mid - middle) @ left))
        if ((a.mid - b.mid) @ left) > 0 and min((l.tip - bases) @ ahead for l in short) > 0:
            body.palps = a, b
    body.kind, body.pairs, body.hub, body.ahead, body.side, body.middle = "spider", pairs, hub, ahead, left, middle
    body.score = 2.2 * float(np.exp(-1.5 * cost))
    return body


def skeleton(tree, motion, body, log=print):
    """A short trunk that carries the legs, a head, the abdomen as a tail, and every leg from its coxa to its tip."""
    from .skeleton import Skeleton, _pivot, place
    sk, ahead, left, size = Skeleton(), body.ahead, body.side, np.ptp(tree.vol.points, axis=0).max()
    flesh = trunk(tree, [l for pair in body.pairs + ([body.palps] if body.palps else []) for l in pair])
    x, z = (flesh - body.middle) @ left, (flesh - body.middle) @ ahead
    core = np.abs(x) < 1.02 * np.percentile(np.abs(x), 97)
    flesh, x, z = flesh[core], x[core], z[core]
    at = lambda pairs: float(np.mean([(l.base - body.middle) @ ahead for pair in pairs for l in pair]))

    def inside(s):
        """The middle of the body at this place of its axis, on the plane of symmetry."""
        near = np.abs(z - s) < .02 * size
        if near.sum() < 12:
            near = np.argsort(np.abs(z - s))[:40]
        p = body.middle + s * ahead
        p[1] = flesh[near][:, 1].mean()
        return p
    n = len(body.pairs)
    front = body.pairs[:n // 2]
    back = at(body.pairs[n // 2:])
    fore = max(at(front), back + .04 * size)
    nose, end = float(np.percentile(z, 99.7)), float(np.percentile(z, .3))
    nose = max(nose, fore + .05 * size)
    sk.add("pelvis", None, inside(back))
    sk.add("spine_01", "pelvis", inside(back + .5 * (fore - back)))
    sk.add("chest", "spine_01", inside(fore))
    sk.add("head", "chest", inside(fore + .5 * (nose - fore)))
    sk.add("head_end", "head", inside(nose))
    last = at(body.pairs[-1:])
    if last - end > .06 * size:  # the abdomen, from the waist
        steps = np.linspace(end, last, 40)
        area = np.array([(np.abs(z - s) < .012 * size).sum() for s in steps], float)
        area = np.convolve(np.pad(area, 2, mode="edge"), np.ones(5) / 5, "valid")
        big = int(area[:30].argmax())
        waist = steps[big + int(area[big:].argmin())]
        sk.add("tail_01", "pelvis", inside(waist))
        sk.add("tail_02", "tail_01", inside(waist + .42 * (end - waist)))
        sk.add("tail_end", "tail_02", inside(end))

    def pair(two, spec, mark, parent, coxa):
        paths, starts = [l.line for l in two], [l.start for l in two]
        data = [motion.bend(p) for p in paths]
        if coxa:  # the femur turns a little outside of the body: at the place where most of the bending is
            shift = []
            for p, (bend, _), s in zip(paths, data, starts):
                if bend is not None:
                    g = np.linspace(-.03, .12, 31)
                    e = np.interp(s + g, p.u, bend)
                    shift.append(g[int((e / max(e.max(), 10.) - .5 * ((g - .03) / .06) ** 2).argmax())])
            starts = [s + float(np.mean(shift)) if shift else s for s in starts]
        fractions = place(paths, [d[0] for d in data], spec["priors"], spec["sigma"], starts)
        for side, l, start, (_, fit) in zip("LR", two, starts, data):
            us = [start] + [start + f * (1 - start) for f in fractions]
            previous = parent
            if coxa:
                previous = sk.add("%s_%s_coxa" % (side, mark), previous, l.line.at(max(.01, start - 1.6 * l.thick / l.line.length)))
            for name, u in zip(spec["names"], us):
                previous = sk.add("%s_%s_%s" % (side, mark, name), previous, _pivot(motion, fit, l.line, u))
            sk.add("%s_%s_%s" % (side, mark, spec["names"][-1]), previous, l.line.at(.99))
    if body.palps:
        pair(body.palps, PALP, "palp", "head", False)
    for i, two in enumerate(body.pairs):
        pair(two, LEG, "leg%d" % (i + 1), "chest" if i < n // 2 else "pelvis", True)
    log("%d legs%s" % (2 * n, ", palps or feelers" if body.palps else ""))
    return sk


def planted(rig, rot, pos, points, W):
    """The neutral stand: every foot on the ground, whatever its leg was doing in the first frame."""
    from . import rig as rigging
    rot, pos = rot.copy(), pos.copy()
    legs = [l["joints"] for l in rig.limbs if l["type"] == "leg"]
    mine = [np.flatnonzero(W[:, q[-1]:q[-1] + 1].sum(1) + W[:, [c for c, p in enumerate(rig.parent) if p == q[-1]]].sum(1) > .5) for q in legs]
    ends = [next((c for c, p in enumerate(rig.parent) if p == q[-1]), q[-1]) for q in legs]

    def low(k):
        if len(mine[k]) < 8:
            return pos[ends[k], 1]
        return np.percentile(rigging.skin(points[mine[k]], W[mine[k]], rig.pos, rot[None], pos[None])[0][:, 1], 3)
    ground = min(low(k) for k in range(len(legs)))
    for k, q in enumerate(legs):
        below = [j for j in range(len(pos)) if rigging._under(rig.parent, j, q[0])]
        for _ in range(12):
            gap = low(k) - ground
            if abs(gap) < 1e-4 * np.ptp(points[:, 1]):
                break
            out = (pos[ends[k]] - pos[q[0]]) * [1, 0, 1]
            axis, reach = np.cross(UP, _unit(out)), max(np.linalg.norm(out), 1e-6)
            R = rigging.exp_map(axis * np.clip(gap / reach, -.25, .25))
            at = pos[q[0]].copy()
            for j in below:
                rot[j], pos[j] = R @ rot[j], at + R @ (pos[j] - at)
    return rot, pos
