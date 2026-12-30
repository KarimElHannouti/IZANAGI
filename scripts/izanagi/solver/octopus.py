"""An octopus, a squid, a sea anemone: soft arms without joints around one body.

It is found like a spider, by the limbs that leave from one place, but its arms get thinner all the way to the tip and
bend anywhere. So every arm is a chain of short bones, and in the neutral pose all of them lie stretched out like a star,
the way riggers model it: curls then unroll from there."""
import numpy as np

from . import spider

UP = np.array([0., 1., 0.])
BONES = 8  # of every arm


def _taper(l):
    n = np.interp([l.start + .12 * (1 - l.start), l.start + .88 * (1 - l.start)], l.line.u, l.line.r)
    return n[0] / max(n[1], 1e-9)


def recognise(tree, asked=False):
    body = spider.recognise(tree, True)
    if body is None:
        return None
    arms = [l for pair in body.pairs for l in pair]
    if not asked and (len(arms) < 8 or np.median([_taper(l) for l in arms]) < 2.4):
        return None
    body.kind, body.palps, body.score = "octopus", None, body.score + (.3 if not asked else 0)
    return body


def skeleton(tree, motion, body, log=print):
    from .skeleton import Skeleton, _pivot
    arms = [l for pair in body.pairs for l in pair]
    flesh = spider.trunk(tree, arms)
    hub = np.mean([l.line.at(l.start) for l in arms], 0)
    hub = body.middle + ((hub - body.middle) @ body.ahead) * body.ahead + (hub[1] - body.middle[1]) * UP
    far = np.linalg.norm(flesh - hub, axis=1)
    end = flesh[far > np.percentile(far, 98.5)].mean(0)
    end = end - ((end - body.middle) @ body.side) * body.side
    way = end - hub
    long = max(np.linalg.norm(way), 1e-9)
    along = (flesh - hub) @ way / long ** 2

    def inside(s):
        near = np.argsort(np.abs(along - s))[:max(40, int(.04 * len(flesh)))]
        p = flesh[near].mean(0)
        return p - ((p - body.middle) @ body.side) * body.side
    sk = Skeleton()
    sk.add("pelvis", None, hub)
    sk.add("head", "pelvis", inside(.28))
    sk.add("mantle", "head", inside(.55))
    sk.add("mantle_end", "mantle", hub + .985 * way)
    for i, pair in enumerate(body.pairs):
        for side, l in zip("LR", pair):
            _, fit = motion.bend(l.line)
            first, previous = max(.02, l.start * .8), "pelvis"
            for k in range(BONES):
                u = first + (.985 - first) * (k / BONES) ** 1.05
                previous = sk.add("%s_arm%d_%02d" % (side, i + 1, k + 1), previous, l.line.at(u) if k else _pivot(motion, fit, l.line, u))
            sk.add("%s_arm%d_end" % (side, i + 1), previous, l.line.at(.985))
    log("%d arms" % len(arms))
    return sk


def star(rig):
    """The neutral pose: the body level, facing +Z, every arm straight out from the middle, left and right alike."""
    from .rig import _least_turn
    names = list(rig.names)
    n, S = len(names), np.diag([-1., 1, 1])
    at = lambda x: names.index(x)
    turn = lambda a, b: _least_turn((a / np.linalg.norm(a))[None], (b / np.linalg.norm(b))[None])[0]
    arms = sorted({m[2:6] for m in names if m[2:5] == "arm"})
    left = sum(rig.pos[at("L_%s_01" % a)] - rig.pos[at("R_%s_01" % a)] for a in arms) * [1, 0, 1]
    left /= np.linalg.norm(left)
    H = np.stack([left, UP, np.cross(left, UP)])  # world to body: its left on +X, its front on +Z
    rot, pos = np.repeat(H[None], n, 0), np.zeros((n, 3))
    for j, p in enumerate(rig.parent):  # parents come first
        if p < 0:
            continue
        bone = H @ (rig.pos[j] - rig.pos[p])
        if names[j][2:5] != "arm":
            bone[0] = 0.
            pos[j] = pos[p] + bone
            continue
        other = at({"L": "R", "R": "L"}[names[j][0]] + names[j][1:])
        twin = S @ H @ (rig.pos[other] - rig.pos[rig.parent[other]])
        if names[j].endswith("_01"):
            pos[j] = pos[p] + .5 * (bone + twin)
            continue
        out = pos[at(names[j][:6] + "_01")] * [1, 0, 1]
        out /= np.linalg.norm(out)
        rot[p] = turn(rot[p] @ (rig.pos[j] - rig.pos[p]), out) @ rot[p]
        rot[j] = rot[p]
        pos[j] = pos[p] + out * .5 * (np.linalg.norm(bone) + np.linalg.norm(twin))
    return rot, pos
