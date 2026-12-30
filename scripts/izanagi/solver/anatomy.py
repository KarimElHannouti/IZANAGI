"""Where a rigger puts the joints of a quadruped.

The centre lines of the body say which part is which, but bones do not run in the middle of the
flesh: the spine is close to the back, knees and wrists close to the front of the leg, elbows and
hocks close to its back. The proportions here are measured on production rigs."""
import numpy as np

UP = np.array([0., 1., 0.])


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


class Skin:
    def __init__(self, verts, faces):
        self.v, self.t = verts, faces
        self.a, self.b, self.c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        self.e1, self.e2 = self.b - self.a, self.c - self.a

    def hits(self, o, d):
        """Sorted distances along the ray to the skin."""
        p = np.cross(d, self.e2)
        det = (self.e1 * p).sum(1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = o - self.a
        u = (s * p).sum(1) * inv
        q = np.cross(s, self.e1)
        v = (q @ d) * inv
        t = (self.e2 * q).sum(1) * inv
        t = np.sort(t[ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 1e-9)])
        return t[np.r_[True, np.diff(t) > 1e-6]] if len(t) else t

    def exit(self, o, d, default):
        """From a point inside: distance to the surface."""
        t = self.hits(o, d)
        return float(t[0]) if len(t) % 2 == 1 else default

    def inside(self, o):
        return sum(len(self.hits(o, np.array(d))) % 2 for d in ((.12, .98, .15), (.9, .3, -.3), (-.3, -.8, .5))) >= 2


def across(d, axis):
    return unit(d - (d @ axis) * axis)


def quadruped(names, pos, tree, body, verts, faces, log=None, motion=None, seen=None):
    """Better places for the joints found by the detector, in the same pose."""
    skin = Skin(verts, faces)
    at = {n: i for i, n in enumerate(names)}
    J = {n: np.array(pos[i], float) for n, i in at.items()}
    P, Q = body.legs, body.arms
    f = unit((J["chest"] - J["pelvis"]) * [1, 0, 1])
    left = np.cross(UP, f)
    base = J.get("tail_01", J["pelvis"] - .25 * (J["chest"] - J["pelvis"]))
    # ---- the trunk, as a curve seen from above, from the base of the tail to the neck
    spine = tree.line(P["m"], Q["m"]).p
    neck = tree.line(Q["m"], body.head)
    flat = np.concatenate([[base], spine, neck.p[neck.u < .75]])
    along = (flat - base) @ f
    keep = [0]
    for i in range(1, len(flat)):  # always forward
        if along[i] > along[keep[-1]] + 1e-6:
            keep.append(i)
    flat, along = flat[keep], along[keep]
    line = lambda s: np.array([np.interp(s, along, flat[:, k]) for k in range(3)])
    # where the front legs carry the body
    limbs = {}
    for pair, first in ((P, "hip"), (Q, "front_shoulder")):
        for tip in (pair["a"], pair["b"]):
            path = tree.line(pair["m"], tip)
            mid = path.at(.55)
            side = min("LR", key=lambda s: np.linalg.norm(mid - (J[s + "_" + ("knee" if first == "hip" else "front_elbow")] + J[s + "_" + ("hock" if first == "hip" else "front_wrist")]) / 2))
            limbs[side + "_" + first] = path
    if len(limbs) < 4:
        return np.array(pos, float)

    def top(path):  # where the leg comes out of the body
        n = len(path.u)
        own = np.median(path.r[int(.35 * n): int(.8 * n)])
        fat = np.nonzero(path.r[: int(.7 * n)] > 1.45 * own)[0]
        return path.at(path.u[fat[-1]] if len(fat) else .2)
    q = np.mean([(top(limbs[s + "_front_shoulder"]) - base) @ f for s in "LR"])
    length = q / .91  # from the tail to the base of the neck
    size = length

    def section(s, depth):
        """Point of the trunk at s along the body, at a depth below the back (0..1)."""
        p, d = line(s), .03 * length
        axis = unit(line(s + d) - line(s - d) if s > d else line(s + 2 * d) - line(s))
        axis = unit(axis * [1, .35, 1])
        up = across(UP, axis)
        if not skin.inside(p):
            p = p - up * .05 * length
        a, b = skin.exit(p, up, .15 * length), skin.exit(p, -up, .15 * length)
        return p + up * (a - depth * (a + b)), up, a + b

    out = dict(J)
    pelvis = .10 * length
    chest = q - .10 * length
    trunk = sorted([n for n in names if n.startswith("spine")])
    out["pelvis"] = section(pelvis, .20)[0]
    for i, n in enumerate(trunk):
        out[n] = section(pelvis + (chest - pelvis) * (i + 1) / (len(trunk) + 1), .19)[0]
    out["chest"] = section(chest, .21)[0]
    out["neck_01"], up_n, _ = section(q + .09 * length, .30)
    # ---- head
    around = verts[np.linalg.norm(verts - J["head"], axis=1) < .32 * length]
    ahead = around[(around - out["neck_01"]) @ unit(J["head"] - out["neck_01"]) > .10 * length]
    if len(ahead) > 20:
        c = ahead.mean(0)
        best = None
        for yaw in np.radians(np.arange(-75, 76, 7.5)):
            d = np.cos(yaw) * f + np.sin(yaw) * left
            d = unit(d * np.cos(.30) - UP * np.sin(.30))
            r = (ahead - c) @ d
            reach = np.sort(r)[-max(3, len(r) // 200):].mean() - .09 * length * abs(yaw)
            if best is None or reach > best[0]:
                best = reach, d
        d = best[1]
        r = (ahead - c) @ d
        nose = ahead[r > r.max() - .012 * length].mean(0)
        out["head_end"] = nose
        chord = nose - out["neck_01"]
        k = min(.28 * length, .55 * np.linalg.norm(chord))
        p = neck.p[neck.u > .15]
        p = p[np.abs(np.linalg.norm(p - nose, axis=1) - k).argmin()]
        # behind the face, in the upper half
        back = across(-d, UP)
        skull = p
        for short in (1., .92, .84):
            guess = nose + short * k * unit(back * .95 + UP * .20)
            if skin.inside(guess):
                skull = guess
                break
        up = across(UP, unit(nose - out["neck_01"]))
        a, b = skin.exit(skull, up, 0), skin.exit(skull, -up, 0)
        if 0 < a + b < .5 * length:
            skull = skull + up * (a - .44 * (a + b))
        out["head"] = skull
        m = (out["neck_01"] + skull) / 2
        if "neck_02" in out:
            a, b = skin.exit(m, up, 0), skin.exit(m, -up, 0)
            out["neck_02"] = m + up * (a - .42 * (a + b)) if 0 < a + b < .6 * length else m
        long = sorted(n for n in names if n.startswith("neck_"))
        if len(long) > 2:  # a long neck keeps its own curve
            p, first, last = neck.p, np.abs(np.linalg.norm(neck.p - out["neck_01"], axis=1)).argmin(), np.abs(np.linalg.norm(neck.p - skull, axis=1)).argmin()
            p = p[first:last + 1] if last > first + 3 else np.array([out["neck_01"], skull])
            way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            for i, n in enumerate(long[1:], 1):
                s = i / len(long)
                x = np.array([np.interp(s * way[-1], way, p[:, c]) for c in range(3)])
                x += (1 - s) * (out["neck_01"] - p[0]) + s * (skull - p[-1])
                a, b = skin.exit(x, up, 0), skin.exit(x, -up, 0)
                out[n] = x + up * (a - .42 * (a + b)) if 0 < a + b < .6 * length else x
    # ---- legs
    wrists, balls = .30, {}
    if motion is not None:
        front = [limbs[s + "_front_shoulder"] for s in "LR"]
        wrists = knee_height(front, motion)
        balls = {first: fetlock([limbs[s + "_" + first] for s in "LR"]) for first in ("hip", "front_shoulder")}
        if seen is not None:
            seen.update(balls)
        if log and (abs(wrists - .30) > .05 or any(balls.values())):
            log("Legs: the front knee bends at %.0f%% of the leg%s" % (100 * wrists, ", and every leg has one more joint low down, right above the toes or the hoof" if any(balls.values()) else ""))
    for s in "LR":
        out_ = left if s == "L" else -left
        # hind leg
        path = limbs[s + "_hip"]
        p, up, thick = section(.05 * length, .20)
        p = p - up * .075 * length
        wide = skin.exit(p, out_, .16 * length)
        hip = out[s + "_hip"] = p + out_ * min(.65 * wide, .16 * length)
        hock, paw, tip = foot(skin, path, hip, f, verts, True, .30, balls.get("hip"), [q for q in limbs.values() if q is not path])
        out[s + "_hock"], out[s + "_paw"], out[s + "_paw_end"] = hock, paw, tip
        axis = hock - hip
        D = np.linalg.norm(axis)
        m, fwd = hip + .58 * axis, across(f, unit(axis))
        out[s + "_knee"] = m + fwd * min(.74 * skin.exit(m, fwd, .4 * D), .36 * D)
        if getattr(body, "raptor", False):  # small arms: they stay where the model and its motion put them
            out[s + "_scapula"] = out["chest"] + (J[s + "_front_shoulder"] - out["chest"]) * [.7, .35, .4]
            continue
        # front leg
        path = limbs[s + "_front_shoulder"]
        p, up, thick = section(q + .015 * length, .20)
        a = skin.exit(p + out_ * .02 * length, out_, .14 * length)
        out[s + "_scapula"] = p + up * .10 * thick + out_ * min(.55 * a, .10 * length)
        p = section(q, .55)[0] + f * .115 * length
        a = skin.exit(p, out_, .10 * length)
        sh = p + out_ * min(.74 * a, .15 * length)
        gap = skin.exit(sh, f, 0)
        if gap < .035 * length:
            sh = sh - f * (.035 * length - gap)
        out[s + "_front_shoulder"] = sh
        wrist, paw, tip = foot(skin, path, sh, f, verts, False, wrists, balls.get("front_shoulder"), [q for q in limbs.values() if q is not path])
        out[s + "_front_wrist"], out[s + "_front_paw"], out[s + "_front_paw_end"] = wrist, paw, tip
        axis = wrist - sh
        D = np.linalg.norm(axis)
        m, bwd = sh + .47 * axis, across(-f, unit(axis))
        # the leg's own middle at that height, not the middle of the chest
        g = path.p[path.u > .2]
        g = g[np.abs((g - m) @ unit(axis)).argmin()]
        m = m + out_ * ((g - m) @ out_) * .6
        out[s + "_front_elbow"] = m + bwd * min(.76 * skin.exit(m, bwd, .32 * D), .30 * D)
    # ---- tail: starts on the spine
    if "tail_01" in out:
        b = section(0, .22)[0]
        if np.linalg.norm(b - out["tail_01"]) < .12 * length:
            out["tail_01"] = .5 * (b + out["tail_01"])
    if getattr(body, "raptor", False):
        _two_legs(names, out, J, limbs, top, section, base, skin, verts, f, left, length)
    return np.array([out[n] for n in names])


def _two_legs(names, out, J, limbs, top, section, base, skin, verts, f, left, length):
    """A raptor stands over its feet: the hips are far in front of the tail, above the thighs, and the whole foot carries."""
    along, spots = [], {}
    for s in "LR":
        thigh = top(limbs[s + "_hip"])
        along.append((thigh - base) @ f - .05 * length)
        spots[s] = thigh
    s0 = max(float(np.mean(along)), .06 * length)
    out["pelvis"] = section(s0, .24)[0]
    chest = (out["chest"] - base) @ f
    trunk = sorted(n for n in names if n.startswith("spine"))
    for i, n in enumerate(trunk):
        out[n] = section(s0 + (chest - s0) * (i + 1) / (len(trunk) + 1), .22)[0]
    if "tail_01" in out:
        out["tail_01"] = section(max(s0 - .20 * length, 0), .26)[0] if s0 > .12 * length else J["tail_01"]
    tail = sorted(n for n in names if n.startswith("tail_") and n != "tail_end")
    if len(tail) > 2:  # evenly to the tip, on its own curve
        line = np.array([out["tail_01"]] + [J[n] for n in tail[1:]] + [J["tail_end"]])
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        for i, n in enumerate(tail[1:], 1):
            out[n] = np.array([np.interp(way[-1] * i / len(tail), way, line[:, c]) for c in range(3)])
    # the head: the joint sits where the neck enters the skull
    if "head_end" in out and "neck_03" in out:
        nose, long = out["head_end"], sorted(n for n in names if n.startswith("neck_"))
        chain = np.array([out[n] for n in long] + [out["head"], nose])
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
        skull = max(way[-1] - .36 * length, .55 * way[-1])
        at = lambda d: np.array([np.interp(d, way, chain[:, c]) for c in range(3)])
        out["head"] = at(skull)
        for i, n in enumerate(long):
            out[n] = at(skull * i / len(long))
    floor = verts[:, 1].min()
    for s in "LR":
        out_ = left if s == "L" else -left
        p = section(s0, .42)[0]
        wide = skin.exit(p, out_, .16 * length)
        side = (spots[s] - p) @ out_
        hip = out[s + "_hip"] = p + out_ * np.clip(.8 * side, .03 * length, max(.7 * wide, .04 * length))
        hock = out[s + "_hock"]
        axis = hock - hip
        D = np.linalg.norm(axis)
        m, fwd = hip + .52 * axis, across(f, unit(axis))
        m = m + out_ * ((limbs[s + "_hip"].at(.45) - m) @ out_) * .6
        out[s + "_knee"] = m + fwd * min(.72 * skin.exit(m, fwd, .4 * D), .40 * D)
        # the foot: all toes together
        high = hock[1] - floor
        mine, other = (np.min(np.linalg.norm(verts[:, None] - limbs[o + "_hip"].p[None, 24::2], axis=2), axis=1) for o in (s, "LR".replace(s, "")))
        near = verts[(mine < other) & (verts[:, 1] < floor + .55 * high) & (np.abs((verts - hock) @ out_) < 1.1 * high) & ((verts - hock) @ f > -.35 * high) & ((verts - hock) @ f < 2.2 * high)]
        if len(near) < 20:
            continue
        ahead = (near - hock) @ f
        lo, hi = np.percentile(ahead, 1), np.percentile(ahead, 99)
        broad = near[ahead > lo + .4 * (hi - lo)] @ out_
        middle = (np.percentile(broad, 2) + np.percentile(broad, 98)) / 2
        put = lambda share, y: hock + f * (lo + share * (hi - lo)) + out_ * (middle - hock @ out_) + UP * (floor + y * high - hock[1])
        out[s + "_paw"], out[s + "_paw_end"] = put(.36, .24), put(.94, .07)


def biped(names, pos, verts, faces):
    """The spine of a human runs in the back third of the trunk, the neck a little behind its middle."""
    skin, at = Skin(verts, faces), {n: i for i, n in enumerate(names)}
    out = np.array(pos, float)
    if any(n not in at for n in ("pelvis", "chest", "neck", "L_hip", "R_hip")):
        return out
    left = unit((out[at["L_hip"]] - out[at["R_hip"]]) * [1, 0, 1])
    f = np.cross(left, UP)
    chain = ["pelvis"] + sorted(n for n in names if n.startswith("spine")) + ["chest", "neck", "head"]
    old = np.array(pos, float)
    for k, name in enumerate(chain[:-1]):
        p = old[at[name]]
        a, b = old[at[chain[max(k - 1, 0)]]], old[at[chain[k + 1]]]
        fwd = across(f, unit(b - a))
        if not skin.inside(p):
            continue
        front, back = skin.exit(p, fwd, 0), skin.exit(p, -fwd, 0)
        if 0 < front + back < .5 * np.ptp(verts, axis=0).max():
            share = {"pelvis": .46, "neck": .42}.get(name, .30)
            out[at[name]] = p + fwd * (share * (front + back) - back)
    move = out[at["pelvis"]] - old[at["pelvis"]]
    for s in "LR":  # the hips are beside the pelvis, the collar bones start in front of the spine
        out[at[s + "_hip"]] += .6 * move
    return out


def perched(tree, body, verts, faces):
    """Joints of a bird with folded wings: [(name, parent, position)].

    The part of the leg that shows starts at the heel, which bends backwards; the thigh is inside the
    body. A folded wing goes back to the elbow, forward again to the wrist, and its hand lies along
    the body to the tail."""
    skin, P = Skin(verts, faces), body.legs
    head, tail = tree.line(P["m"], body.head), tree.line(P["m"], body.tail)
    f = unit((head.at(1.) - tail.at(1.)) * [1, 0, 1])
    left = np.cross(UP, f)
    floor = verts[:, 1].min()

    def leaves_at(path, lo=.35, hi=.8, more=1.45, last=.7):
        n = len(path.u)
        own = np.median(path.r[int(lo * n): int(hi * n)])
        fat = np.nonzero(path.r[: int(last * n)] > more * own)[0]
        return float(path.u[fat[-1]]) if len(fat) else .2
    un = leaves_at(head, .5, .8)
    base, back = head.at(un), tail.at(1.)
    trunk = np.concatenate([tail.p[::-1], head.p[head.u <= un]])
    along = (trunk - back) @ f
    keep = [0]
    for i in range(1, len(trunk)):
        if along[i] > along[keep[-1]] + 1e-6:
            keep.append(i)
    trunk, along = trunk[keep], along[keep]
    size = along[-1]  # from the tip of the tail to the base of the neck
    line = lambda s: np.array([np.interp(s, along, trunk[:, k]) for k in range(3)])

    def section(s, depth):
        p = line(s)
        a, b = skin.exit(p, UP, .1 * size), skin.exit(p, -UP, .1 * size)
        return p + UP * (a - depth * (a + b)), a + b

    def beside(s, depth, share, side):
        p = section(s, depth)[0]
        d = left if side == "L" else -left
        return p + d * share * skin.exit(p, d, .15 * size)
    legs = {}
    for tip in (P["a"], P["b"]):
        path = tree.line(P["m"], tip)
        legs["L" if (path.at(.6) - tree.points[P["m"]]) @ left > 0 else "R"] = path
    if len(legs) < 2:
        raise ValueError("both legs are on the same side")
    joints, feet = [], {}
    for s, path in legs.items():
        u = leaves_at(path)
        heel = path.at(u)
        height = heel[1] - floor
        rest = path.p[path.u >= u]
        low = np.nonzero(rest[:, 1] < floor + .22 * height)[0]
        ankle = rest[low[0]] if len(low) else path.at(.75)
        near = verts[(np.linalg.norm(verts - ankle, axis=1) < 1.6 * height) & (verts[:, 1] < floor + .25 * height)]
        near = near[np.abs((near - ankle) @ left) < .6 * height]
        toe = near[(near @ f).argmax()] if len(near) else path.at(1.)
        reach = max((toe - ankle) @ f, .2 * height)
        toe = ankle + f * .94 * reach + left * ((toe - ankle) @ left) * .6
        toe[1] = floor + .04 * height
        ball = ankle + .38 * (toe - ankle)
        ball[1] = floor + .07 * height
        at = (heel - back) @ f
        thick = section(at, .5)[1]
        hip = heel + UP * .38 * thick + f * .10 * thick
        inward = left * ((line(at) - hip) @ left)
        feet[s] = hip + .15 * inward, heel, ankle, ball, toe, at
    hips = np.mean([feet[s][5] for s in "LR"])
    neck = size - .02 * size
    pelvis, chest = hips - .06 * size, neck - .06 * size
    joints.append(("pelvis", None, section(pelvis, .26)[0]))
    joints.append(("spine_01", "pelvis", section((pelvis + chest) / 2, .26)[0]))
    joints.append(("chest", "spine_01", section(chest, .34)[0]))
    # the skull is the widest part after the neck
    n = len(head.u)
    k = np.nonzero(head.u > un + .45 * (1 - un))[0]
    us = float(head.u[k[head.r[k].argmax()]])
    previous = "chest"
    for i in range(3):
        previous = joints[-1][0] if i == 0 else previous
        joints.append(("neck_%02d" % (i + 1), previous, head.at(un + (us - un) * i / 3.)))
        previous = "neck_%02d" % (i + 1)
    joints.append(("head", previous, head.at(us)))
    joints.append(("head_end", "head", head.at(.985)))
    centre = joints[2][2]
    rump = lambda q: pelvis * (1 - q)  # from the pelvis to the tip of the tail
    for s in "LR":
        shoulder = beside(chest - .02 * size, .30, .62, s)
        wing = [("clavicle", centre + .4 * (shoulder - centre)), ("wing_shoulder", shoulder), ("wing_elbow", beside(chest + .8 * (pelvis - chest), .22, .80, s)),
                ("wing_wrist", beside(chest + .06 * (pelvis - chest), .42, .86, s)), ("wing_tip", beside(rump(.30), .34, .84, s)), ("wing_end", beside(rump(.72), .32, .80, s))]
        previous = "chest"
        for name, p in wing:
            joints.append((s + "_" + name, previous, p))
            previous = s + "_" + name
    for s in "LR":
        previous = "pelvis"
        for name, p in zip(("hip", "knee", "ankle", "ball", "toe_end"), feet[s]):
            joints.append((s + "_" + name, previous, p))
            previous = s + "_" + name
    joints += [("tail_01", "pelvis", section(rump(.50), .45)[0]), ("tail_02", "tail_01", section(rump(.76), .45)[0]), ("tail_end", "tail_02", tail.at(.985))]
    return joints


def _profile(path, values, arcs):
    """Values along a leg at distances from its tip, in lengths of the free leg."""
    arc = (1 - path.u) * path.length / np.linalg.norm(path.at(1.) - path.at(.22))
    return np.interp(arcs, arc[::-1], np.asarray(values)[::-1])


def knee_height(paths, motion):
    """Where the front legs bend between elbow and foot, from the tip: low in a dog, half-way up in a horse."""
    arcs = np.linspace(.22, .58, 73)
    seen = []
    for path in paths:
        bend, _ = motion.bend(path)
        if bend is not None:
            b = _profile(path, bend, arcs)
            seen.append(b / max(b.max(), 10.))
    if not seen:
        return .30
    return float(arcs[(4 * np.mean(seen, 0) - .5 * ((arcs - .33) / .2) ** 2).argmax()])


def fetlock(paths):
    """A knob above the hoof on both legs: its distance from the tip, or None."""
    arcs = np.linspace(.04, .30, 105)
    r = np.mean([_profile(p, p.r, arcs) / np.linalg.norm(p.at(1.) - p.at(.22)) for p in paths], 0)
    step = 24  # .06
    inner = np.arange(step, len(arcs) - step)
    inner = inner[(arcs[inner] > .11) & (arcs[inner] < .21)]
    k = inner[r[inner].argmax()]
    each = [_profile(p, p.r, arcs[[k - step, k, k + step]]) for p in paths]
    return float(arcs[k]) if all(e[1] > 1.07 * max(e[0], e[2]) for e in each) else None


def foot(skin, path, start, f, verts, hind, share=.30, knob=None, others=()):
    """Hock or wrist, ball of the foot and toe tip of one leg. share: how far up the wrist is, knob: the fetlock. others: the paths of the other legs, whose feet may be right next to this one."""
    end = path.at(1.)
    reach = np.linalg.norm(end - start)
    p = path.p
    arc = (1 - path.u) * path.length  # from the tip
    # the bend of the hock: the furthest back point of the lower leg
    low = (arc > .16 * reach) & (arc < .55 * reach)
    default = np.abs(arc - (.33 if hind else share) * reach).argmin()
    i = default
    if hind and low.any():
        a, b = p[np.abs(arc - .62 * reach).argmin()], p[np.abs(arc - .06 * reach).argmin()]
        back = across(-f, unit(b - a))
        dev = (p - a) @ back
        dev[~low] = -1e9
        if dev.max() > .035 * reach:
            i = int(dev.argmax())
    c = p[i]
    k = max(1, len(p) // 20)
    axis = unit(p[min(i + k, len(p) - 1)] - p[max(i - k, 0)])
    fwd = across(f, axis)
    a, b = skin.exit(c, fwd, 0), skin.exit(c, -fwd, 0)
    if 0 < a + b < .5 * reach:
        joint = c + fwd * (a - (.72 if hind else .34) * (a + b))
    else:
        joint = c
    # the foot
    near = verts[np.linalg.norm(verts - end, axis=1) < .20 * reach]
    if len(others) and len(near):
        far = lambda q: np.linalg.norm(near[:, None] - q.p[q.u > .5][None], axis=2).min(1)
        near = near[far(path) < np.min([far(q) for q in others], 0)]
    near = near[(near - joint) @ unit(end - joint) > .25 * np.linalg.norm(end - joint)]
    if len(near) < 12:
        return joint, p[np.abs(arc - .1 * reach).argmin()], end
    down = unit(end - joint)
    planted = -down[1] > .6 and end[1] - verts[:, 1].min() < .16 * reach  # in the air, a foot hangs from the leg
    sole = near @ -UP if planted else near @ down
    g = near[sole > sole.max() - .10 * reach]
    d = f if planted else unit(down + .35 * f)
    r = (g - joint) @ d
    toe = g[r > r.max() - .02 * reach].mean(0)
    if planted:
        floor = near[:, 1].min()
        side = np.cross(UP, f)
        ball = joint + f * ((toe - joint) @ f) * (.45 if hind else .42)
        mid = g[np.abs((g - ball) @ f) < .05 * reach]
        if len(mid) > 4:
            ball = ball + side * (((mid @ side).min() + (mid @ side).max()) / 2 - ball @ side)
        ball[1] = floor + .085 * reach
        toe = toe - f * .02 * reach
        toe[1] = floor + .04 * reach
    else:
        ball = joint + .72 * (toe - joint)
    if knob:
        ball = p[np.abs(arc - knob * reach).argmin()]
    return joint, ball, toe
