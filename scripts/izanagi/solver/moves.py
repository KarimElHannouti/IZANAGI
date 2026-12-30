"""What IZANAGI learns from the motion a person says is right.

A lesson holds two motions of the same rig: the one IZANAGI made by itself, and the one after pins and keys. Both are read
as every joint's bend away from the neutral pose, in the axes of the body, so a neck is a neck on any rig, and left teaches
right. A Gaussian process learns how the second follows from the first: "the head hangs too low in a run", "the hock folds too
much over a foot that stands". The next motion gets those corrections. Feet that stand stay where they are, and where a
correction works against the outline in the footage it is held back."""
import numpy as np

from .lessons import _base, _common

KINDS = ("biped", "quadruped", "bird", "dinosaur", "spider")
SCALE, HEIGHT = .25, .03  # radians; parts of the size
MOST, HIGHEST = np.radians(30.), .05
FLIP = np.array([1., -1., -1.])  # a turn in the mirror
REACH = 900
FIX = np.radians(14.)  # a larger correction repairs something that went wrong in that clip; it counts as this much of a habit
SURE = .9  # what is left of the error on rigs it has not seen, for a habit to be used


def _log(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(R, float).reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-1])


def _exp(v):
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(np.asarray(v, float).reshape(-1, 3)).as_matrix().reshape(v.shape + (3,))


def _t(R):
    return np.swapaxes(R, -1, -2)


def _soft(x, width):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(x, float), width, axis=0, mode="nearest")


def neutral_pose(rig, points, W, kind):
    """(J, 3, 3) from the rest pose of the model to the stand that all rigs share, or None."""
    import copy
    from . import neutral
    if kind not in KINDS:
        return None
    still = copy.copy(rig)
    still.R, still.P = np.eye(3)[None, None].repeat(len(rig.pos), 1), rig.pos[None]
    try:
        rot, pos = neutral.standing(still)
        rot = neutral.straighten(rig, rot, pos, points, W)
        if kind == "biped":
            rot, pos = neutral.tpose(rig, rot, pos)
    except (ValueError, IndexError):
        return None
    return rot


def bends(parent, turn):
    """(T, J, 3, 3) every joint's turn in the frame of the one above it; the root keeps its own."""
    out = turn.copy()
    for j, p in enumerate(parent):
        if p >= 0:
            out[:, j] = _t(turn[:, p]) @ turn[:, j]
    return out


def _heading(turn):
    """(T, 3, 3) which way the body faces, on the ground."""
    z = _soft(turn[:, :, 2] * [1, 0, 1], 3.)
    n = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.where(n > .15, z / np.maximum(n, 1e-9), [0, 0, 1.])
    return np.stack([np.cross([0, 1., 0], z), np.tile([0, 1., 0], (len(z), 1)), z], -1)


def _planted(T, joints, limbs, contacts, ease=0):
    """{limb: (T,) 1 while its foot stands, and `ease` frames to get there}"""
    out = []
    for l in limbs:
        w = np.zeros(T)
        for a, b, j in contacts:
            if int(j) in l or any(int(j) == k for k in l):
                t = np.arange(T)
                away = np.maximum(np.maximum(a - t, t - b), 0)
                w = np.maximum(w, np.where(away <= ease, .5 + .5 * np.cos(np.pi * away / (ease + 1.)), 0) if ease else (away == 0) * 1.)
        out.append(w)
    return out


class Clip:
    """The motion of one rig, as the lessons see it. turn: (T, J, 3, 3) from the neutral pose; root: (T, 3) where the root is."""

    def __init__(self, kind, names, parents, limbs, turn, root, size, fps, contacts=(), camera=None):
        T, J = turn.shape[:2]
        self.kind, self.names, self.parents, self.size = kind, list(names), [int(p) for p in parents], size
        L = bends(self.parents, turn)
        top = self.parents.index(-1)
        face = _heading(turn[:, top])
        L[:, top] = _t(face) @ turn[:, top]
        self.bend, self.face, self.top = L, face, top
        v = _log(L)
        speed = np.gradient(_soft(v, 1.), axis=0) * fps
        speed[np.linalg.norm(speed, axis=2) > 25.] = 0.  # a turn vector that jumps to its other side
        stand = _planted(T, J, limbs, contacts)
        leg = np.zeros((T, J))
        for l, w in zip(limbs, stand):
            leg[:, list(l)] = w[:, None]
        some = np.mean(stand, 0) if stand else np.zeros(T)
        run = np.linalg.norm(np.gradient(_soft(root, 2.), axis=0)[:, [0, 2]], axis=1) * fps / size
        seen = np.zeros((T, 3)) if camera is None else np.einsum("tba,tb->ta", face, camera - root)
        seen /= np.maximum(np.linalg.norm(seen, axis=1, keepdims=True), 1e-9)
        self.x = np.zeros((T, J, 11))
        self.x[..., :3] = v / .7
        self.x[..., 3:6] = np.clip(speed / 12., -.8, .8)
        self.x[..., 6] = .8 * leg
        self.x[..., 7] = .5 * some[:, None]
        self.x[..., 8] = .5 * np.clip(run / 2., 0, 1.5)[:, None]
        self.x[..., 9:] = .4 * seen[:, None, [0, 2]]

    def rows(self, frames, joints=None):
        """[(name, features)] of these frames, everything as if it was on the left; and how to turn an answer back."""
        joints = [j for j in range(len(self.names)) if not self.names[j].endswith("_end")] if joints is None else joints
        x, back = self.x[np.ix_(frames, joints)].copy(), np.ones((len(joints), 3))
        for k, j in enumerate(joints):
            if self.names[j].startswith("R_"):
                x[:, k] = mirror(x[:, k])
                back[k] = FLIP
        return joints, x, back


def mirror(x):
    x = np.array(x, float)
    x[..., 1:3] *= -1
    x[..., 4:6] *= -1
    x[..., 9] *= -1
    return x


# ------------------------------------------------------------------ the process that learns

class Way:
    """Gaussian process over the frames of all lessons, one for every kind of joint. A lesson also has things of its own, that
    say nothing about the next one: so many frames of one clip count as one opinion, not as a hundred."""

    def __init__(self, groups):
        """groups: {common name: (name codes, kinds, features (n, d), lesson codes, y (n, k))}"""
        self.set = 1., .2, .4
        if groups and len({l for g in groups.values() for l in g[3]}) > 1:
            some = {c: tuple(np.asarray(a)[:: max(1, len(g[4]) // 220)] for a in g) for c, g in groups.items()}
            self.set = max(((w, lin, own) for w in (.6, 1.2, 2.4) for lin in (0., .3) for own in (.15, .5, 1.5)), key=lambda s: self._likely(some, *s))
        self.groups, self.parts = groups, {}
        for c, g in groups.items():
            K = self._train(g, *self.set)
            inverse = np.linalg.inv(K)
            self.parts[c] = inverse, inverse @ g[4]

    @staticmethod
    def _alike(a, b, wide, lin):
        """a, b: (names, kinds, features)"""
        same = (.6 + .4 * (a[0][:, None] == b[0][None])) * (.15 + .85 * (a[1][:, None] == b[1][None]))
        d = np.maximum((a[2] ** 2).sum(1)[:, None] + (b[2] ** 2).sum(1)[None] - 2 * a[2] @ b[2].T, 0)
        near = np.exp(-d / (2 * wide ** 2))
        return same * (.5 + lin * (a[2] @ b[2].T) + .5 * near), near

    @classmethod
    def _train(cls, g, wide, lin, own):
        K, near = cls._alike(g, g, wide, lin)
        return K + own * (g[3][:, None] == g[3][None]) * (g[0][:, None] == g[0][None]) * (.4 + .6 * near) + .02 * np.eye(len(K))

    @classmethod
    def _likely(cls, groups, wide, lin, own):
        n, log, fit = 0, 0., 0.
        for g in groups.values():
            K = cls._train(g, wide, lin, own)
            log += np.linalg.slogdet(K)[1]
            fit = fit + np.einsum("nd,nd->d", g[4], np.linalg.solve(K, g[4]))
            n += len(K)
        return float(-.5 * n * np.log(np.maximum(fit / n, 1e-5)).sum() - .5 * len(fit) * log)

    def ask(self, common, name, kind, x):
        """(n, k) corrections for one joint."""
        if common not in self.groups:
            return None
        g = self.groups[common]
        n = len(x)
        K, _ = self._alike((np.full(n, name), np.full(n, kind), x), g, *self.set[:2])
        return K @ self.parts[common][1]


# ------------------------------------------------------------------ lessons

def lesson(clip, right, lift):
    """What is stored of a motion: the frames as they were, and what the person made of them. right: (T, J, 3, 3) turns."""
    R = bends(clip.parents, right)
    R[:, clip.top] = _t(clip.face) @ right[:, clip.top]
    y = _log(_t(clip.bend) @ R)
    return dict(move_x=clip.x.astype(np.float32), move_y=y.astype(np.float32), move_lift=(np.asarray(lift) / clip.size).astype(np.float32))


def _with_motion(lessons):
    return [l for l in lessons if "move_y" in l and len(l["move_y"])]


def _groups(lessons):
    """The rows of all lessons: {common name of a joint: (names, kinds, features, lessons, corrections)}"""
    each = {}
    for l in lessons:
        for j, n in enumerate(l["move_names"]):
            if not n.endswith("_end"):
                each.setdefault(_common(n), []).append((l, j, n))
    groups = {}
    for c, all_ in each.items():
        rows = sum(1 if n[1:2] == "_" else 2 for _, _, n in all_)
        a, b, x, l_, y = [], [], [], [], []
        for l, j, n in all_:
            T = len(l["move_y"])
            f = np.unique(np.linspace(0, T - 1, int(np.clip(REACH / rows, 5, 40))).round().astype(int))
            X, Y = np.asarray(l["move_x"][f, j], float), np.asarray(l["move_y"][f, j], float)
            Y = Y * np.minimum(1., FIX / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)) / SCALE
            ways = [(X, Y)] if n.startswith("L_") else [(mirror(X), Y * FLIP)] if n.startswith("R_") else [(X, Y), (mirror(X), Y * FLIP)]
            for u, v in ways:
                x.append(u)
                y.append(v)
                a += [_base(n)] * len(u)
                b += [l["kind"]] * len(u)
                l_ += [l["id"]] * len(u)
        groups[c] = np.array(a), np.array(b), np.concatenate(x), np.array(l_), np.concatenate(y)
    a, b, x, l_, y = [], [], [], [], []
    for l in lessons:
        j, T = l["move_names"].index(l["move_top"]), len(l["move_y"])
        f = np.unique(np.linspace(0, T - 1, int(np.clip(REACH / (2 * len(lessons)), 5, 40))).round().astype(int))
        for u in (l["move_x"][f, j], mirror(l["move_x"][f, j])):
            x.append(np.asarray(u, float))
            y.append(np.asarray(l["move_lift"][f], float)[:, None] / HEIGHT)
            a += ["height"] * len(f)
            b += [l["kind"]] * len(f)
            l_ += [l["id"]] * len(f)
    return groups, {"height": (np.array(a), np.array(b), np.concatenate(x), np.array(l_), np.concatenate(y))}


def habits(lessons, kind):
    """The joints on which the lessons of this kind agree with each other: a habit, not the repair of a single clip. One clip
    cannot tell the two apart."""
    own, keep = [l for l in lessons if l["kind"] == kind], set()
    if len(own) < 2:
        return keep
    for groups in _groups(own):
        left, was = {c: 0. for c in groups}, {c: 0. for c in groups}
        way = Way(groups)
        for c, g in groups.items():
            for i in np.unique(g[3]):
                out, rest = g[3] == i, g[3] != i
                if not rest.any():
                    continue
                K = way._train(tuple(a[rest] for a in g), *way.set)
                ask = way._alike(tuple(a[out] for a in g[:3]), tuple(a[rest] for a in g[:3]), *way.set[:2])[0]
                said = ask @ np.linalg.solve(K, g[4][rest])
                was[c] += np.mean((g[4][out] ** 2).sum(1)) ** .5
                left[c] += np.mean(((g[4][out] - said) ** 2).sum(1)) ** .5
        keep |= {c for c in groups if was[c] > 1e-6 and left[c] < SURE * was[c]}
    return keep


def learn(lessons, kind):
    """(Way for the joints, Way for the height of the body, the joints with a habit), or None"""
    lessons = _with_motion(lessons)
    if not any(l["kind"] == kind for l in lessons):
        return None
    keep = habits(lessons, kind)
    joints, height = _groups(lessons)
    return Way({c: g for c, g in joints.items() if c in keep}), Way({c: g for c, g in height.items() if c in keep}), keep


def say(ways, clip):
    """((T, J, 3) turns, (T,) height) that the lessons would change on this motion."""
    T = len(clip.x)
    y = np.zeros((T, len(clip.names), 3))
    joints, x, back = clip.rows(np.arange(T))
    for k, j in enumerate(joints):
        n = clip.names[j]
        out = ways[0].ask(_common(n), _base(n), clip.kind, x[:, k])
        if out is None:
            continue
        if n[1:2] != "_":  # the middle of the body: what it says for the mirror image counts as much
            out = .5 * (out + ways[0].ask(_common(n), _base(n), clip.kind, mirror(x[:, k])) * FLIP)
        y[:, j] = out * back[k] * SCALE
    y = _soft(y, 1.5)
    size = np.linalg.norm(y, axis=2, keepdims=True)
    y *= np.minimum(1., MOST / np.maximum(size, 1e-9))
    lift = ways[1].ask("height", "height", clip.kind, clip.x[:, clip.top])
    lift = lift[:, 0] * HEIGHT if lift is not None else np.zeros(T)
    return y, np.clip(_soft(lift, 2.), -HIGHEST, HIGHEST) * clip.size


def progress(lessons):
    """How far the motion is from what the person made of it, in degrees, without and with what the other lessons teach."""
    lessons = _with_motion(lessons)
    if len(lessons) < 2:
        return None
    before, after = [], []
    for l in lessons:
        ways = learn([o for o in lessons if o is not l], l["kind"])
        if ways is None:
            continue
        clip = Clip.__new__(Clip)
        clip.x, clip.names, clip.kind, clip.size = np.asarray(l["move_x"], float), l["move_names"], l["kind"], 1.
        clip.top = clip.names.index(l["move_top"])
        said, _ = say(ways, clip)
        own = [j for j, n in enumerate(clip.names) if not n.endswith("_end")]
        want = np.asarray(l["move_y"], float)
        before.append(np.degrees(np.linalg.norm(want[:, own], axis=2)).mean())
        after.append(np.degrees(np.linalg.norm(_log(_t(_exp(said[:, own])) @ _exp(want[:, own])), axis=2)).mean())
    return (float(np.mean(before)), float(np.mean(after))) if before else None


# ------------------------------------------------------------------ a motion with the corrections in it

def _two_bones(a, c, l1, l2, bend):
    """The joint between: a, c (T, 3) its neighbours, bend: which way it points."""
    v = c - a
    far = np.linalg.norm(v, axis=1)
    d = np.clip(far, abs(l1 - l2) * 1.02, .999 * (l1 + l2))
    u = v / np.maximum(far, 1e-9)[:, None]
    n = bend - (bend * u).sum(1, keepdims=True) * u
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    x = (l1 ** 2 - l2 ** 2 + d ** 2) / (2 * d)
    return a + x[:, None] * u + np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0))[:, None] * n, a + d[:, None] * u


def corrected(rig, S, clip, y, lift, contacts):
    """(R, P) of the rig with the corrections. Feet that stand keep their place."""
    from .rig import _least_turn
    T, R0, P0 = len(rig.R), rig.R, rig.P
    L = clip.bend @ _exp(y)
    turn, P = np.zeros_like(R0), np.zeros_like(P0)
    for j, p in enumerate(rig.parent):
        if p < 0:
            turn[:, j] = clip.face @ L[:, j]
            P[:, j] = P0[:, j] + np.outer(lift, [0, 1., 0])
        else:
            turn[:, j] = turn[:, p] @ L[:, j]
    R = turn @ S[None]
    for j, p in enumerate(rig.parent):
        if p >= 0:
            P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
    legs = [l["joints"] for l in rig.limbs if l["type"] != "arm" and len(l["joints"]) > 2]
    below = lambda top: [j for j in range(len(rig.parent)) if _is_under(rig.parent, j, top)]
    for q, w in zip(legs, _planted(T, None, [below(q[0]) for q in legs], contacts, 5)):
        if not w.any():
            continue
        a, b, c = q[:3]
        foot = q[min(3, len(q) - 1)]
        w3 = w[:, None]
        # the foot stays; the bone above it leans as the lessons say, as far as the leg reaches
        low = below(c)
        up = R[:, c] if c != foot else None
        for j in low:
            if j == c and up is not None:
                continue
            R[:, j] = _blend(R[:, j], R0[:, j], w)
        if up is not None:
            goal = P[:, foot] * (1 - w3) + P0[:, foot] * w3
            at = goal - np.einsum("tab,b->ta", R[:, c], rig.pos[foot] - rig.pos[c])
        else:
            at = P[:, c] * (1 - w3) + P0[:, c] * w3
        bend = P[:, b] - .5 * (P[:, a] + P[:, c])
        knee, end = _two_bones(P[:, a], at, np.linalg.norm(rig.pos[b] - rig.pos[a]), np.linalg.norm(rig.pos[c] - rig.pos[b]), bend)
        miss = np.linalg.norm(end - at, axis=1)
        for i, k, x, z in ((a, b, P[:, a], knee), (b, c, knee, end)):
            unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
            R[:, i] = _least_turn(unit(np.einsum("tab,b->ta", R[:, i], rig.pos[k] - rig.pos[i])), unit(z - x)) @ R[:, i]
            P[:, i] = x
        P[:, c] = end
        if up is not None and miss.max() > 1e-6:  # out of reach: the bone above the foot gives way
            R[:, c] = _least_turn(unit(np.einsum("tab,b->ta", R[:, c], rig.pos[foot] - rig.pos[c])), unit(goal - end)) @ R[:, c]
        for j in low:
            if j != c:
                p = rig.parent[j]
                P[:, j] = P[:, p] + np.einsum("tab,b->ta", R[:, p], rig.pos[j] - rig.pos[p])
    return R, P


def _is_under(parent, j, top):
    while j >= 0:
        if j == top:
            return True
        j = parent[j]
    return False


def _blend(A, B, w):
    return A @ _exp(_log(_t(A) @ B) * w[:, None])


def outline(rig, W, points, R, P, saved, bits):
    """How badly the body covers the cut-out, in pixels: on the frames that show most."""
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    w, h = (int(v) for v in saved["size"])
    T = len(R)
    some = np.random.default_rng(0).choice(len(points), min(2500, len(points)), replace=False)
    frames = np.unique(np.linspace(0, T - 1, min(T, 24)).round().astype(int))
    out = []
    for t in frames:
        mask = np.unpackbits(bits[t])[:w * h].reshape(h, w)[::4, ::4] > 0
        if mask.sum() < 30:
            continue
        x = np.einsum("vj,jab,vjb->va", W[some], R[t], points[some][:, None] - rig.pos[None]) + W[some] @ P[t]
        c = x @ saved["cam_R"][t].T + saved["cam_t"][t]
        u = np.stack([c[:, 0] / c[:, 2] * saved["f"] + w / 2, c[:, 1] / c[:, 2] * saved["f"] + h / 2], 1) / 4
        ok = (u[:, 0] >= 0) & (u[:, 0] < mask.shape[1] - 1) & (u[:, 1] >= 0) & (u[:, 1] < mask.shape[0] - 1)
        if ok.sum() < 100:
            continue
        i = u[ok].round().astype(int)
        beside = distance_transform_edt(~mask)[i[:, 1], i[:, 0]].mean()
        yx = np.argwhere(mask)
        bare = np.maximum(cKDTree(u[ok][:, ::-1]).query(yx[:: max(1, len(yx) // 1500)])[0] - 2., 0).mean()
        out.append((beside + bare) / np.sqrt(mask.sum()))
    return float(np.mean(out)) if out else None


def improve(rig, kind, points, W, size, fps, lessons, contacts=(), saved=None, bits=None, log=print):
    """(R, P) with what the lessons say, or None when they say nothing about this motion."""
    alike = [l for l in _with_motion(lessons) if l["kind"] == kind]
    if not alike or len(rig.R) < 8:
        return None
    ways = learn(lessons, kind)
    if not ways[2]:
        if len(alike) > 1:
            log("Motion: what you corrected so far was different every time, so nothing of it is copied to this one")
        return None
    S = neutral_pose(rig, points, W, kind)
    if S is None:
        return None
    clip = _clip(rig, S, kind, size, fps, contacts, saved)
    y, lift = say(ways, clip)
    far = np.degrees(np.linalg.norm(y, axis=2)).max(0)
    if far.max() < 1. and np.abs(lift).max() < .002 * size:
        return None
    group = [_common(n) for n in rig.names]
    want = {c: np.array([g == c for g in group])[None, :, None] for c in ways[2] if c != "height" and far[[g == c for g in group]].max(initial=0) >= 1.}
    held, turns, up = {}, np.zeros_like(y), lift * 0
    was = outline(rig, W, points, rig.R, rig.P, saved, bits) if saved is not None and bits is not None else None
    for c in sorted(want, key=lambda c: -far[want[c][0, :, 0]].max()) + ["height"] * int(np.abs(lift).max() >= .002 * size):
        for part in (1., .6, .3, 0.):  # as much of every habit as the footage lets through
            t, u = (turns + part * y * want[c], up) if c != "height" else (turns, part * lift)
            if was is None or not part or outline(rig, W, points, *corrected(rig, S, clip, t, u, contacts), saved, bits) < 1.05 * was + .001:
                break
        turns, up, held[c] = t, u, part
    if not any(held.values()):
        log("Motion: what your rigs taught would leave the outline in this footage, so it stays as it was found")
        return None
    log("Motion learned from %d of your rigs: %s" % (len(alike), ", ".join(
        "%s%s" % ("the height of the body" if c == "height" else "%s up to %.0f degrees" % (c, part * far[want[c][0, :, 0]].max()), "" if part == 1 else " (%d%% of it: the outline says no to more)" % round(100 * part))
        for c, part in held.items() if part)))
    return corrected(rig, S, clip, turns, up, contacts)


def _clip(rig, S, kind, size, fps, contacts, saved):
    eye = None
    if saved is not None and "cam_R" in saved:
        eye = -np.einsum("tba,tb->ta", saved["cam_R"], saved["cam_t"])
    limbs = [[j for j in range(len(rig.parent)) if _is_under(rig.parent, j, l["joints"][0])] for l in rig.limbs if l["type"] != "arm"]
    return Clip(kind, rig.names, rig.parent, limbs, rig.R @ _t(S)[None], rig.P[:, rig.parent.index(-1)], size, fps, contacts, eye)
