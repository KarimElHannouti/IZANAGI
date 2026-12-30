"""A raptor, a T. rex: a level body on two hind legs, small arms, a long neck and a tail for balance.

The solver finds it like any four-legged body. Riggers build it another way (Advanced Skeleton's "dinosaur"): the thigh hangs
on a rump of its own, the IK leg runs from the knee over the hock to the ankle, just above the ground, and the toes bend."""
import numpy as np

from . import rig as rigging

NAMES = {"hip": "rump", "knee": "hip", "hock": "knee", "paw": "ankle", "paw_end": "toe_end", "scapula": "clavicle",
         "front_shoulder": "shoulder", "front_elbow": "elbow", "front_wrist": "wrist", "front_paw": "hand", "front_paw_end": "hand_end"}


def renamed(name):
    return name[:2] + NAMES[name[2:]] if name[2:] in NAMES and name[:2] in ("L_", "R_") else name


def on_two_legs(names, pos, lowest=None):
    """Are the hands off the ground?"""
    at = {n: np.asarray(p, float) for n, p in zip(names, pos)}
    need = [s + n for s in ("L_", "R_") for n in ("hip", "paw", "front_paw")]
    if not all(n in at for n in need):
        return False
    y = lambda n: (at["L_" + n][1] + at["R_" + n][1]) / 2
    return y("front_paw") - y("paw") > .25 * (y("hip") - y("paw"))


def standing(rig, pos, motion, mesh, W, rings, poles, k):
    """The same body in the riggers' words. Two joints more, for the toes, at the end of the list."""
    names, parent, deform = [renamed(n) for n in rig.names], list(rig.parent), [bool(d) for d in rig.deform]
    J, V = len(names), len(mesh)
    pos, motion, W = [np.array(p) for p in pos], [motion[:, j] for j in range(J)], np.c_[W, np.zeros((V, 2))]
    rings = {("foot:" + renamed(key[5:]) if key.startswith("foot:") else renamed(key)): r for key, r in rings.items()}
    for s, side in enumerate(("L_", "R_")):
        a, e = names.index(side + "ankle"), names.index(side + "toe_end")
        low = mesh[W[:, a] > .3, 1].min() if (W[:, a] > .3).any() else pos[e][1]
        way = (pos[e] - pos[a]) * [1, 0, 1]
        long = max(np.linalg.norm(way), 1e-6)
        way /= long
        ball = pos[a] + .45 * long * way
        ball[1] = low + .3 * (pos[a][1] - low)
        names.append(side + "ball")
        parent.append(a)
        parent[e] = J + s
        deform.append(True)
        pos.append(ball)
        motion.append(motion[a])
        # The front of the foot goes to the toes, softly.
        u = np.clip(((mesh - pos[a]) @ way / long - .22) / .46, 0, 1)
        share = W[:, a] * u * u * (3 - 2 * u)
        W[:, J + s] = share
        W[:, a] -= share
        own = np.flatnonzero(share > .3)
        if len(own) > 8:
            lo, hi = mesh[own].min(0), mesh[own].max(0)
            c, r = (lo + hi) / 2, 1.15 * (hi - lo) / 2
            t = np.linspace(0, 2 * np.pi, 17)[:-1]
            rings[side + "ball"] = np.stack([c[0] + r[0] * np.cos(t), np.maximum(c[1] + r[1] * np.sin(t), low), np.full(16, ball[2])], 1)
    limbs, target = [], []
    for i, l in enumerate(rig.limbs):
        q = [int(j) for j in l["joints"]]
        if l["type"] == "leg" and len(q) > 3:
            a, b, c = q[1:4]
            reach = np.linalg.norm(rig.pos[b] - rig.pos[a]) + np.linalg.norm(rig.pos[c] - rig.pos[b])
            limbs.append(dict(name=l["name"], type="leg", side=l["side"], joints=[a, b, c]))
            target.append(rigging._pole(rig.P[:, a], rig.P[:, b], rig.P[:, c], -(rig.R[:, a] @ l["axis"]), reach))  # behind the hock
        elif l["type"] == "front_leg":
            limbs.append(dict(name=l["side"] + "_arm", type="arm", side=l["side"], joints=q[:3]))
            target.append(poles[:, i])
    order = np.argsort(-W, 1)[:, :k]
    value = np.take_along_axis(W, order, 1)
    value /= np.maximum(value.sum(1, keepdims=True), 1e-9)
    return dict(names=names, parent=parent, deform=deform, pos=np.array(pos), motion=np.stack(motion, 1), W=W, rings=rings, limbs=limbs,
                poles=np.stack(target, 1), weight_joints=order, weights=value)


# ------------------------------------------------------------------ finding it

def _graph(verts, faces):
    from scipy.sparse import csr_matrix
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    w = np.linalg.norm(verts[e[:, 0]] - verts[e[:, 1]], axis=1) + 1e-9
    n = len(verts)
    return csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))


def recognise(tree, asked=False):
    """Head, tail and two legs under a level body. Returns the four tips and where the legs meet the trunk, or None."""
    import itertools
    pts, leaves = tree.points, tree.leaves
    size, floor = np.ptp(tree.vol.points, axis=0).max(), tree.vol.points[:, 1].min()
    best = None
    for h, t in itertools.permutations(leaves, 2):
        flat = (pts[h] - pts[t]) * [1, 0, 1]
        if np.linalg.norm(flat) < .5 * size or min(pts[h][1], pts[t][1]) - floor < .12 * size:
            continue
        trunk = tree.path(t, h)
        where = {n: i for i, n in enumerate(trunk)}
        feet = []
        for x in leaves:
            if x in (h, t) or pts[x][1] - floor > .10 * size:
                continue
            path = tree.path(h, x)
            m = [n for n in path if n in where][-1]
            leg = tree.line(m, x)
            if leg.length > .14 * size and pts[m][1] - pts[x][1] > .12 * size:
                feet.append((x, m, leg.length))
        for (a, ma, la), (b, mb, lb) in itertools.combinations(feet, 2):
            own = tree.path(ma, a), tree.path(mb, b)
            if len(set(own[0][1:]) & set(own[1][1:])) > .35 * min(len(own[0]), len(own[1])):
                continue  # two toes of one foot
            hips = trunk[(where[ma] + where[mb]) // 2]
            ahead, behind = tree.line(hips, h), tree.line(hips, t)
            if behind.length < ahead.length or behind.length < .42 * size:
                continue  # a bird has a short tail
            bulk = np.median(ahead.r[-12:]) / (np.median(ahead.r[-12:]) + np.median(behind.r[-12:]))
            score = np.exp(-abs(la - lb) / (.3 * (la + lb))) * bulk * (la + lb) / size
            if best is None or score > best["score"]:
                best = dict(score=score, head=h, tail=t, legs=(a, b), hips=hips, size=size)
    return best


def _thickness(verts, faces, normal, ids, size):
    """How deep the body is under the skin at some vertices (at most .1 of its size)."""
    from .anatomy import Skin
    lo, hi = verts[ids].min(0) - .06 * size, verts[ids].max(0) + .06 * size
    mid = verts[faces].mean(1)
    skin = Skin(verts, faces[((mid > lo) & (mid < hi)).all(1)])
    out = np.full(len(verts), np.inf)
    some = ids[:: max(1, len(ids) // 2500)]
    deep = []
    for q in some:
        t = skin.hits(verts[q] - 1e-4 * size * normal[q], -normal[q])
        t = t[t > 1e-3 * size]
        deep.append(t[0] if len(t) else np.inf)
    from scipy.spatial import cKDTree
    # the others as the closest one on the same side of the skin
    look = lambda i: np.c_[verts[i], .03 * size * normal[i]]
    out[ids] = np.array(deep)[cKDTree(look(some)).query(look(ids))[1]]
    return out


def arms(verts, faces, trunk, f, left, legs, size):
    """The small arms, found by how thin they are: folded, the hands lie on the belly and a volume does not show them.
    trunk: centre line from the hips to the head, legs: tips of the feet.
    {side: joints shoulder, elbow, wrist, hand, tip}."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    n = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    normal = np.stack([sum(np.bincount(faces[:, k], n[:, c], len(verts)) for k in range(3)) for c in range(3)], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    g = _graph(verts, faces)
    near = lambda p: int(np.linalg.norm(verts - p, axis=1).argmin())
    reach = np.linalg.norm(trunk[0] - legs, axis=1).mean()
    foot = dijkstra(g, directed=False, indices=[near(p) for p in legs], min_only=True)
    along, aside = verts @ f, verts @ left - np.interp(verts @ f, trunk @ f, trunk @ left)
    start = trunk[0] @ f
    level = np.interp(along, trunk @ f, trunk[:, 1])
    free = np.flatnonzero((along > start - .02 * size) & (along < start + .30 * size) & (verts[:, 1] < level + .02 * size) & (foot > .55 * reach) & np.isfinite(foot))
    if len(free) < 50:
        return {}
    thick = _thickness(verts, faces, normal, free, size)
    thin = thick < .05 * size
    found, out = {}, {}
    for side, sign in (("L", 1), ("R", -1)):
        ids = np.flatnonzero(thin & (aside * sign > 0))
        _, label = connected_components(g[ids][:, ids], directed=False)
        parts = []
        for k in range(label.max() + 1 if len(ids) else 0):
            part = ids[label == k]
            if len(part) > 60 and foot[part].min() > .60 * reach and np.ptp(verts[part], axis=0).max() > .05 * size:
                parts.append(part)
        if not parts:
            continue
        part = max(parts, key=len)
        own = g[part][:, part]
        a = int(dijkstra(own, directed=False, indices=0).argmax())
        b = int(dijkstra(own, directed=False, indices=a).argmax())
        # the end that grows out of the body has the body all around it
        inside = np.zeros(len(verts), bool)
        inside[part] = True
        edge = np.flatnonzero(np.asarray(g[part] @ (~inside).astype(float)).ravel() > 0)
        near_edge = lambda e: (np.linalg.norm(verts[part[edge]] - verts[part[e]], axis=1) < .06 * size).sum() + 1 if len(edge) else 1
        found[side] = [part, own, a, b, near_edge(a) / near_edge(b)]
    if len(found) == 2:  # both arms the same way round, as the clearer one says
        flat = lambda side, e: np.array([along[found[side][0][e]], verts[found[side][0][e], 1]])
        (_, _, la, lb, l), (_, _, ra, rb, r) = found["L"], found["R"]
        same = np.linalg.norm(flat("L", la) - flat("R", ra)) + np.linalg.norm(flat("L", lb) - flat("R", rb)) < np.linalg.norm(flat("L", la) - flat("R", rb)) + np.linalg.norm(flat("L", lb) - flat("R", ra))
        both = l * (r if same else 1 / r)
        found["L"][4], found["R"][4] = both, both if same else 1 / both
    for side, (part, own, a, b, sure) in found.items():
        sign = 1 if side == "L" else -1
        root = a if sure >= 1 else b
        d = dijkstra(own, directed=False, indices=root)
        bins = np.linspace(0, d.max() + 1e-9, 25)
        line = np.array([verts[part[(d >= u) & (d < v)]].mean(0) for u, v in zip(bins[:-1], bins[1:]) if ((d >= u) & (d < v)).any()])
        for _ in range(3):
            line[1:-1] = .5 * line[1:-1] + .25 * (line[:-2] + line[2:])
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        at = lambda u: np.array([np.interp(u * way[-1], way, line[:, c]) for c in range(3)])
        radius = np.median(thick[part]) / 2
        front = int((line @ f).argmax())
        folded = 0 < front < .6 * len(line) and (line[front] - line[-1]) @ f > .4 * (way[-1] - way[front])
        if folded:
            # the upper arm lies in the chest, the forearm against it: what bends forward is the wrist
            wrist, bend = line[front], way[front] / way[-1]
            hand, tip = at(bend + .55 * (1 - bend)), line[-1]
            lower = np.linalg.norm(hand - wrist)
            back = unit((line[0] - wrist) * [1, 1, 1] - f * lower)
            elbow = wrist + back * 1.35 * lower
            shoulder = elbow + unit(f + .55 * UP - .1 * sign * left) * 1.25 * lower
        else:
            shoulder, elbow, wrist, hand, tip = line[0], at(.36), at(.68), at(.84), line[-1]
        out[side] = np.array([shoulder, elbow, wrist, hand, tip])
        out[side + "_line"], out[side + "_radius"] = line, radius
    return out


def unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


UP = np.array([0., 1., 0.])


def rescue(tree, body, verts, faces, asked=False):
    """Two legs, a head and a tail, and small arms that the centre lines do not show: they are added to the tree
    as limbs of their own. Returns the joints of the arms, or None."""
    seen = recognise(tree)
    if seen is None:
        return None
    hips, size = seen["hips"], seen["size"]
    pts = tree.points
    ahead, behind = tree.line(hips, seen["head"]), tree.line(hips, seen["tail"])
    f = unit((ahead.at(.3) - behind.at(.2)) * [1, 0, 1])
    left = np.cross(UP, f)
    limbs = arms(verts, faces, ahead.p, f, left, np.array([pts[x] for x in seen["legs"]]), size)
    # hands hang above the knees: a thin part lower than that is a foot
    ground = verts[:, 1].min()
    joints = {s: limbs[s] for s in "LR" if s in limbs and limbs[s][:, 1].min() - ground > .3 * (pts[hips][1] - ground)}
    if not joints:
        return None
    middle = lambda p: p - left * ((p - np.array([np.interp(p @ f, ahead.p @ f, ahead.p[:, c]) for c in range(3)])) @ left)
    for s, o in (("L", "R"), ("R", "L")):
        if s not in joints:  # hidden: the other one mirrored
            joints[s] = np.array([p - 2 * left * ((p - middle(p)) @ left) for p in joints[o]])
    trunk = tree.path(hips, seen["head"])
    level = np.mean([joints[s][0] for s in "LR"], 0) @ f
    # the first point of the line that is as far forward as the shoulders
    chest = next((n for n in trunk if pts[n] @ f > level), trunk[len(trunk) // 3])
    if chest == hips:
        chest = trunk[min(3, len(trunk) - 1)]
    tips = {}
    for s in "LR":
        q = np.vstack([pts[chest], joints[s]])
        way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        fine = np.arange(tree.vol.h, way[-1], tree.vol.h)
        new = np.array([np.interp(fine, way, q[:, c]) for c in range(3)]).T
        first = len(tree.points)
        tree.parent += [chest] + list(range(first, first + len(new) - 1))
        cells = tree.vol.nearest(new)
        tree.cells = np.r_[tree.cells, cells]
        tree.points, tree.radius = np.vstack([tree.points, new]), np.r_[tree.radius, np.minimum(tree.vol.radius[cells], .02 * size)]
        tips[s] = len(tree.points) - 1
    a, b = seen["legs"]
    m = tree.meet(a, b, seen["head"])
    body.kind, body.raptor, body.score, body.sprawled = "quadruped", True, float(seen["score"]) + 1, False
    body.legs = dict(a=a, b=b, m=hips if m not in trunk else m)
    body.arms = dict(a=tips["L"], b=tips["R"], m=chest)
    body.head, body.tail, body.lateral = seen["head"], seen["tail"], left
    tree.leaves = [a, b, seen["head"], seen["tail"], tips["L"], tips["R"]]
    return joints


# ------------------------------------------------------------------ its skin

def _soft(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def free_arms(points, faces, names, pos, W, log=None):
    """The hands lie on the belly: they are cut free, and the arms move themselves and not the flank of the chest.
    Returns faces and weights."""
    from . import apart
    from scipy.sparse.csgraph import connected_components
    at = {n: i for i, n in enumerate(names)}
    size = np.ptp(points, axis=0).max()
    chain = {s: [at.get(s + "_front_" + n) for n in ("shoulder", "elbow", "wrist", "paw", "paw_end")] for s in "LR"}
    if any(j is None for c in chain.values() for j in c):
        return faces, W
    n = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    normal = np.stack([sum(np.bincount(faces[:, k], n[:, c], len(points)) for k in range(3)) for c in range(3)], 1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-12
    ids = np.flatnonzero(W[:, [j for c in chain.values() for j in c]].sum(1) > .05)
    thin = _thickness(points, faces, normal, ids, size) < .045 * size
    links = apart._links(faces, len(points))
    some = np.flatnonzero(thin)
    _, label = connected_components(links[some][:, some], directed=False)
    W, cut = W.copy(), 0
    arms_ = sorted({j for c in chain.values() for j in c})
    trunk = np.ones(W.shape[1], bool)
    trunk[arms_] = False
    # what the arm joints held of the flank goes back to the trunk under it
    body = W * trunk
    body /= np.maximum(body.sum(1, keepdims=True), 1e-9)
    lost = W[:, trunk].sum(1) < .02
    if lost.any():
        near = [at[n] for n in ("chest", "spine_02", "spine_01") if n in at]
        d = np.linalg.norm(points[lost][:, None] - pos[near][None], axis=2)
        body[lost] = 0
        body[np.ix_(lost, near)] = np.exp(-(d / d.min(1, keepdims=True)) ** 2 * 2)
        body[lost] /= body[lost].sum(1, keepdims=True)
    new = body
    for side, (shoulder, elbow, wrist, hand, tip) in chain.items():
        best, part = None, None
        for k in range(label.max() + 1 if len(some) else 0):
            own = some[label == k]
            if len(own) > 60:
                d = np.linalg.norm(points[own] - pos[hand], axis=1).min() + np.linalg.norm(points[own] - pos[wrist], axis=1).min()
                if best is None or d < best:
                    best, part = d, own
        if part is None:
            continue
        mask = np.zeros(len(points), bool)
        mask[part] = True
        root = points[part[np.linalg.norm(points[part] - pos[wrist], axis=1).argmin()]]
        faces, holes = apart.unglue(points, faces, mask, root)
        cut += holes is not None
        for _ in range(6):  # the thin part, without its gaps
            mask = (links @ mask.astype(float)) / np.maximum(np.asarray(links.sum(1)).ravel(), 1) > .5
        line = pos[[shoulder, elbow, wrist, hand, tip]]
        own = np.zeros((len(points), 4))
        away = np.full((len(points), 4), np.inf)
        for q in range(4):
            u = line[q + 1] - line[q]
            s = ((points - line[q]) @ u) / max(u @ u, 1e-9)
            away[:, q] = np.linalg.norm(points - line[q] - np.clip(s, 0, 1)[:, None] * u, axis=1)
        soft = .012 * size
        own = np.exp(-((away - away.min(1, keepdims=True)) / soft) ** 2)
        own[mask, 0] = 0  # the hand is past the elbow, however near the chest it lies
        own /= np.maximum(own.sum(1, keepdims=True), 1e-9)
        # the forearm lies on the chest: it takes the skin close to its bone along
        share = np.where(mask, 1., 1 - _soft(away[:, 1], .014 * size, .040 * size))
        share = np.where(~mask & (away[:, 1] > away[:, 2] + .02 * size), 0, share)
        arm = np.zeros_like(W)
        arm[:, [shoulder, elbow, wrist, hand]] = own
        new = new * (1 - share[:, None]) + arm * share[:, None]
    if log:
        log("Arms: %d hands cut free from the belly, the chest does not follow the arms any more" % cut)
    return faces, new / np.maximum(new.sum(1, keepdims=True), 1e-9)
