"""A symmetric standing pose for rigs that are built from one side, such as Advanced Skeleton.

A frame of a video is never symmetric. The pose is taken from the whole clip instead: the mean
orientation of every bone, seen from the body, averaged between left and right."""
import numpy as np
from scipy.spatial.transform import Rotation

WRING = np.radians(50.)  # as far as a paw is turned to lie flat


def _rotation(m):
    u, _, v = np.linalg.svd(m)
    u[..., :, -1] *= np.sign(np.linalg.det(u @ v))[..., None]
    return u @ v


def _align(a, b):
    """Smallest rotation taking the direction a to b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), a @ b
    if c < -.9999:
        axis = np.cross(a, [1., 0, 0] if abs(a[0]) < .9 else [0, 1., 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def twin(name):
    return {"L_": "R_", "R_": "L_"}.get(name[:2], "") + name[2:] if name[:2] in ("L_", "R_") else name


def standing(rig):
    """Rotations (J, 3, 3) and positions (J, 3) of the joints in the neutral pose. The body
    faces +Z, its left on +X."""
    names, S = list(rig.names), np.diag([-1., 1, 1])
    other = [names.index(twin(n)) if twin(n) in names else j for j, n in enumerate(names)]
    front = next((names.index(n) for n in ("chest", "neck_01", "neck", "head") if n in names), None)
    if front is None or names[0] != "pelvis":
        raise ValueError("no body axis")
    d = rig.P[:, front] - rig.P[:, 0]
    upright = np.abs(d[:, 1]).mean() > 1.5 * np.hypot(d[:, 0], d[:, 2]).mean()
    if upright:  # a biped faces where its hips face
        l, r = names.index("L_hip"), names.index("R_hip")
        d = np.cross(rig.P[:, l] - rig.P[:, r], [0, 1., 0])
    yaw = np.arctan2(d[:, 0], d[:, 2])
    c, s, o, i = np.cos(yaw), np.sin(yaw), np.zeros(len(yaw)), np.ones(len(yaw))
    H = np.stack([np.stack([c, o, s], -1), np.stack([o, i, o], -1), np.stack([-s, o, c], -1)], -2)
    body = np.einsum("tba,tjbc->tjac", H, rig.R)
    mean = _rotation(body.mean(0))
    # Bone vectors in the body's frame, averaged in time and between the two sides.
    n = len(names)
    bone, length = np.zeros((n, 3)), np.zeros(n)
    for j, p in enumerate(rig.parent):
        if p >= 0:
            v = np.einsum("tba,tb->ta", H, rig.P[:, j] - rig.P[:, p])
            bone[j], length[j] = v.mean(0), np.linalg.norm(rig.pos[j] - rig.pos[p])
    bone = .5 * (bone + bone[other] @ S)
    length = .5 * (length + length[other])
    pos = np.zeros((n, 3))
    for j, p in enumerate(rig.parent):
        if p >= 0:
            pos[j] = pos[p] + bone[j] / max(np.linalg.norm(bone[j]), 1e-9) * length[j]
    pos = own_side(names, rig.parent, pos, length)
    # The mirror plane of the model, wherever it faces in its own space.
    ahead = rig.pos[front] - rig.pos[0]
    if upright:
        ahead = np.cross(rig.pos[l] - rig.pos[r], [0, 1., 0])
    side = np.cross([0, 1., 0], ahead * [1, 0, 1])
    side /= np.linalg.norm(side)
    Q = np.eye(3) - 2 * np.outer(side, side)
    # Rotations that take the rest bones to these directions, twist from the mean.
    rot = np.zeros((n, 3, 3))
    main = {}
    for j, p in enumerate(rig.parent):
        if p >= 0:
            best = main.get(p)
            central = names[j][:2] not in ("L_", "R_")
            if best is None or (central and names[best][:2] in ("L_", "R_") and names[p][:2] not in ("L_", "R_")):
                main[p] = j
    if front is not None:  # the pelvis follows the spine, not the tail
        j = front
        while rig.parent[j] > 0:
            j = rig.parent[j]
        main[0] = j
    for j in range(n):
        # Each leg keeps its own twist: averaged with the other side's, fur and skin would shear.
        m = _rotation(mean[j] + S @ mean[j] @ Q) if other[j] == j else mean[j]
        k = main.get(j)
        if k is not None:
            m = _align(m @ (rig.pos[k] - rig.pos[j]), pos[k] - pos[j]) @ m
        elif rig.parent[j] >= 0 and not rig.deform[j]:
            m = rot[rig.parent[j]]
        rot[j] = m
    return rot, pos


INNER = {"paw": .45, "front_paw": .45, "ball": .3}  # how far the inner side of a foot reaches, in lengths of the foot


def own_side(names, parent, pos, length):
    """Wolves and cats set their paws on one line, and the first frame of such a walk can show a foot over the middle. Rigs
    that are built from one side refuse that: the legs are swung outward from the hip until both feet stand on their own
    side. Legs that do are left as they are."""
    size, new = np.ptp(pos, axis=0).max(), pos.copy()
    for top, name in enumerate(names):
        way = {"L_": 1., "R_": -1.}.get(name[:2])
        if way is None or parent[top] < 0 or names[parent[top]][:2] == name[:2]:
            continue
        limb = [top]
        for j in range(top + 1, len(names)):
            if parent[j] in limb:
                limb.append(j)
        need = {j: .006 * size for j in limb}
        for j in limb[1:]:
            foot = INNER.get(names[parent[j]][2:])
            if foot:
                need[parent[j]] = max(need[parent[j]], foot * length[j])
        if len(limb) < 2 or all(way * new[j, 0] >= need[j] for j in limb[1:]):
            continue
        hold, low = limb[1], min(new[j, 1] for j in limb)
        out = max(.5 * way * new[hold, 0], max(need.values()))  # half as far out as the shoulder: a leg that carries
        first = max(way * new[hold, 0], out)
        for _ in range(12):
            goal = {}
            for j in limb[1:]:
                k = np.clip((new[hold, 1] - new[j, 1]) / max(new[hold, 1] - low, 1e-9), 0, 1)
                goal[j] = new[j].copy()
                goal[j][0] = way * max(way * new[j, 0], first + (out - first) * k, need[j])
            before = new.copy()
            for j in limb[1:]:  # the bones keep their lengths
                q = goal[parent[j]] if parent[j] in goal else new[parent[j]]
                d = goal[j] - q
                new[j] = new[parent[j]] + d / max(np.linalg.norm(d), 1e-9) * length[j]
            if np.abs(new - before).max() < 1e-4 * size:
                break
    return new


def straighten(rig, rot, pos, points, W):
    """The first frame can show the head turned: it is rotated until its surface is its own
    mirror image. (Fur and folds make this unreliable on the trunk.)"""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    owner, rng, size = W.argmax(1), np.random.default_rng(0), np.ptp(points, axis=0).max()
    for j, name in enumerate(rig.names):
        mine = np.nonzero(owner == j)[0]
        if name != "head" or len(mine) < 200:
            continue
        x = (points[rng.choice(mine, min(900, len(mine)), replace=False)] - rig.pos[j]) @ rot[j].T
        free = 3
        axis = np.array([0, 0, 1.])
        turn = lambda q: Rotation.from_rotvec(q if free == 3 else q[0] * axis).as_matrix()

        def cost(q):
            y = x @ turn(q).T
            d = cKDTree(y).query(y * [-1, 1, 1])[0]
            return np.minimum(d / size, .05).mean() + .002 * (q @ q)
        starts = [np.zeros(free)] + [np.r_[np.zeros(free - 1), a] for a in (-.35, .35)] + ([np.array([0, a, 0]) for a in (-.4, .4)] if free == 3 else [])
        best = min((minimize(cost, q, method="Nelder-Mead", options=dict(maxiter=120, xatol=.004, fatol=1e-6)) for q in starts), key=lambda r: r.fun)
        if best.fun < .97 * cost(np.zeros(free)):
            rot[j] = turn(best.x) @ rot[j]
    return rot


def outstretched(rig, rot, pos, points, W):
    """A snake at rest: straight, belly on the ground, head forward. Every joint sits at the height of the
    body's own radius there."""
    names, parent = list(rig.names), list(rig.parent)
    owner = W.argmax(1)
    radius = np.full(len(names), np.nan)
    for j in range(len(names)):
        mine = points[owner == j]
        if len(mine) > 20:
            kid = next((k for k, q in enumerate(parent) if q == j), parent[j])
            u = rig.pos[kid] - rig.pos[j]
            u = u / max(np.linalg.norm(u), 1e-9)
            d = mine - rig.pos[j]
            radius[j] = np.median(np.linalg.norm(d - (d @ u)[:, None] * u, axis=1))
    known = np.isfinite(radius)
    radius[~known] = radius[known].min() * .5 if known.any() else 0
    new_rot, new_pos = rot.copy(), np.zeros_like(pos)
    new_pos[0] = [0, radius[0], 0]
    for j, p in enumerate(parent):
        if p < 0:
            continue
        length = np.linalg.norm(rig.pos[j] - rig.pos[p])
        rise = np.clip(radius[j] - new_pos[p][1], -.5 * length, .5 * length)
        way = -1. if names[j].startswith("tail") else 1.
        new_pos[j] = new_pos[p] + [0, rise, way * np.sqrt(length ** 2 - rise ** 2)]
    # The belly stays down: bones turn towards the line without rolling, seen from the mean of the clip.
    up = np.zeros((len(names), 3))
    for j in range(len(names)):
        kid = next((k for k, q in enumerate(parent) if q == j and (j or names[k].startswith("spine"))), None)
        a, b = (rig.pos[j], rig.pos[kid]) if kid is not None else (rig.pos[parent[j]], rig.pos[j])
        c, d = (new_pos[j], new_pos[kid]) if kid is not None else (new_pos[parent[j]], new_pos[j])
        world_up = np.swapaxes(rig.R[:, j], -1, -2) @ np.array([0, 1., 0])  # the sky, seen from the bone in the model's pose
        up[j] = np.median(world_up, 0)
        frame = lambda x, y: np.stack([x, y, np.cross(x, y)], 1)
        x0 = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        y0 = up[j] - (up[j] @ x0) * x0
        x1 = (d - c) / max(np.linalg.norm(d - c), 1e-9)
        y1 = np.array([0, 1., 0]) - x1[1] * x1
        new_rot[j] = frame(x1, y1 / np.linalg.norm(y1)) @ frame(x0, y0 / max(np.linalg.norm(y0), 1e-9)).T
    return new_rot, new_pos


def tpose(rig, rot, pos):
    """The neutral pose of a body on two legs with arms: upright, arms out, feet and face forward. What every
    rig, cloth and groom starts from. Bones turn the shortest way there from the standing pose."""
    names, parent = list(rig.names), list(rig.parent)
    if not all(n in names for n in ("chest", "head", "L_shoulder", "R_shoulder", "L_hip", "R_hip")):
        return rot, pos
    chain = []
    j = names.index("head")
    while j >= 0:
        chain.insert(0, j)
        j = parent[j]
    follow = {a: b for a, b in zip(chain, chain[1:])}  # pelvis, spine, neck: each towards the next
    if "head_end" in names:
        follow[names.index("head")] = names.index("head_end")
    want = {a: np.array([0, 1., 0]) for a in follow}
    if len(chain) > 2:
        want[chain[-2]] = np.array([0, 1., .22])  # a neck leans a little forward
    for limb in rig.limbs:
        a, b, c = limb["joints"][:3]
        s = 1. if limb["side"] == "L" else -1.
        follow[a], follow[b] = b, c
        if limb["type"] == "arm":
            want[a], want[b] = np.array([s, 0, -.02]), np.array([s, 0, .05])
            up = parent[a]
            if up >= 0 and names[up].endswith("clavicle"):
                follow[up], want[up] = a, np.array([s, .14, -.12])
            kid = next((k for k, q in enumerate(parent) if q == c), None)
            if kid is not None:
                follow[c], want[c] = kid, np.array([s, 0, 0])
        else:
            want[a], want[b] = np.array([.05 * s, -1., .035]), np.array([.02 * s, -1., -.045])
            kid = next((k for k, q in enumerate(parent) if q == c), None)
            if kid is not None:  # the foot keeps its slope and turns forward
                d = pos[kid] - pos[c]
                follow[c], want[c] = kid, np.array([.12 * s * np.hypot(d[0], d[2]), d[1], np.hypot(d[0], d[2])])
    turn, new_rot, new_pos = np.zeros((len(names), 3, 3)), rot.copy(), pos.copy()
    for j, p in enumerate(parent):  # parents come first
        turn[j] = turn[p] if p >= 0 else np.eye(3)
        if p >= 0:
            new_pos[j] = new_pos[p] + turn[p] @ (pos[j] - pos[p])
        if j in follow:
            d = turn[j] @ (pos[follow[j]] - pos[j])
            turn[j] = _align(d, want[j]) @ turn[j]
        new_rot[j] = turn[j] @ rot[j]
    return new_rot, new_pos


def face_forward(rig, rot, pos, points, faces, W):
    """The face of the neutral pose looks ahead. The model comes from one frame, where the head can be
    turned any way. Over the whole clip a head looks where the body goes: that gives the angle, and the
    face's own symmetry, nose and ears included, makes it exact."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    names = list(rig.names)
    if not all(n in names for n in ("head", "L_shoulder", "R_shoulder")):
        return rot
    h, l, r = names.index("head"), names.index("L_shoulder"), names.index("R_shoulder")
    yaw = lambda v: np.arctan2(v[..., 0], v[..., 2])
    looks = rig.R[:, h] @ rot[h].T @ np.array([0, 0, 1.])
    ahead = np.cross(rig.P[:, l] - rig.P[:, r], [0, 1., 0])
    sure = np.hypot(looks[:, 0], looks[:, 2]) * np.linalg.norm(ahead, axis=1)
    first = np.angle((np.exp(1j * (yaw(looks) - yaw(ahead))) * sure).sum())
    n = np.zeros_like(points)
    c = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(faces[:, k], c[:, a], len(points))
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    mine = np.flatnonzero(W[:, h] > .6)
    if len(mine) < 200:
        return rot
    mine = mine[np.linspace(0, len(mine) - 1, min(1600, len(mine))).astype(int)]
    x, n = (points[mine] - rig.pos[h]) @ rot[h].T, n[mine] @ rot[h].T
    wide = np.ptp(x, axis=0).max()

    def cost(q):
        m = Rotation.from_euler("YXZ", q).as_matrix()
        a, b = x @ m.T, n @ m.T
        lo, hi = np.percentile(a[:, 0], [3, 97])
        a = np.c_[(a - [(lo + hi) / 2, 0, 0]) / wide, .5 * b]
        d = cKDTree(a).query(a * [-1, 1, 1, -1, 1, 1])[0]
        return np.minimum(d, .4).mean() + .02 * (q[0] - first) ** 2 + .01 * (q[1] ** 2 + q[2] ** 2)
    best = min((minimize(cost, [first + a, 0, 0], method="Nelder-Mead", options=dict(maxiter=110, xatol=.01, fatol=1e-5)) for a in (-.35, 0, .35)), key=lambda o: o.fun)
    m = Rotation.from_euler("YXZ", best.x).as_matrix()
    centre = m @ ((x.min(0) + x.max(0)) / 2)  # level: the skull sits above its joint, a little ahead of it
    tilt = np.arctan2(centre[2], centre[1]) - .17
    m = Rotation.from_euler("X", -tilt).as_matrix() @ m
    rot = rot.copy()
    rot[h] = m @ rot[h]
    for j, q in enumerate(rig.parent):
        if q == h:
            rot[j] = m @ rot[j]
            pos[j] = pos[h] + m @ (pos[j] - pos[h])
    return rot


def bind_mesh(motion, W, goals, start, weight=.05):
    """The mesh to bind in the standing pose: the one that, moved by the joints, gives back the
    animation. Undoing a skin by its own weights does not do that; this is a small linear
    problem for every vertex.

    motion: (T, J, 4, 4) row-vector matrices; goals: (T, V, 3); start: (V, 3) first estimate."""
    out = start.copy()
    for ids in np.array_split(np.arange(len(start)), max(1, len(start) // 5000)):
        m = np.einsum("vj,tjab->tvab", W[ids], motion)
        A, b = m[..., :3, :3], goals[:, ids] - m[..., 3, :3]
        H = np.einsum("tvac,tvbc->vab", A, A) / len(motion) + weight * np.eye(3)
        g = np.einsum("tvac,tvc->va", A, b) / len(motion) + weight * start[ids]
        out[ids] = np.linalg.solve(H, g[..., None])[..., 0]
    return out


def keep_shape(clean, target, turns, faces, radius, rounds=8):
    """The bind mesh with the surface of the model it comes from. Moving a skin to another pose
    by its weights creases it where bones share it. Here every small patch is the original one,
    only rotated (as rigid as possible); the target only says where it goes, seen from `radius`.

    clean: the model as ActionMesh made it; turns: (V, 3, 3) first estimate of the rotations."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    n = len(clean)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[e[:, 0] != e[:, 1]]
    i, j = np.concatenate([e, e[:, ::-1]]).T
    d = clean[i] - clean[j]
    step = np.mean(np.linalg.norm(d, axis=1))
    amount = (radius / step) ** 2
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    degree = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    solve = splu((diags(degree) + amount * (diags(degree) - A)).tocsc()).solve
    gather = coo_matrix((np.ones(len(i)), (i, np.arange(len(i)))), shape=(n, len(i))).tocsr()
    R, out = turns, target
    for k in range(rounds):
        side = np.einsum("eab,eb->ea", .5 * (R[i] + R[j]), d)
        out = solve(degree[:, None] * target + amount * (gather @ side))
        q = out[i] - out[j]
        S = (gather @ np.einsum("ea,eb->eab", q, d).reshape(-1, 9)).reshape(-1, 3, 3)
        R = _rotation(S + 1e-9 * step ** 2 * turns)
    return out


def carried(parent, pos, motion):
    """The motion as a rig does it: every joint stays at the end of its parent's bone."""
    out = motion.copy()
    for j, p in enumerate(parent):
        if p >= 0:
            at = np.einsum("b,tbc->tc", pos[j], out[:, p, :3, :3]) + out[:, p, 3, :3]
            out[:, j, 3, :3] = at - np.einsum("b,tbc->tc", pos[j], motion[:, j, :3, :3])
    return out


# ------------------------------------------------------------------ outlines for the controls

RING = 32


def _outline(points, grow, count=RING):
    """Smooth closed outline (count, 2) around 2D points."""
    lo, hi = np.percentile(points, [1, 99], axis=0)
    centre = (lo + hi) / 2
    angle = np.arange(count) * 2 * np.pi / count
    ray = np.stack([np.cos(angle), np.sin(angle)], 1)
    reach = np.percentile((points - centre) @ ray.T, 98.5, axis=0)  # support function
    wave = np.fft.rfft(np.maximum(reach, .25 * reach.max()))
    wave[4:] = 0  # an oval, not every fold of the fur
    reach = np.fft.irfft(wave, count)
    return centre + ray * (reach + grow)[:, None]


def _tip(rig, j):
    """What of a foot stays in one place while it stands: the foot itself, or the tip of a spider's leg."""
    name = rig.names[j]
    return rig.names.index(name + "_end") if name[2:5] == "leg" and name.endswith("_paw") else j


def contacts(rig, motion, pos, size):
    """[(first, last, joint)] frames where a foot stands on the ground, from the motion alone."""
    out = []
    for limb in rig.limbs:
        if limb["type"] == "arm":
            continue
        j = limb["joints"][min(3, len(limb["joints"]) - 1)]
        at = _tip(rig, j)  # a spider stands on the tip of its leg
        p = pos[at] @ motion[:, j, :3, :3] + motion[:, j, 3, :3]
        v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
        still = (v < .008 * size) & (np.abs(p[:, 1] - pos[at, 1]) < .035 * size)
        t = 0
        while t < len(still):
            if still[t]:
                e = t
                while e + 1 < len(still) and still[e + 1]:
                    e += 1
                if e - t >= 3:
                    out.append((t, e, j))
                t = e
            t += 1
    return out


def at_rest(rig, verts, W, paws):
    """{joint: (how far to the left of the body, how high over the ground)} for paws in the standing pose."""
    import copy
    from . import rig as rigging
    still = copy.copy(rig)
    still.R, still.P = np.eye(3)[None, None].repeat(len(rig.pos), 1), rig.pos[None]
    try:
        rot, pos = standing(still)
    except (ValueError, IndexError):
        return {}
    rot = straighten(rig, rot, pos, verts, W)
    low = rigging.skin(verts, W, rig.pos, rot[None], pos[None])[0][:, 1].min()
    return {j: (float(pos[j, 0] - pos[0, 0]), float(pos[j, 1] - low)) for j in paws}


def hooves(rig, pos, mesh, W, motion):
    """A horse stands on flat hooves. A model whose feet point down in the neutral pose, as if it stood on the tips of its
    toes, gets them turned until the sole lies on the ground. The motion stays what it was in every frame. Returns the mesh,
    the joints, the motion and for each foot (joint above the sole, how far the tip went forward), or None: these are no hooves."""
    todo = {}
    for limb in rig.limbs:
        if limb["type"] not in ("leg", "front_leg"):
            continue
        j = limb["joints"][-1]
        kids = [j] + [c for c, p in enumerate(rig.parent) if p == j]
        w = W[:, kids].sum(1)
        v = mesh[w > .6] - pos[j]
        if len(v) < 30:
            return None
        best = (0., 0., 0.)
        deep = -v[:, 1].min()
        for a in range(-20, 75, 2):  # the lie in which it stands on the largest area
            c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
            z, y = v[:, 2] * c - v[:, 1] * s, v[:, 2] * s + v[:, 1] * c
            low = y < y.min() + .05 * deep
            best = max(best, (float(np.ptp(z[low]) * np.ptp(v[low, 0])), float(a), float(-y.min())))
        todo[j] = (kids, w, best[1], best[2], deep)
    if len(todo) != 4 or np.median([q[2] for q in todo.values()]) < 25:
        return None
    mesh, pos, motion, out = mesh.copy(), pos.copy(), motion.copy(), {}
    for j, (kids, w, a, flat, deep) in todo.items():
        tall = np.clip(deep / flat, 1., 1.6)  # the pastern stands at a slant now: longer, so that the leg keeps its length
        old = mesh[w > .6] - pos[j]
        toe = old[old[:, 1].argmin(), 2]
        b = np.clip(1.2 * w, 0, 1)
        b = b * b * (3 - 2 * b)

        def put(x, b):
            d, r = x - pos[j], np.radians(a) * b
            z, y = d[:, 2] * np.cos(r) - d[:, 1] * np.sin(r), d[:, 2] * np.sin(r) + d[:, 1] * np.cos(r)
            return pos[j] + np.stack([d[:, 0], y * np.where(y < 0, 1 + (tall - 1) * b, 1), z], 1)

        mesh = put(mesh, b)
        end = kids[1:]
        if end:
            pos[end] = put(pos[end], np.ones(len(end)))
        c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
        D = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])  # row vectors: up and ahead, as in put()
        D = D.T if np.abs(np.array([0, 0, 1.]) @ D - [0, s, c]).max() > 1e-9 else D
        for k in kids:  # the same place in every frame: undo the turn first
            p = pos[j] @ motion[:, j, :3, :3] + motion[:, j, 3, :3]
            R = D.T @ motion[:, k, :3, :3]
            motion[:, k, :3, :3] = R
            motion[:, k, 3, :3] = p - pos[j] @ R
        low = mesh[w > .6, 1].min() + .07 * tall * flat  # a sole is flat, however round the model has it
        mesh[w > .5, 1] = np.maximum(mesh[w > .5, 1], low)
        new = mesh[w > .6] - pos[j]
        out[j] = (float(-new[:, 1].min()), float(np.percentile(new[:, 2], 98) - toe))
    return mesh, pos, motion, out


def ground_feet(rig, motion, pos, found, size, ease=4, as_is=False, hoof=None, sole=None):
    """While a foot is on the ground it is flat, at its height and it does not move; it eases in
    and out of that. Changes the motion of the feet only, and returns it. as_is: a hand spread on the ground
    out to the side keeps the lie and the height it has in the video, it is only held still."""
    motion = motion.copy()
    T = len(motion)
    for j in sorted({c[2] for c in found}):
        kids = [j] + [c for c, p in enumerate(rig.parent) if p == j]
        R = motion[:, j, :3, :3].copy()
        p = pos[j] @ R + motion[:, j, 3, :3]
        turn, shift, w = np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3)), np.zeros(T)
        tip = _tip(rig, j)
        if tip != j:  # it pivots over its tip: only the tip stays where it is
            q = pos[tip] @ R + motion[:, j, 3, :3]
            for a, b, k in found:
                if k == j:
                    at = np.median(q[a:b + 1], 0)
                    at[1] = pos[tip, 1]
                    for t in range(max(0, a - ease), min(T, b + ease + 1)):
                        s = .5 + .5 * np.cos(np.pi * max(a - t, t - b, 0) / (ease + 1.))
                        if s > w[t]:
                            w[t], shift[t] = s, at - q[min(max(t, a), b)]
            for c in kids:
                motion[:, c, 3, :3] = p + shift * w[:, None] - pos[j] @ R
                motion[:, c, :3, :3] = R
            continue
        for a, b, k in found:
            if k != j:
                continue
            flat, at = _rotation(R[a:b + 1].mean(0)), np.median(p[a:b + 1], 0)
            if not as_is:  # the shortest way to flat, and never so far that the skin of the leg wrings like a cloth
                lies = np.arccos(np.clip(flat[1, 1], -1, 1))
                flat = flat @ Rotation.from_rotvec(Rotation.from_matrix(_align(flat[1], np.array([0, 1., 0]))).as_rotvec() * min(1., WRING / max(lies, 1e-9))).as_matrix().T
            z = flat[2] * [1, 0, 1] / max(np.hypot(flat[2, 0], flat[2, 2]), 1e-9)
            if not as_is:
                at[1] = pos[j, 1] - (sole or {}).get(j, 0.)  # the model can hold a hand above the ground in the neutral pose: its palm comes down
                if hoof and j in hoof:  # the sole on the ground, the tip where it was
                    at = at - z * hoof[j][1]
                    at[1] = hoof[j][0]
            for t in range(max(0, a - ease), min(T, b + ease + 1)):
                d = max(a - t, t - b, 0) / (ease + 1.)
                s = .5 + .5 * np.cos(np.pi * d)
                if s > w[t]:
                    # Before and after the contact the foot is free: only what was corrected at its edge fades.
                    e = min(max(t, a), b)
                    w[t], turn[t], shift[t] = s, R[e].T @ flat, at - p[e]
        U, _, Vt = np.linalg.svd(np.eye(3) * (1 - w)[:, None, None] + turn * w[:, None, None])
        D = np.tile(np.eye(3), (T, 1, 1))
        D[:, 2, 2] = np.sign(np.linalg.det(U @ Vt))
        new = R @ (U @ D @ Vt)
        q = p + shift * w[:, None]
        for c in kids:
            motion[:, c, :3, :3] = new
            motion[:, c, 3, :3] = q - pos[j] @ new
    return motion


def hinged(rig, rot, pos, poles):
    """The standing pose with thighs and shins turned about their own length so that each knee bends in the
    plane it bends in during the clip."""
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    rot = rot.copy()
    for k, limb in enumerate(rig.limbs):
        if limb["type"] != "leg":
            continue
        a, b, c = limb["joints"][:3]
        n0 = unit(np.cross(pos[b] - pos[a], pos[c] - pos[a]))
        A, B, C = rig.P[:, a], rig.P[:, b], rig.P[:, c]
        n = unit(np.cross(poles[:, k] - A, C - A))
        bend = np.linalg.norm(np.cross(B - A, unit(C - A)), axis=1)
        for j, end in ((a, b), (b, c)):
            axis = unit((np.einsum("tba,tb->ta", rig.R[:, j], n) * bend[:, None]).sum(0))  # the hinge, seen from the bone
            u = unit(pos[end] - pos[j])
            x, y = rot[j] @ axis, n0
            x, y = unit(x - (x @ u) * u), unit(y - (y @ u) * u)
            angle = np.arctan2(np.cross(x, y) @ u, x @ y)
            K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            rot[j] = (np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K) @ rot[j]
    return rot


def hinge(rig, motion, pos, poles):
    """A knee is a hinge: thigh and shin turn about their own length only with the plane of the leg. The
    joints stay where they are; FK and IK then show the same leg. Changes `motion`."""
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
    for k, limb in enumerate(rig.limbs):
        if limb["type"] != "leg":
            continue
        a, b, c = limb["joints"][:3]
        n0 = np.cross(pos[b] - pos[a], pos[c] - pos[a])
        if np.linalg.norm(n0) < .01 * np.linalg.norm(pos[c] - pos[a]) ** 2:
            continue  # a straight leg to start from has no plane
        n0 = unit(n0)
        at = {j: pos[j] @ motion[:, j, :3, :3] + motion[:, j, 3, :3] for j in (a, b, c)}
        n = unit(np.cross(poles[:, k] - at[a], at[c] - at[a]))
        for j, end in ((a, b), (b, c)):
            u0, u = unit(pos[end] - pos[j]), unit(at[end] - at[j])
            m0 = unit(n0 - (n0 @ u0) * u0)
            m = unit(n - (n * u).sum(1, keepdims=True) * u)
            first = np.stack([u0, m0, np.cross(u0, m0)])  # rows
            now = np.stack([u, m, np.cross(u, m)], 1)
            R = np.einsum("ab,tac->tbc", first, now)  # row vectors: x' = x R
            motion[:, j, :3, :3] = R
            motion[:, j, 3, :3] = at[j] - np.einsum("b,tbc->tc", pos[j], R)


def level(rig, motion, pos):
    """Rotation (row vectors) of each paw control so that it lies flat when the paw is on the ground.
    The paw itself is a small shape: its own angle in the standing pose is never that exact."""
    out, planted = [], []
    for limb in rig.limbs:
        j = limb["joints"][min(3, len(limb["joints"]) - 1)]
        R = motion[:, j, :3, :3]
        y = (pos[j] @ R + motion[:, j, 3, :3])[:, 1]
        down = np.argsort(y)[:max(3, int(.35 * len(y)))]
        up = R[down][:, :, 1].mean(0)  # the ground's normal, seen from the paw
        out.append(_align(np.array([0., 1, 0]), up / np.linalg.norm(up)).T)
        planted.append(down)
    return np.array(out), planted


def paws(rig, pos, W, points, turns, planted, frames, motion, size):
    """{"foot:joint": outline} of every paw, seen from its levelled control, on the ground.
    points: (len(frames), V, 3), the moving skin."""
    out = {}
    for k, limb in enumerate(rig.limbs):
        j = limb["joints"][min(3, len(limb["joints"]) - 1)]
        kids = [c for c, p in enumerate(rig.parent) if p == j]
        own = W[:, [j] + kids].sum(1)
        near = np.flatnonzero(own > min(.6, .6 * own.max()))  # a stiff foot shares its skin with the leg
        order = [f for f in range(len(frames)) if frames[f] in planted[k]] or [int(np.argmin(np.abs(frames - planted[k][0])))]
        if len(near) < 8:
            continue
        rings, low = [], []
        for f in order:
            R = turns[k] @ motion[frames[f], j, :3, :3]
            at = pos[j] @ motion[frames[f], j, :3, :3] + motion[frames[f], j, 3, :3]
            x = (points[f][near] - at) @ R.T + pos[j]
            rings.append(_outline(x[:, [0, 2]], .012 * size))
            low.append(np.percentile(x[:, 1], 2))
        ring = np.mean(rings, 0)
        out["foot:" + rig.names[j]] = np.stack([ring[:, 0], np.full(RING, np.median(low)), ring[:, 1]], 1)
    return out


def outlines(rig, pos, mesh, W, size, moving=None, motion=None):
    """{joint: (RING, 3)} outline of the body across every bone, and {"foot:joint": ...} around
    every paw on the ground, in the standing pose. With the moving skin, a ring is the mean of
    what the bone carries over the clip, so it stays on the body when the body bends. Left and right are mirror images."""
    names, S = list(rig.names), np.array([-1., 1, 1])
    moving = [] if moving is None else moving
    kids = [[c for c, p in enumerate(rig.parent) if p == j] for j in range(len(names))]
    out, trunk = {}, None
    if "chest" in names:
        trunk = pos[names.index("chest")] - pos[0]
        trunk = trunk / np.linalg.norm(trunk)
    for j, name in enumerate(names):
        if not rig.deform[j]:
            continue
        own = [k for k in kids[j] if names[k][:2] == name[:2] or name[:2] not in ("L_", "R_") and names[k][:2] not in ("L_", "R_")]
        if not own:
            continue
        c = own[0]
        axis = pos[c] - pos[j]
        long = np.linalg.norm(axis)
        axis = axis / max(long, 1e-9)
        if name.startswith(("pelvis", "spine", "chest")) and trunk is not None:  # rings side by side, not crossing
            axis = .25 * axis + .75 * trunk
            axis /= np.linalg.norm(axis)
        elif name.startswith("neck") and trunk is not None:
            axis = axis + .6 * trunk
            axis /= np.linalg.norm(axis)
        # Rings sit a little along the bone: at a joint two of them would touch.
        side = name[:2] in ("L_", "R_")
        at = pos[j] + axis * long * (.45 if side or name.startswith("neck") else .3 if name != "head" else .2)
        up = np.array([0, 0, 1.]) if abs(axis[1]) > .7 else np.array([0, 1., 0])
        u = np.cross(up, axis)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        if side:  # only this limb
            mine = W[:, [j] + kids[j] + ([rig.parent[j]] if names[rig.parent[j]][:2] == name[:2] else [])].sum(1) > .55
        elif name.startswith(("neck", "head")):  # its own flesh only: the ring must stay on it when it bends
            mine = W[:, [j] + kids[j]].sum(1) > .5
            if mine.sum() < 30:
                mine = W[:, [j, rig.parent[j]] + kids[j]].sum(1) > .5
        else:  # the trunk, without the legs
            mine = W[:, [k for k, n in enumerate(names) if n[:2] not in ("L_", "R_") or n[2:] in ("scapula", "hip", "clavicle")]].sum(1) > .6
        found = []
        for f in range(-1, len(moving)):
            x = mesh[mine] if f < 0 else (moving[f][mine] - motion[f, j, 3, :3]) @ motion[f, j, :3, :3].T
            d = (x - at) @ axis
            for slab in (.012, .025, .05):
                near = np.abs(d) < slab * size
                if near.sum() > 40:
                    break
            if near.sum() < 8:
                continue
            q = (x[near] - at) @ np.stack([u, v], 1)
            if side or name.startswith("tail"):  # parts of the body that happen to be in the plane
                q = q[np.linalg.norm(q, axis=1) < 2.2 * np.median(np.linalg.norm(q, axis=1)) + 1e-6]
            else:  # as wide on the left as on the right
                q = np.concatenate([q, q * [-1, 1] + [2 * -at[0] * u[0], 0]])
            found.append(_outline(q, (.012 if side or name.startswith("tail") else .026) * size))
        if not found:
            continue
        ring = np.mean(found, 0)
        out[name] = at + ring @ np.stack([u, v])
    for j, name in enumerate(names):
        if name[2:] not in ("paw", "front_paw", "ball", "foot") or name[:2] not in ("L_", "R_"):
            continue
        ids = [j] + kids[j]
        near = W[:, ids].sum(1)
        near = near > min(.6, .6 * near.max())
        if near.sum() < 8:
            continue
        x = mesh[near]
        low = x[:, 1] < x[:, 1].min() + .35 * np.ptp(x[:, 1])
        ring = _outline(x[low][:, [0, 2]], .012 * size)
        out["foot:" + name] = np.stack([ring[:, 0], np.full(RING, max(x[:, 1].min(), 0) + .002 * size), ring[:, 1]], 1)
    # Mirror: the mean of both sides.
    flip = (RING // 2 - np.arange(RING)) % RING
    done = {}
    for key, ring in out.items():
        tag, name = ("foot:", key[5:]) if key.startswith("foot:") else ("", key)
        other = out.get(tag + twin(name))
        if other is None:
            done[key] = ring
            continue
        m = other * S
        # Pair the points that are closest, whichever way round the outline goes.
        best = min((m[::d][(np.arange(RING) + s) % RING] for d in (1, -1) for s in range(RING)), key=lambda q: np.square(q - ring).sum())
        done[key] = .5 * (ring + best)
    return done
