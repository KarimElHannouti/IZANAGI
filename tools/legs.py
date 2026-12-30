"""Legs that hold from every side.

One camera sees a leg's outline, not how far it reaches sideways, and a fit that is free in depth crosses the legs. But a
walking animal's leg is nearly flat: under hip or shoulder, every joint below it is a hinge that swings along the body, and
the whole leg leans in or out by a few degrees. So the legs are written that way, one angle for every bone and one lean for
the leg, start from what ActionMesh saw, and are fitted to the outline once more, together with the trunk."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree

HIND, FRONT = ("hip", "knee", "hock", "paw", "paw_end"), ("front_shoulder", "front_elbow", "front_wrist", "front_paw", "front_paw_end")


WALKS = False  # an animal on four legs, set by match_footage.py: on the first frame its front feet may be in the air like the hands of a raptor


def chains(names, pos=None):
    """The legs it walks on: four, or the hind two of a raptor, whose hands are off the ground."""
    out = [[names.index(s + n) for n in c] for c in (HIND, FRONT) for s in ("L_", "R_") if all(s + n in names for n in c)]
    if len(out) == 4 and pos is not None and not WALKS:
        y = np.asarray(pos, float)[:, 1]
        hind, front = [np.mean([y[c[3]] for c in q]) for q in (out[:2], out[2:])]
        if front - hind > .25 * (np.mean([y[c[0]] for c in out[:2]]) - hind):
            return out[:2]
    return out if len(out) == 4 else out[:2] if len(out) == 2 and out[0][0] == names.index("L_hip") else []


def axes(pos, names):
    """Forward, up and to the left of the model."""
    f = pos[names.index("chest")] - pos[names.index("pelvis")]
    f = f * [1, 0, 1] / np.linalg.norm(f * [1, 0, 1])
    up = np.array([0, 1., 0])
    left = np.cross(up, f)
    side = pos[names.index("L_hip")] - pos[names.index("R_hip")]
    return f, up, left if side @ left > 0 else -left


def turn_to(a, b):
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def flat(rig):
    """Are the legs under the body? A lizard's are not."""
    pos, names = np.asarray(rig.pos, float), list(rig.names)
    legs = chains(names, pos)
    if not legs:
        return False
    f, up, left = axes(pos, names)
    wide = [abs((pos[c[1]] - pos[c[0]]) @ left) / max(np.linalg.norm(pos[c[1]] - pos[c[0]]), 1e-6) for c in legs]
    return max(wide) < .5


def angles(R, X, legs, girdle, f, up, left):
    """How every bone of the legs hangs, seen from the side of its own girdle: 0 straight down, forward positive."""
    out = np.zeros((len(R), len(legs), 4))
    for k, c in enumerate(legs):
        for i in range(4):
            d = np.einsum("tba,tb->ta", R[:, girdle[k]], X[:, c[i + 1]] - X[:, c[i]])
            out[:, k, i] = np.arctan2(d @ f, -(d @ up))
    return np.unwrap(out, axis=0)


def rolls(names, parent, pos, R):
    """How far the hips, the chest, the neck and the head lie over to a side: {joint: (its own left, how high that points on every frame)}."""
    f, up, left = axes(np.asarray(pos, float), names)
    out = {}
    for n in ("pelvis", "chest", "neck_01", "neck", "head"):
        if n in names:
            j = names.index(n)
            kids = [k for k, p in enumerate(parent) if p == j and names[k].startswith(("spine", "chest", "neck", "head"))]
            d = pos[kids[0]] - pos[j] if kids else f
            d = d / max(np.linalg.norm(d), 1e-9)
            own = left - d * (left @ d)
            if np.linalg.norm(own) > .3:
                own /= np.linalg.norm(own)
                out[n] = own, np.asarray(R, float)[:, j] @ own @ up
    return out


def solve(rig, R, P, V, F, I, W, masks, cam_R, cam_t, focal, contacts, size, its=420, pins=None, seen_roll=None, spots=None, log=print):
    """R, P: (T, J, 3, 3) and (T, J, 3) in the footage's world, the ground at 0, y up. rig.R, rig.P: ActionMesh's own
    motion. seen_roll: rolls() of the animated mesh, when rig is not its own. spots: other places of the body
    that are known in the picture, [{joint, at, tracked}] as in pins.json. contacts: first frame, last frame, joint of the paw. pins: {paw: {frame: [x, y]}}, the middle of a hoof or a
    paw in the picture, put there by hand or by a tracker. Returns both, with other legs, and the contacts."""
    import dlls  # before torch
    import torch
    torch.manual_seed(0)
    T, J, parent, names, pos = len(R), len(rig.pos), rig.parent, list(rig.names), np.asarray(rig.pos, float)
    legs = chains(names, pos)
    n_, other = len(legs), [k ^ 1 for k in range(len(legs))]
    girdle = ([names.index("pelvis")] * 2 + [names.index("chest")] * 2)[:n_]
    f, up, left = axes(pos, names)
    D = torch.float32
    T_ = lambda x: torch.tensor(np.asarray(x), dtype=D)
    seen = angles(np.asarray(rig.R[:T], float), np.asarray(rig.P[:T], float), legs, girdle, f, up, left)
    now = angles(np.asarray(R, float), np.asarray(P, float), legs, girdle, f, up, left)
    now += 2 * np.pi * np.round((seen - now) / (2 * np.pi))
    # how far each joint opens and closes: what ActionMesh shows, and a little more
    between = np.diff(seen, axis=2)
    low, high = np.percentile(between, 1, axis=0) - .15, np.percentile(between, 99, axis=0) + .15
    # both sides are built alike
    low, high = np.minimum(low, low[other]), np.maximum(high, high[other])
    C, first = np.zeros((n_, 4, 3, 3)), np.zeros((n_, 4))
    for k, c in enumerate(legs):
        for i in range(4):
            b = pos[c[i + 1]] - pos[c[i]]
            b /= np.linalg.norm(b)
            g = b - (b @ left) * left
            g /= np.linalg.norm(g)
            C[k, i], first[k, i] = turn_to(b, g), np.arctan2(g @ f, -(g @ up))
    # a turn about "left" that carries straight down forward
    sign = np.sign(np.cross(left, -up) @ f)
    where = {j: (k, i) for k, c in enumerate(legs) for i, j in enumerate(c[:4])}
    ends = {c[4]: c[3] for c in legs}
    local = np.stack([R[:, j] if p < 0 else np.swapaxes(R[:, p], 1, 2) @ R[:, j] for j, p in enumerate(parent)], 1)
    local, root, rest, Rc, tc = T_(local), T_(P[:, 0]), T_(pos), T_(cam_R), T_(cam_t)
    C_, first_, left_, f_, up_ = T_(C), T_(first), T_(left), T_(f), T_(up)
    lo_, hi_, seen_ = T_(low), T_(high), T_(seen)
    H, Wd = masks.shape[1:]
    place, sure = np.zeros((T, n_, 2)), np.zeros((T, n_))
    if pins:
        contacts = []
        for k, c in enumerate(legs):
            p = {int(t): np.array(x, float) for t, x in pins.get(names[c[3]], {}).items() if int(t) < T}
            if len(p) < 2:
                continue
            at = np.array(sorted(p))
            xy = np.array([p[t] for t in at])
            for i in range(2):
                place[:, k, i] = PchipInterpolator(at, xy[:, i], extrapolate=True)(np.arange(T).clip(at[0], at[-1]))
            gap = np.array([np.abs(at - t).min() for t in range(T)])
            sure[:, k] = np.where((np.arange(T) >= at[0]) & (np.arange(T) <= at[-1]), np.exp(-(gap / 3.) ** 2), 0)
            sure[at, k] = 1
            # On the ground a pin has a place in the world, and a paw that stands keeps it.
            tall = .03 * size * .5
            d = np.einsum("tba,tb->ta", cam_R, np.c_[(place[:, k] - [Wd / 2, H / 2]) / focal, np.ones(T)])
            C0 = -np.einsum("tba,tb->ta", cam_R, cam_t)
            s = (tall - C0[:, 1]) / np.where(np.abs(d[:, 1]) < 1e-6, -1e-6, d[:, 1])
            spot = C0 + s[:, None] * d
            # one spot on the ground explains the pins of a whole stand, to a few pixels
            def astray(x, a, e):
                y = np.einsum("tab,b->ta", cam_R[a:e + 1], x) + cam_t[a:e + 1]
                return np.abs(y[:, :2] / y[:, 2:] * focal + [Wd / 2, H / 2] - place[a:e + 1, k]).max(1)
            fine, good = .0065 * Wd, (s > 0) & (sure[:, k] > .1)
            t = 0
            while t < T:
                e = t
                while good[t] and e + 1 < T and good[e + 1] and astray(np.median(spot[t:e + 2], 0), t, e + 1).max() < fine:
                    e += 1
                if e - t >= 5:
                    contacts.append((t, e, c[3]))
                t = e + 1
        # Two stands with no time for a step between them: one stand when the spots are close, else room for the step.
        joined = []
        for a, b, j in sorted(contacts, key=lambda c: (c[2], c[0])):
            if joined and joined[-1][2] == j and a - joined[-1][1] < 5:
                k = [c[3] for c in legs].index(j)
                a0, b0, _ = joined[-1]
                d = np.einsum("tba,tb->ta", cam_R, np.c_[(place[:, k] - [Wd / 2, H / 2]) / focal, np.ones(T)])
                C0 = -np.einsum("tba,tb->ta", cam_R, cam_t)
                spot = C0 + ((.015 * size - C0[:, 1]) / d[:, 1])[:, None] * d
                y = np.einsum("tab,b->ta", cam_R[a0:b + 1], np.median(spot[a0:b + 1], 0)) + cam_t[a0:b + 1]
                if np.abs(y[:, :2] / y[:, 2:] * focal + [Wd / 2, H / 2] - place[a0:b + 1, k]).max() < .008 * Wd:
                    joined[-1] = (a0, b, j)
                    continue
                give = 5 - (a - b0)
                cut = min(give, max(b0 - a0 - 4, 0))
                joined[-1] = (a0, b0 - cut, j)
                a += min(give - cut, max(b - a - 4, 0))
            joined.append((a, b, j))
        contacts = joined
        log("pinned: " + ", ".join("%s %d-%d" % (names[j], a, b) for a, b, j in contacts))
    contacts = [c for c in contacts if c[2] in [q[3] for q in legs]]
    goal, hold = T_(P), torch.zeros(T, J)
    for a, b, j in contacts:
        if pins:
            k = [c[3] for c in legs].index(j)
            d = np.einsum("tba,tb->ta", cam_R, np.c_[(place[:, k] - [Wd / 2, H / 2]) / focal, np.ones(T)])
            C0 = -np.einsum("tba,tb->ta", cam_R, cam_t)
            spot = C0 + ((.015 * size - C0[:, 1]) / d[:, 1])[:, None] * d
            goal[a:b + 1, j] = T_(np.median(spot[a:b + 1], 0))
        else:
            goal[a:b + 1, j] = goal[a:b + 1, j].median(0).values
        hold[a:b + 1, j] = 1.
    place_, sure_ = T_(place), T_(sure)
    # Where it stands on three feet or four, the centre of gravity stays over them. On two legs it stays over the two feet
    # while both are down, and beside the one that carries it only by a little; in a run it may fall ahead of them.
    from scipy.spatial import ConvexHull
    import balance
    mass, heart = balance.masses(np.asarray(V, float), F, I, W, pos, J, names if WALKS else None)
    walls = np.zeros((T, 6, 3))
    for t in range(T):
        on = [j for a, b, j in contacts if a <= t <= b]
        if len(on) >= 3:
            q = ConvexHull(goal[t, on][:, [0, 2]].numpy()).equations[:6]
            walls[t, :len(q)] = q
        elif on and n_ == 2:
            fast = np.linalg.norm(P[min(t + 2, T - 1), 0] - P[max(t - 2, 0), 0]) / 4 / size
            ahead = np.array(R[t][girdle[0]] @ f)[[0, 2]]
            ahead /= max(np.linalg.norm(ahead), 1e-9)
            aside, spots = np.array([-ahead[1], ahead[0]]), goal[t, on][:, [0, 2]].numpy()
            room = .07 * size + (.12 * size if len(on) == 1 else 0) + 8 * fast * size  # ahead of and behind the feet
            for q, (d, extra) in enumerate(((ahead, room), (-ahead, room), (aside, .035 * size), (-aside, .035 * size))):
                walls[t, q] = [d[0], d[1], -((spots @ d).max() + extra)]
    walls_, mass_, heart_ = T_(walls), T_(mass), T_(heart)
    masks = (np.asarray(masks[:T]) > 0).astype(np.uint8)
    N = 360
    line, span, away = np.zeros((T, N, 2)), np.zeros(T), np.zeros((T, H // 2, Wd // 2), np.float32)
    keep = np.zeros((T, N), np.float32)
    for t in range(T):
        away[t] = edt(cv2.resize(masks[t], (Wd // 2, H // 2), interpolation=cv2.INTER_NEAREST) == 0) * 2
        cs, _ = cv2.findContours(masks[t], cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cs = [c[:, 0] for c in cs if len(c) > 40]
        if not cs:
            span[t] = 1
            continue
        c = np.concatenate(cs).astype(float)
        line[t] = c[np.linspace(0, len(c) - 1, N).astype(int)]
        keep[t] = ((line[t] > 2) & (line[t] < [Wd - 3, H - 3])).all(1)
        span[t] = np.hypot(*np.ptp(c, axis=0))
    dense = np.zeros((len(V), J))
    np.put_along_axis(dense, I, W, 1)
    own = dense.argmax(1)
    tail = np.array([names[j].startswith(("tail", "L_ear", "R_ear")) for j in own])
    low_leg = np.isin(own, [j for c in legs for j in c[1:]])
    body = np.nonzero(~tail)[0]
    rng = np.random.default_rng(0)
    some = np.r_[rng.choice(np.nonzero(~tail & ~low_leg)[0], 500), rng.choice(np.nonzero(low_leg)[0], 900)]
    part = np.sort(np.r_[rng.choice(np.nonzero(~tail & ~low_leg)[0], 2500), rng.choice(np.nonzero(low_leg)[0], 3500), rng.choice(np.nonzero(tail)[0], 800)])
    Vt, It, Wt = T_(V), torch.tensor(I), T_(W)
    line_, span_, keep_, away_ = T_(line), T_(span), T_(keep), torch.tensor(away)
    some = torch.tensor(some)

    def rodrigues(v):
        a = (v.square().sum(-1, keepdim=True) + 1e-12).sqrt()
        k, z = v / a, torch.zeros_like(v[..., 0])
        S = torch.stack([torch.stack([z, -k[..., 2], k[..., 1]], -1), torch.stack([k[..., 2], z, -k[..., 0]], -1), torch.stack([-k[..., 1], k[..., 0], z], -1)], -2)
        a = a[..., None]
        return torch.eye(3) + torch.sin(a) * S + (1 - torch.cos(a)) * (S @ S)

    def pose(par):
        d, Q, X = rodrigues(par["bend"]), [], []
        lean = rodrigues(par["lean"][..., None] * f_)  # (T, 4, 3, 3)
        hang = rodrigues(sign * (par["hang"] - first_)[..., None] * left_) @ C_  # (T, 4, 4, 3, 3)
        for j, p in enumerate(parent):
            if p < 0:
                Q.append(rodrigues(par["turn"]) @ local[:, j])
                X.append(root + par["move"])
                continue
            if j in where:
                k, i = where[j]
                Q.append(Q[girdle[k]] @ lean[:, k] @ hang[:, k, i])
            elif j in ends:
                Q.append(Q[ends[j]])
            else:
                Q.append(Q[p] @ local[:, j] @ d[:, j])
            X.append(X[p] + torch.einsum("tab,b->ta", Q[p], rest[j] - rest[p]))
        return torch.stack(Q, 1), torch.stack(X, 1)

    def points(Q, X, v):
        j = It[v]
        tt = torch.arange(T)[:, None, None].expand(j.shape)
        x = torch.einsum("...kab,...kb->...ka", Q[tt, j], Vt[v][..., None, :] - rest[j]) + X[tt, j]
        x = (Wt[v][..., None] * x).sum(-2)
        c = torch.einsum("tab,tnb->tna", Rc, x) + tc[:, None]
        return torch.stack([c[..., 0] / c[..., 2] * focal + Wd / 2, c[..., 1] / c[..., 2] * focal + H / 2], -1)

    par = dict(turn=torch.zeros(T, 3, requires_grad=True), move=torch.zeros(T, 3, requires_grad=True), bend=torch.zeros(T, J, 3, requires_grad=True),
               hang=T_(seen).clone().requires_grad_(True), lean=torch.zeros(T, n_, requires_grad=True))
    marks = [(int(t), names.index(m["joint"]), m["at"], xy) for m in spots or () for t, xy in m["tracked"].items() if int(t) < T]
    if marks:
        m_t, m_j = torch.tensor([m[0] for m in marks]), torch.tensor([m[1] for m in marks])
        m_at, m_xy = T_([m[2] for m in marks]), T_([m[3] for m in marks])
    # One camera hardly sees the body lie over to a side, and a fit makes it up; the 3D of the mesh knew it better. The hips
    # say how the two worlds stand to each other.
    ours, theirs, hold_roll = rolls(names, parent, pos, R), seen_roll or rolls(names, parent, pos, rig.R[:T]), []
    if WALKS and "pelvis" in ours and "pelvis" in theirs:
        angle = lambda x: np.arcsin(np.clip(x[:T], -1, 1))
        room_ = 0. if seen_roll else .26  # its own mesh sits on the picture, and may know better by up to 15 degrees; a new body does not
        lean_ = np.median(angle(ours["pelvis"][1]) - angle(theirs["pelvis"][1]))
        for n, much in (("chest", 60.), ("neck_01", 40.), ("neck", 40.), ("head", 80.)):
            if n in ours and n in theirs:
                goal_ = angle(theirs[n][1]) + lean_
                if np.abs(angle(theirs[n][1])).max() < np.radians(50):  # one that rolls over on the ground is no slip
                    hold_roll.append((names.index(n), T_(ours[n][0]), T_(np.sin(goal_)), much))
    ease = torch.full((J,), 60.)
    for j, n in enumerate(names):
        if n.startswith(("spine", "chest", "neck", "head")) or n.endswith("scapula"):
            ease[j] = 8.
    ease = ease[None, :, None]
    opt = torch.optim.Adam([dict(params=[par["turn"]], lr=.004), dict(params=[par["move"]], lr=.0012 * size), dict(params=[par["bend"]], lr=.006),
                            dict(params=[par["hang"]], lr=.012), dict(params=[par["lean"]], lr=.004)])
    jerk = lambda x: (x[3:] - 3 * x[2:-1] + 3 * x[1:-2] - x[:-3]).square()
    paws = torch.tensor([c[3] for c in legs])
    tips = torch.tensor([c[4] for c in legs])
    under = [np.nonzero(own == c[3])[0] for c in legs]
    near = None
    for it in range(its):
        for g in opt.param_groups:
            g.setdefault("first", g["lr"])
            g["lr"] = g["first"] * (1 if it < .75 * its else .3)
        opt.zero_grad()
        Q, X = pose(par)
        if it % 10 == 0:
            with torch.no_grad():
                sub = torch.tensor(part)
                uv = points(Q, X, sub[None].expand(T, -1)).numpy()
                near = torch.stack([sub[torch.tensor(cKDTree(uv[t]).query(line[t])[1])] for t in range(T)])
        off = (points(Q, X, near) - line_).square().sum(-1) / span_[:, None] ** 2
        look = (keep_ * off / (1 + off / .04 ** 2)).sum(1) / keep_.sum(1).clamp_min(1)
        u = points(Q, X, some[None].expand(T, -1))
        g = torch.stack([u[..., 0] / (Wd - 1) * 2 - 1, u[..., 1] / (H - 1) * 2 - 1], -1)[:, None]
        out = torch.nn.functional.grid_sample(away_[:, None], g, align_corners=True, padding_mode="border")[:, 0, 0]
        out = out.square() / span_[:, None] ** 2 * (g[:, 0].abs() < 1).all(-1)
        out = (out / (1 + out / .04 ** 2)).mean(1)
        loss = 9000 * look.mean() + 26000 * out.mean()
        hoof = X[:, paws] + .55 * (X[:, tips] - X[:, paws])
        slip = (((hoof if pins else X[:, paws]) - goal[:, paws]) / size).square().sum(-1)
        if pins:
            c = torch.einsum("tab,tnb->tna", Rc, hoof) + tc[:, None]
            c = torch.stack([c[..., 0] / c[..., 2] * focal + Wd / 2, c[..., 1] / c[..., 2] * focal + H / 2], -1)
            far = (c - place_).square().sum(-1) / span_[:, None] ** 2
            loss = loss + 14000 * (sure_ * far / (1 + far / .25 ** 2)).sum() / sure_.sum()
        loss = loss + 40000 * (hold[:, paws] * slip / (1 + slip / .05 ** 2)).sum() / hold.sum().clamp_min(1)
        cog = torch.einsum("j,tja->ta", mass_, torch.einsum("tjab,jb->tja", Q, heart_ - rest) + X)
        tip = (torch.einsum("tea,ta->te", walls_[..., :2], cog[:, [0, 2]]) + walls_[..., 2]).max(1).values
        loss = loss + 1500 * (torch.relu(tip) / size).square().mean()
        # a paw never goes under the ground, and one that touches it does not slide
        y = torch.minimum(X[:, paws, 1], X[:, tips, 1]) / size
        loss = loss + 3000 * torch.relu(.008 - y).square().sum(1).mean()
        if it > .35 * its:
            v = (X[1:, paws][..., [0, 2]] - X[:-1, paws][..., [0, 2]]).square().sum(-1) / size ** 2
            down = torch.exp(-(torch.maximum(y[1:], y[:-1]).detach() - .03).clamp_min(0) / .012)
            loss = loss + 500 * (down * v / (1 + v / .03 ** 2)).sum(1).mean()
        a = par["hang"]
        apart = (a - seen_).square()
        loss = loss + (.35 if pins else 1.1) * (apart / (1 + apart / .5 ** 2)).sum((1, 2)).mean() + 160 * jerk(a).sum((1, 2)).mean()
        b = a[..., 1:] - a[..., :-1]
        loss = loss + 60 * (torch.relu(lo_ - b) + torch.relu(b - hi_)).square().sum((1, 2)).mean()
        loss = loss + 30 * par["lean"].square().sum(1).mean() + 900 * jerk(par["lean"]).sum(1).mean()
        loss = loss + (ease * par["bend"].square()).sum((1, 2)).mean() + 260 * jerk(par["bend"]).sum((1, 2)).mean()
        if marks:
            x = torch.einsum("nab,nb->na", Q[m_t, m_j], m_at - rest[m_j]) + X[m_t, m_j]
            x = torch.einsum("nab,nb->na", Rc[m_t], x) + tc[m_t]
            far = (x[:, :2] / x[:, 2:] * focal + torch.tensor([Wd / 2, H / 2]) - m_xy).square().sum(-1) / span_[m_t] ** 2
            loss = loss + 7000 * (far / (1 + far / .05 ** 2)).mean()
        for j, own_, goal_, much in hold_roll:
            over = (torch.einsum("tab,b->ta", Q[:, j], own_)[:, 1] - goal_).abs()
            loss = loss + much * (torch.relu(over - room_) if room_ else over).square().mean()
        loss = loss + 12 * par["turn"].square().sum(1).mean() + 4000 * jerk(par["turn"]).sum(1).mean()
        loss = loss + 60 * (par["move"] / size).square().sum(1).mean() + 30000 * jerk(par["move"] / size).sum(1).mean()
        loss.backward()
        opt.step()
        if it % 60 == 0 or it == its - 1:
            log("  legs %d: loss %.2f, outline %.2f%%, outside %.2f%%" % (it, float(loss.detach()), 100 * float(look.detach().sqrt().mean()), 100 * float(out.detach().sqrt().mean())))
    with torch.no_grad():
        Q, X = pose(par)
        lean = np.degrees(np.abs(par["lean"].numpy()))
        log("Legs: flat from every side, they lean in or out by %.1f degrees on average and at most %.1f; outline %.2f%% off" % (lean.mean(), lean.max(), 100 * float(look.sqrt().mean())))
        if pins:
            log("Legs: the pinned hooves are %.1f pixels from their pins" % float((sure_ * (c - place_).square().sum(-1).sqrt()).sum() / sure_.sum()))
        balance.check(Q.numpy().astype(float), X.numpy().astype(float), pos, np.asarray(V, float), F, I, W, contacts, {c[3]: c[4] for c in legs}, log, names if WALKS else None)
        return Q.numpy().astype(float), X.numpy().astype(float), np.array(contacts, int).reshape(-1, 3)
