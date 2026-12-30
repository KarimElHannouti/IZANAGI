"""The tail follows its own centre line in the footage.

A tail turns, folds and foreshortens faster than an outline can tell: matched by its outline alone it curls up
inside of its own silhouette. Here the part of the cut-out that the body does not explain gives a line from the
root of the tail to its tip; the chain is laid along it, in 3D, moving as calmly as the picture allows."""
import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def chain(names, parent):
    """Joints of the tail from its root to its tip, or []."""
    line = [i for i, n in enumerate(names) if n.startswith("tail")]
    root = [i for i in line if parent[i] not in line]
    if len(root) != 1:
        return []
    out = root
    while True:
        kids = [i for i in line if parent[i] == out[-1]]
        if len(kids) != 1:
            return out if len(out) > 3 else []
        out.append(kids[0])


def _geodesic(cost, start):
    h, w = cost.shape
    ids = np.arange(h * w).reshape(h, w)
    a, b, c = [], [], []
    for dy, dx, l in ((0, 1, 1.), (1, 0, 1.), (1, 1, 2 ** .5), (1, -1, 2 ** .5)):
        p, q = ids[: h - dy, max(0, -dx): w - max(0, dx)], ids[dy:, max(0, dx): w - max(0, -dx)]
        a.append(p.ravel()), b.append(q.ravel()), c.append(((cost.ravel()[p] + cost.ravel()[q]) / 2 * l).ravel())
    g = coo_matrix((np.concatenate(c), (np.concatenate(a), np.concatenate(b))), (h * w, h * w)).tocsr()
    far, before = dijkstra(g, directed=False, indices=int(ids[start]), return_predecessors=True)
    return far.reshape(h, w), before


def centre_line(mask, body, root, near, tail_now=None):
    """From the root of the tail to its tip through the middle of the mask: points in pixels, and how sure it is."""
    ys, xs = np.nonzero(mask)
    size = np.ptp(xs) + np.ptp(ys)
    g = max(2, int(size * .008))
    rest = mask & (1 - cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1))))
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(rest)
    best = None
    for i in range(1, n):
        if stat[i, 4] < (size * .02) ** 2:
            continue
        y, x = np.nonzero(lab == i)
        gap = np.hypot(x - near[0], y - near[1]).min() / size
        score = stat[i, 4] ** .5 / (1 + (gap / .06) ** 2)
        if best is None or score > best[0]:
            same = 0. if tail_now is None else tail_now[y, x].mean()
            best = score, i, gap, same
    if best is None or (best[2] > .03 and best[3] < .5) or best[2] > .1:
        return None
    part = lab == best[1]
    y, x = np.nonzero(part)
    pad = int(.05 * size)
    x0, y0 = max(0, int(min(x.min(), root[0])) - pad), max(0, int(min(y.min(), root[1])) - pad)
    x1, y1 = int(max(x.max(), root[0])) + pad, int(max(y.max(), root[1])) + pad
    a, c = mask[y0:y1, x0:x1], part[y0:y1, x0:x1].astype(np.uint8)
    k = min(1., 170 / max(a.shape))
    dim = (max(4, int(a.shape[1] * k)), max(4, int(a.shape[0] * k)))
    a, c = cv2.resize(a, dim, interpolation=cv2.INTER_NEAREST), cv2.resize(c, dim, interpolation=cv2.INTER_NEAREST)
    fx, fy = dim[0] / (min(x1, mask.shape[1]) - x0), dim[1] / (min(y1, mask.shape[0]) - y0)
    depth = cv2.distanceTransform(cv2.copyMakeBorder(a, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    start = (int(np.clip(round((root[1] - y0) * fy), 0, dim[1] - 1)), int(np.clip(round((root[0] - x0) * fx), 0, dim[0] - 1)))
    plain, _ = _geodesic(np.where(a > 0, 1., 60.), start)
    tip = np.unravel_index(np.where(c > 0, plain, -1).argmax(), c.shape)
    if c.sum() < 6:
        return None
    _, before = _geodesic(np.where(a > 0, 1 + 6 / (depth + .3), 60.), start)
    at, line = int(tip[0] * dim[0] + tip[1]), []
    while at >= 0:
        line.append((at % dim[0], at // dim[0]))
        at = int(before[at])
    line = np.array(line[::-1], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    if s[-1] < 4:
        return None
    line = np.stack([np.interp(np.linspace(0, s[-1], 64), s, line[:, i]) for i in range(2)], 1)
    k = np.exp(-.5 * (np.arange(-8, 9) / 3.5) ** 2)
    k /= k.sum()
    y, x = np.round(line[38:, 1]).astype(int).clip(0, dim[1] - 1), np.round(line[38:, 0]).astype(int).clip(0, dim[0] - 1)
    if cv2.dilate(c, np.ones((3, 3), np.uint8))[y, x].mean() < .85:
        return None  # it runs through the body: that is not the tail
    ends = line[[0, -1]].copy()
    line = np.stack([np.convolve(np.pad(line[:, i], 8, mode="reflect", reflect_type="odd"), k, "valid") for i in range(2)], 1)
    line[[0, -1]] = ends
    return line / [fx, fy] + [x0, y0]


def follow(R, P, rest, parent, line, cam_R, cam_t, focal, middle, lines, sure, calm=1., away=None, size=1., log=print):
    """Lays the chain `line` along the centre lines. R, P: world rotation and place of all joints on every frame.
    away: how much further than the hips the outer half of the tail is on every frame, in parts of the body, as the depth of
    the picture has it; 0 where it does not say."""
    import dlls  # before torch
    import torch
    T, n = len(R), len(line)
    up = parent[line[0]]
    length = np.linalg.norm(np.diff(rest[line], axis=0), axis=1)
    whole = length.sum()
    share = np.r_[0, np.cumsum(length)] / whole
    B = R[:, up]  # directions live in the frame of the body: that is where a tail moves calmly
    old = np.diff(P[:, line], axis=1)
    old = np.einsum("tba,tib->tia", B, old / np.linalg.norm(old, axis=2, keepdims=True))
    fold = (old[:, 1:] * old[:, :-1]).sum(2).min(1) < .35
    seen = np.array([l is not None for l in lines])
    goal = np.zeros((T, n, 2))
    for t in np.flatnonzero(seen):
        goal[t] = [[np.interp(s, np.linspace(0, 1, len(lines[t])), lines[t][:, i]) for i in range(2)] for s in share]
    root = np.einsum("ab,tb->ta", np.eye(3), np.einsum("tab,tb->ta", cam_R, P[:, line[0]]) + cam_t)
    unit = focal / root[:, 2] * whole  # pixels of the whole tail, seen from the side
    F = np.einsum("tab,tbc->tac", cam_R, B)
    seen_len = np.array([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() if l is not None else 0 for l in lines]) / unit
    for t in np.flatnonzero(seen):  # a stump between two whole tails is something else
        near = [seen_len[k] for k in range(max(0, t - 6), min(T, t + 7)) if seen[k]]
        if seen_len[t] < .3 or seen_len[t] < .5 * np.median(near):
            seen[t] = False
    log("tail: a line on %d of %d frames, folded up before on %d" % (seen.sum(), T, fold.sum()))
    D = torch.float64
    to = lambda a: torch.as_tensor(np.asarray(a), dtype=D)
    w = to(np.where(seen, sure, 0.))
    trust = to(np.where(fold, 0., np.where(seen, .15, .4)))
    G, U, Fr, Ro = to(goal), to(unit), to(F), to(root)
    L = to(length)

    def places(d):
        d = d / d.norm(dim=2, keepdim=True)
        c = torch.einsum("tab,tib->tia", Fr, d) * L[None, :, None]
        x = Ro[:, None] + torch.cat([torch.zeros(T, 1, 3, dtype=D), torch.cumsum(c, 1)], 1)
        return d, focal * x[..., :2] / x[..., 2:] + to(middle), x[..., 2] - x[:, :1, 2]

    known = np.flatnonzero(away) if away is not None else []
    outer = share > .5

    def lay(ways, told=None):
        best = None
        for side in ways:  # away from the camera or towards it: a picture alone does not say; 2: as its depth has it
            start = old.copy()
            for t in np.flatnonzero(seen & fold | seen & (side != 0)):
                v = np.diff(goal[t], axis=0) / unit[t] / (length / whole)[:, None]
                flat = np.linalg.norm(v, axis=1)
                v = v / np.maximum(flat, 1)[:, None]
                z = np.sqrt(np.clip(1 - np.minimum(flat, 1) ** 2, 0, 1)) * (turned[t] if side == 2 else side or 1)
                start[t] = np.einsum("ba,ib->ia", F[t], np.concatenate([v, z[:, None]], 1))
            good = np.flatnonzero(seen | ~fold)
            for t in np.flatnonzero(~seen & fold):
                a, b = good[good < t], good[good > t]
                start[t] = start[a[-1]] if len(a) and (not len(b) or t - a[-1] <= b[0] - t) else start[b[0]]
            d = to(start + 1e-6).clone().requires_grad_(True)
            was = to(old)
            opt = torch.optim.Adam([d], lr=.03)
            for it in range(700):
                if it == 450:
                    opt.param_groups[0]["lr"] = .008
                u, q, z_ = places(d)
                off = (q - G).norm(dim=2) / U[:, None]
                fit = (w[:, None] * (torch.sqrt(off ** 2 + .01 ** 2) - .01) * to(np.r_[0, np.ones(n - 2), 1.5])).sum() / T
                turn = ((u[2:] - 2 * u[1:-1] + u[:-2]) ** 2).sum() / T
                pace = ((u[1:] - u[:-1]) ** 2).sum() / T
                bend = ((u[:, 1:] - u[:, :-1]) ** 2).sum() / T
                twice = ((u[:, 2:] - 2 * u[:, 1:-1] + u[:, :-2]) ** 2).sum() / T
                keep = (trust[:, None] * ((u - was) ** 2).sum(2)).sum() / T
                loss = 6 * fit + calm * (1.3 * turn + .10 * pace) + .05 * bend + .25 * twice + .05 * keep
                if told is not None:  # only the side counts: how far, the network does not know
                    loss = loss + 3 * (torch.relu(.04 - torch.sign(told) * z_[:, outer].mean(1) / size) * (told != 0)).sum() / T
                opt.zero_grad()
                loss.backward()
                opt.step()
            if best is None or float(loss.detach()) < best[0]:
                best = float(loss.detach()), d.detach(), float((off.detach().median(1)[0] * w).sum() / w.sum()), side
        return best

    best = lay((0, 1, -1))
    if len(known) >= 10:
        with torch.no_grad():
            lies = places(best[1])[2][:, outer].mean(1).numpy() / size
        wrong = np.mean(lies[known] * np.sign(away[known]) < -.03)
        if wrong > .5:  # otherwise the outline had it right, and the network has nothing to add
            turned = np.sign(away)[known[np.abs(np.arange(T)[:, None] - known[None]).argmin(1)]]
            best = lay((1, -1, 2), to(np.where(seen, away, 0.)))
            log("tail: it was on the wrong side on %.0f%% of the frames, the depth of the picture shows the right one" % (100 * wrong))
    with torch.no_grad():
        u = places(best[1])[0].numpy()
    log("tail: off its line by %.1f%% of its length" % (100 * best[2]))
    R, P = R.copy(), P.copy()
    u = np.einsum("tab,tib->tia", B, u)
    carry = R[:, up]
    for i, j in enumerate(line):
        if i < n - 1:
            a = np.einsum("tab,b->ta", carry, (rest[line[i + 1]] - rest[j]) / length[i])
            carry = _between(a, u[:, i]) @ carry
        R[:, j] = carry
        if i < n - 1:
            P[:, line[i + 1]] = P[:, j] + u[:, i] * length[i]
    return R, P


def _between(a, b):
    """The smallest turn from a to b."""
    v, c = np.cross(a, b), (a * b).sum(1)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3) + K + K @ K / np.maximum(1 + c, 1e-6)[:, None, None]


def side(rig, line, owner, lines, uv, z, relief, size, log=print):
    """How much further than the hips the outer half of the tail is, as a depth network has it (relief.Relief): (T,) in parts of the
    body, 0 where it does not say. The network is asked along the tail's line in the picture: where the model has its tail
    may be the mistake. None for a tail that hangs (it lies over the legs, and there the network was wrong) and for a short one."""
    names, rest = list(rig.names), np.asarray(rig.pos)
    if relief is None or relief.T < len(uv):
        return None
    import relief as rel
    way, long = rest[line[-1]] - rest[line[0]], np.linalg.norm(np.diff(rest[line], axis=0), axis=1)
    hips, front = rig.parent[line[0]], [names.index(n) for n in ("chest", "head") if n in names]
    body = np.linalg.norm(rest[front[0]] - rest[hips]) if front else 0
    if not front or long.sum() < .8 * body or -way[1] > .6 * np.linalg.norm(way):
        return None
    pick = lambda js: (lambda a: a[:: max(1, len(a) // 400)])(np.flatnonzero(np.isin(owner, js)))
    up = list(rig.parent)
    back = front[0]
    while back > 0 and up[back] != hips:
        back = up[back]
    groups = [pick([hips, max(back, 0)])] + [pick([j]) for j in front]
    if min(len(g) for g in groups) < 12:
        return None
    z = np.where(np.isin(owner, line), 1e6, z)  # the tail may hide the hips only because it is on the wrong side
    net, now, z0 = rel.values(relief, uv, z, size, groups)
    k, same = rel.scale(net, now, 0, list(range(1, 1 + len(front))), z0 / size)
    if k is None or k <= 0 or same < .8:  # it does not even see the chest and the head where they are
        log("tail: the depth of the picture does not go with this animal (%.0f%%), so it has no say" % (100 * same))
        return None
    tail = np.full(len(uv), np.nan)
    for t, l in enumerate(lines):
        if l is not None:
            v, ok = relief.at(t, np.array([[np.interp(s, np.linspace(0, 1, len(l)), l[:, i]) for i in range(2)] for s in np.linspace(.5, .92, 24)]))
            if ok.sum() >= 10:
                tail[t] = np.median(v[ok])
    told = rel.verdict(np.c_[net, tail], z0, size, 0, k, net.shape[1], 0, .08)
    log("tail: the depth of the picture shows its side on %d of %d frames" % (np.sum(told != 0), len(told)))
    return told


def solve(rig, R, P, V, F, I, W, masks, cam_R, cam_t, focal, relief=None, log=print):
    """R and P with the tail on its centre line in the footage. masks: (T, H, W). Unchanged without a tail."""
    line = chain(list(rig.names), list(rig.parent))
    if not line:
        return R, P
    T, h, w = masks.shape
    owner = I[np.arange(len(V)), W.argmax(1)]
    on_tail = np.isin(owner, line)[F].all(1)
    lines, seen_, far_ = [], [], []
    for t in range(T):
        x = np.einsum("vk,vka->va", W, np.einsum("vkab,vkb->vka", R[t][I], V[:, None] - np.asarray(rig.pos)[I]) + P[t][I])
        c, j = x @ cam_R[t].T + cam_t[t], P[t] @ cam_R[t].T + cam_t[t]
        u = np.round((focal * c[:, :2] / c[:, 2:] + [w / 2, h / 2]) * 8).astype(np.int32)
        q = focal * j[:, :2] / j[:, 2:] + [w / 2, h / 2]
        seen_.append((focal * c[:, :2] / c[:, 2:] + [w / 2, h / 2]).astype(np.float32))
        far_.append(c[:, 2].astype(np.float32))
        body, tail = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
        for a in u[F[~on_tail]]:
            cv2.fillConvexPoly(body, a, 1, cv2.LINE_8, 3)
        for a in u[F[on_tail]]:
            cv2.fillConvexPoly(tail, a, 1, cv2.LINE_8, 3)
        lines.append(centre_line(masks[t].astype(np.uint8), body, q[line[0]], q[line[1]], tail > 0))
    if sum(l is not None for l in lines) < .15 * T:
        log("tail: seen too little, left as it was")
        return R, P
    return follow(R, P, np.asarray(rig.pos), list(rig.parent), line, cam_R, cam_t, focal, [w / 2, h / 2], lines, np.ones(T),
                  away=side(rig, line, owner, lines, np.array(seen_), np.array(far_), relief, np.ptp(V, 0).max(), log), size=np.ptp(V, 0).max(), log=log)
