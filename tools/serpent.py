"""A snake in the footage: its middle line on every frame, laid on the ground.

A long body on the ground has no secrets from a camera that is known: every point of its middle line lies one
half-thickness above the ground, on the line of sight. The motion comes from the picture alone, sharp and without
sliding; the rig only has to follow it."""
import os

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np

import tails

N = 240


def middle(mask, before=None):
    """(N, 2) pixels from the tail to the head, and the half-thickness in pixels along it. before: the line of the
    frame before, which tells the head from the tail."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 40:
        return None
    pad = 6
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad + 1, ys.max() + pad + 1
    a = mask[y0:y1, x0:x1].astype(np.uint8)
    k = min(3., 620 / max(a.shape))
    b = (cv2.GaussianBlur(cv2.resize(a * 255, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), (0, 0), .8) > 127).astype(np.uint8)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(b)
    if n > 2:  # pieces that a stone or a blade of grass cut off: bridge small gaps
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n, lab, stat, _ = cv2.connectedComponentsWithStats(b)
        b = (lab == 1 + stat[1:, 4].argmax()).astype(np.uint8)
    depth = cv2.distanceTransform(cv2.copyMakeBorder(b, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    inside = np.where(b > 0, 1., 400.)
    some = np.argwhere(b > 0)
    far = lambda p: np.unravel_index(np.where(b > 0, tails._geodesic(inside, p)[0], -1).argmax(), b.shape)
    one = far(tuple(some[len(some) // 2]))
    two = far(one)
    _, back = tails._geodesic(np.where(b > 0, 1 + 9 / (depth + .2) ** 1.3, 4000.), one)
    at, line = int(two[0] * b.shape[1] + two[1]), []
    while at >= 0:
        line.append((at % b.shape[1], at // b.shape[1]))
        at = int(back[at])
    line = np.array(line[::-1], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    even = np.linspace(0, s[-1], N)
    line = np.stack([np.interp(even, s, line[:, i]) for i in range(2)], 1)
    g = np.exp(-.5 * (np.arange(-9, 10) / 3.) ** 2)
    g /= g.sum()
    soft = lambda x: np.convolve(np.pad(x, 9, mode="reflect", reflect_type="odd"), g, "valid")
    line = np.stack([soft(line[:, i]) for i in range(2)], 1)
    # the shortest way cuts the corners: back to the middle, sideways only
    round_ = cv2.GaussianBlur(depth, (0, 0), 1.5)
    gx, gy = cv2.Sobel(round_, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(round_, cv2.CV_32F, 0, 1) / 8
    look = lambda im: cv2.remap(im, line[:, 0].astype(np.float32), line[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()
    ends = line[[0, -1]].copy()
    for _ in range(160):
        d = np.gradient(line, axis=0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        push = np.stack([look(gx), look(gy)], 1)
        push -= (push * d).sum(1, keepdims=True) * d
        line = line + np.clip(push, -1, 1) * np.minimum(1, np.minimum(np.arange(N), np.arange(N)[::-1]) / 12.)[:, None]
        line = np.stack([.85 * line[:, i] + .15 * soft(line[:, i]) for i in range(2)], 1)
        line[[0, -1]] = ends
    wide = cv2.remap(depth, line[:, 0].astype(np.float32), line[:, 1].astype(np.float32), cv2.INTER_LINEAR).ravel()
    wide = soft(np.maximum(wide, .3)).clip(.3) / k
    line = line / k + [x0, y0]
    if before is not None:
        turned = np.linalg.norm(line[::-1] - before, axis=1).mean() < np.linalg.norm(line - before, axis=1).mean()
    else:  # a tail is thinner over a long way
        turned = wide[: N // 6].mean() > wide[-N // 6:].mean()
    return (line[::-1], wide[::-1]) if turned else (line, wide)


def on_ground(line, wide, R, t, f, shape):
    """The middle line in the world: y up, the ground at 0."""
    H, W = shape
    eye = -R.T @ t
    ray = np.c_[(line - [W / 2, H / 2]) / f, np.ones(len(line))] @ R
    r = np.zeros(len(line))
    for _ in range(4):
        far = (r - eye[1]) / ray[:, 1]
        r = wide / f * far
    return eye + ray * far[:, None], r


def at_height(line, y, R, t, f, shape):
    """Where the lines of sight through the middle line are y over the ground."""
    H, W = shape
    eye = -R.T @ t
    ray = np.c_[(line - [W / 2, H / 2]) / f, np.ones(len(line))] @ R
    return eye + ray * ((y - eye[1]) / ray[:, 1])[:, None]


NECK = np.clip((np.linspace(0, 1, N) - .72) / .28, 0, 1)
NECK = NECK * NECK * (3 - 2 * NECK)
size = lambda x: np.linalg.norm(np.diff(x, axis=0), axis=1).sum()


def lift(line, r, R, t, f, shape, long):
    """A head that is held up looks further away than it is. The body keeps its length: that tells how high it is."""
    put = lambda high: size(at_height(line, r + high * NECK, R, t, f, shape))
    tries = np.linspace(0, .25 * long, 60)
    found = np.array([put(h) for h in tries])
    k = np.nonzero(found <= long)[0]
    if not len(k):
        return tries[found.argmin()]
    if k[0] == 0:
        return 0.
    a, b = found[k[0] - 1], found[k[0]]
    return tries[k[0] - 1] + (a - long) / (a - b) * (tries[1] - tries[0])


def soft(x, sigma):
    """Smooth over time, ends included."""
    n = int(3 * sigma) + 1
    k = np.exp(-.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    y = np.pad(x, [(n, n)] + [(0, 0)] * (x.ndim - 1), mode="reflect", reflect_type="odd")
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, y)


def lay(rest, order, curve):
    """Joints on a curve (n, 3), tail to head, the bones as long as they are at rest. rest: (J, 3), order: joints from
    the tail to the head. Every joint starts at its own share of the way and the bones push each other to their length, so
    a tight bend never makes one jump to the other side of it from one frame to the next."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    bone = np.linalg.norm(np.diff(rest[order], axis=0), axis=1)
    at = np.r_[0, np.cumsum(bone)] / bone.sum() * d[-1]
    p = np.stack([np.interp(at, d, curve[:, i]) for i in range(3)], 1)
    flat = p[:, 1].copy()
    for _ in range(300):
        for side in (0, 1):
            v = p[1 + side::2] - p[side:-1:2]
            long = np.linalg.norm(v, axis=1, keepdims=True)
            v *= .5 * (bone[side::2, None] / np.maximum(long, 1e-9) - 1)
            p[side:-1:2] -= v
            p[1 + side::2] += v
        p[:, 1] = flat  # over the ground as the picture has it
    out = [p[0]]
    for i, b in enumerate(bone):
        v = p[i + 1] - p[i]
        out.append(out[-1] + v / max(np.linalg.norm(v), 1e-9) * b)
    return np.array(out) + (p - np.array(out)).mean(0)


def solve(rig, masks, cam, ground, over=(0., 0.), skin=None, up=np.array([0, 1., 0]), log=print):
    """R (T, J, 3, 3), P (T, J, 3), and the size of the camera's unit in the unit of the rig. ground: the height of
    the lowest point of the model under each joint, in the rest pose. over: how far the model goes on after the last joint
    of the tail and of the head. skin: points, faces, joints and weights of the model, to check the result in the picture."""
    names, parent, rest = list(rig.names), list(rig.parent), np.asarray(rig.pos, float)
    kids = lambda j: [k for k, p in enumerate(parent) if p == j]
    front, back = [0], []
    chain = lambda first: first if not kids(first[-1]) else chain(first + [kids(first[-1])[0]])
    for k in kids(0):
        (back if names[k].startswith("tail") else front).extend(chain([k]))
    order = back[::-1] + front
    T, shape, f = len(masks), masks.shape[1:], float(cam["f"])
    lines, last = [], None
    for m in masks:
        got = middle(m.astype(np.uint8), last)
        lines.append(got if got is not None else lines[-1])
        last = lines[-1][0]
    if sum(w[: N // 6].mean() > w[-N // 6:].mean() for _, w in lines) > T / 2:  # the first frame took the tail for the head
        lines = [(l[::-1], w[::-1]) for l, w in lines]
    L = np.array([np.linalg.norm(np.diff(on_ground(l, w, cam["R"][t], cam["t"][t], f, shape)[0], axis=0), axis=1).sum() for t, (l, w) in enumerate(lines)])
    long = np.percentile(L, 20)
    bones = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rest[order], axis=0), axis=1))]
    whole = bones[-1] + sum(over)
    lie = np.interp(np.linspace(0, 1, N), (bones + over[0]) / whole, [rest[j] @ up - ground[j] for j in order])
    unit = whole / long
    high = np.array([lift(l, lie / unit, cam["R"][t], cam["t"][t], f, shape, long * 1.01) for t, (l, _) in enumerate(lines)])
    high = np.median(np.stack([np.roll(np.pad(high, 4, mode="edge"), k)[4:-4] for k in range(-4, 5)]), 0)  # one bad frame is not a nod
    high = np.maximum(soft(high, 2.5), 0)
    log("snake: %d frames, its length holds within %.1f%% where it lies flat; the head is up on %d frames, by up to %.0f%% of its length"
        % (T, 100 * np.std(L[L < long * 1.08]) / long, (high > .01 * long).sum(), 100 * high.max() / long))
    unitv = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)

    def frames(p):
        """Along the body, up from the ground, and across."""
        d = unitv(np.diff(p, axis=0))
        a = np.concatenate([d[:1], d[:len(back) - 1], d[len(back):], d[-1:]])  # a joint carries the piece to its child
        u = unitv(up - (a @ up)[:, None] * a)
        return np.stack([a, u, np.cross(a, u)], 2)
    F0 = frames(rest[order])

    def follow(lines):
        X = []
        for t, l in enumerate(lines):
            x = at_height(l, lie / unit + high[t] * NECK, cam["R"][t], cam["t"][t], f, shape)
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
            a, b = d[-1] * over[0] / whole, d[-1] * (1 - over[1] / whole)
            X.append(np.stack([np.interp(np.linspace(a, b, N), d, x[:, i]) for i in range(3)], 1))
        X = soft(np.array(X), 1.2)
        P, R = np.zeros((T, len(rest), 3)), np.zeros((T, len(rest), 3, 3))
        for t in range(T):
            P[t, order] = lay(rest, order, X[t] * unit)
            R[t, order] = frames(P[t, order]) @ np.swapaxes(F0, 1, 2)
        return R, P
    true = [l for l, _ in lines]
    R, P = follow(true)
    if skin is None:
        return R, P, unit
    # Straight bones cut the bends: the line the rig is laid on goes further out until the skin has the true one.
    # Sideways only and never by more than the body is thick; a frame that this makes worse keeps what it had.
    V, F, I, W = skin
    thick = np.array([np.maximum(soft(w[:, None], 4)[:, 0], w.mean() * .6) for _, w in lines])
    along = np.array([unitv(np.gradient(l, axis=0)) for l in true])
    ends = np.minimum(1, np.minimum(np.arange(N), np.arange(N)[::-1]) / 10.)[:, None]
    size_ = np.mean([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() for l in true])
    more, good, least = np.zeros((T, N, 2)), np.zeros((T, N, 2)), np.full(T, np.inf)
    said = []
    for turn in range(5):
        miss = np.zeros((T, N, 2))
        for t in range(T):
            x = np.einsum("vk,vka->va", W, np.einsum("vkab,vkb->vka", R[t][I], V[:, None] - rest[I]) + P[t][I])
            y = x @ cam["R"][t].T + cam["t"][t] * unit
            uv = np.stack([y[:, 0] / y[:, 2] * f + shape[1] / 2, y[:, 1] / y[:, 2] * f + shape[0] / 2], 1)
            m = np.zeros(shape, np.uint8)
            for q in np.round(uv[F] * 8).astype(np.int32):
                cv2.fillConvexPoly(m, q, 1, cv2.LINE_8, 3)
            got = middle(m, true[t])
            if got is None:
                continue
            apart = np.linalg.norm(true[t][:, None] - got[0][None], axis=2)
            apart[np.abs(np.arange(N)[:, None] - np.arange(N)) > N // 8] = np.inf
            d = true[t] - got[0][apart.argmin(1)]
            miss[t] = d - (d * along[t]).sum(1, keepdims=True) * along[t]
        off = 100 * np.linalg.norm(miss, axis=2).mean(1) / size_
        better = off < least
        good[better], least[better] = more[better], off[better]
        said.append(off.mean())
        if turn and said[-1] > .97 * min(said[:-1]) or turn == 4:
            break
        more = good + np.where(better[:, None, None], .8, 0) * soft(miss, 1.5) * ends
        most = 1.2 * thick[..., None]
        more *= np.minimum(1, most / np.maximum(np.linalg.norm(more, axis=2, keepdims=True), 1e-9))
        R, P = follow([l + d for l, d in zip(true, more)])
    R, P = follow([l + d for l, d in zip(true, soft(good, 1.))])
    log("snake: the middle of the skin lies %.2f%% of its length from the middle of the picture's (%s)" % (least.mean(), ", ".join("%.2f" % x for x in said)))
    return R, P, unit


def model(rig, V, I, W):
    """What solve() needs to know of the model: the ground under each joint, and how far it goes past the end joints."""
    rest, names, parent = np.asarray(rig.pos, float), list(rig.names), list(rig.parent)
    owner = I[np.arange(len(V)), W.argmax(1)]
    low = V[:, 1].min()
    ground = np.array([V[owner == j, 1].min() if (owner == j).sum() > 3 else low for j in range(len(rest))])
    over = []
    for tail in (True, False):
        ends = [j for j in range(len(rest)) if j not in parent and names[j].startswith("tail") == tail]
        if not ends:
            over.append(0.)
            continue
        j = ends[0]
        d = rest[j] - rest[parent[j]]
        d = d / max(np.linalg.norm(d), 1e-9)
        near = np.linalg.norm(V - rest[j], axis=1) < 3 * np.linalg.norm(rest[j] - rest[parent[j]]) + 1e-9
        over.append(float(max(((V[near] - rest[j]) @ d).max(), 0.)) if near.any() else 0.)
    return ground, tuple(over)


def match(project, rig, stand, V, F, I, W, masks, cam, pictures, log=print):
    """The whole step for a snake: match.npz, the camera and the footage for Maya."""
    from izanagi.bundle import Writer
    T = min(len(masks), len(cam["R"]))
    if "level" not in cam:
        raise SystemExit("A snake needs a camera that knows the ground: let tools/footage.py solve it, or save level=1 in cam.npz with y up and the ground at 0.")
    cam = dict(f=float(cam["f"]), R=np.asarray(cam["R"], float)[:T], t=np.asarray(cam["t"], float)[:T])
    ground, over = model(rig, V, I, W)
    R, P, unit = solve(rig, masks[:T], cam, ground, over, (V, F, I, W), log=log)
    # On the first frame it lies on the rig's ground control and looks the way that does.
    d = P[0, list(rig.names).index("spine_02")] - P[0, 0]
    a = -np.arctan2(d[0], d[2])
    Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    home = stand["joints"][0]["position"]
    R, P = Y @ R, P @ Y.T
    shift = np.array([home[0] - P[0, 0, 0], 0, home[2] - P[0, 0, 2]])
    P = P + shift
    cam_R = cam["R"] @ Y.T
    cam_t = cam["t"] * unit - np.einsum("tab,b->ta", cam_R, shift)
    H, Wd = masks.shape[1:]
    np.savez(os.path.join(project, "match.npz"), R=R, P=P, cam_R=cam_R, cam_t=cam_t, f=cam["f"], size=[Wd, H], contacts=np.zeros((0, 3), int))
    flip, m = np.diag([1., -1, -1]), np.zeros((T, 4, 4))
    m[:, 3, 3] = 1
    m[:, :3, :3] = np.swapaxes(np.swapaxes(cam_R, 1, 2) @ flip, 1, 2)
    m[:, 3, :3] = -np.einsum("tba,tb->ta", cam_R, cam_t)
    w = Writer(project, "camera")
    w.add("matrix", m, "d")
    w.data = dict(version=1, frames=T, focal=cam["f"], width=int(Wd), height=int(H), fps=stand["fps"])
    w.save()
    plate = os.path.join(project, "plate")
    os.makedirs(plate, exist_ok=True)
    for t in range(T):
        cv2.imwrite(os.path.join(plate, "plate.%04d.jpg" % (t + 1)), cv2.imread(pictures % (t + 1)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.savez_compressed(os.path.join(project, "cut.npz"), bits=np.packbits(np.asarray(masks[:T], bool).reshape(T, -1), axis=1))
