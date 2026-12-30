"""From where does the camera see the animal? ActionMesh's animal stands upright in a space of its own; the footage may
look down on it. Before anything is fitted, the outline is compared from every height, and frame by frame from the sides."""
import cv2
import numpy as np

G = 96


def view(tilt, yaw):
    """ActionMesh's space (y up, seen from +z) to the camera's axes (x right, y up, z to the viewer). Degrees; tilt: how
    far the camera looks down."""
    a, b = np.radians(tilt), np.radians(yaw)
    X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return X @ np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])


def _trunk(mask):
    """Middle and size of the outline without what is thin: a tail or a leg says little about either."""
    d = cv2.distanceTransform(cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = .45 * d.max()
    fat = cv2.distanceTransform((d <= r).astype(np.uint8), cv2.DIST_L2, 5) <= r
    ys, xs = np.nonzero(fat)
    return np.array([xs.mean(), ys.mean()]), np.sqrt(len(ys))


def _small(mask, also=None):
    """The outline on a small square: its trunk in the middle and at the same size for all. also: a picture of the same size,
    put on the square in the same way."""
    c, s = _trunk(mask)
    k = .30 * G / s
    A = np.array([[k, 0, G / 2 - k * c[0]], [0, k, G / 2 - k * c[1]]])
    out = cv2.warpAffine(mask.astype(np.uint8) * 255, A, (G, G), flags=cv2.INTER_AREA) > 100
    return out if also is None else (out, cv2.warpAffine(also, A, (G, G), flags=cv2.INTER_LINEAR))


def _drawn(p, faces, z=None):
    """The outline of the model; with z (towards the viewer) also how near it is."""
    lo, hi = p.min(0), p.max(0)
    k = 1.6 * G / (hi - lo).max()
    q = (p - lo) * [1, -1] * k + [2, 2 + k * (hi - lo)[1]]
    im = np.zeros((int(k * (hi - lo)[1]) + 5, int(k * (hi - lo)[0]) + 5), np.uint8)
    q = np.round(q * 16).astype(np.int32)
    for f in q[faces]:
        cv2.fillConvexPoly(im, f, 1, cv2.LINE_8, 4)
    im_ = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if z is None:
        return _small(im_)
    deep, near = np.zeros(im.shape, np.float32), z[faces].mean(1)
    for i in near.argsort():
        cv2.fillConvexPoly(deep, q[faces[i]], float(near[i]), cv2.LINE_8, 4)
    return _small(im_, deep)


def _agree(want, deep, got, near):
    """How well the network's depth goes with the model's, -1 to 1, where both show the animal."""
    m = cv2.erode((want & got).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 60:
        return 0.
    a, b = deep[m] - deep[m].mean(), near[m] - near[m].mean()
    return float((a * b).sum() / np.sqrt(max((a * a).sum() * (b * b).sum(), 1e-12)))


def _same(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def simpler(V, F, most=700):
    """A coarse model with the same outline: vertices gathered in cells."""
    for n in (80, 64, 52, 42, 34, 26, 22, 18, 15, 12, 10, 8):
        cell = np.floor((V - V.min(0)) / np.ptp(V, 0).max() * n).astype(int)
        _, first, own = np.unique(cell, axis=0, return_index=True, return_inverse=True)
        f = own.reshape(-1)[F]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
        f = np.unique(np.sort(f, 1), axis=0)
        if len(f) <= most:
            break
    return first, f


DEEP = .15  # what a heading gains when the depth goes with it, in shares of the outline
LOST = .5  # with less than this the depth does not know the animal in that pose
POOR = .57  # an outline that fits as little as this belongs to another side of the animal, or to a difficult one
SURE = .12  # how much better the depth has to go with a heading before it is taken instead of the one the outline gives


def solve(points, faces, masks, extra=None, known=None, relief=None, log=print):
    """As _solve; with relief (relief.Relief), what a depth network says about every frame, it is asked as well. An animal that
    comes and one that goes can have the same outline, but not the same depth. It has the word only where it clearly
    disagrees with the outline: its own noise is larger than what a good outline leaves open."""
    T, first = len(points), []
    if relief is None or relief.T < T:
        return _solve(points, faces, masks, extra, known, None, log)
    size = masks.shape[2], masks.shape[1]
    small = [_small(m, cv2.resize(np.asarray(relief.d[t], np.float32), size, interpolation=cv2.INTER_LINEAR)) for t, m in enumerate(masks)]
    more = np.zeros(T) if extra is None else extra

    def judged(tilt, yaw):
        out = []
        for t in range(T):
            x = points[t] @ view(tilt + more[t], yaw[t]).T
            got, near = _drawn(x[:, :2], faces, x[:, 2])
            out.append((_same(small[t][0], got), _agree(small[t][0], small[t][1], got, near)))
        return np.array(out)

    said = []
    a = _solve(points, faces, masks, extra, known, None, said.append)
    b = _solve(points, faces, masks, extra, known, small, first.append)
    ja, jb = judged(a[0], a[1]), judged(b[0], b[1])
    if max(ja[:, 1].mean(), jb[:, 1].mean()) < LOST or max(ja[:, 0].mean(), jb[:, 0].mean()) < POOR:  # neither fits: is it turned much further, or right round?
        for off in (-60, 60, -120, 120, 180):
            c = _solve(points @ view(0, off).T, faces, masks, extra, known, small, lambda m: None)
            c = (c[0], c[1] + off) + c[2:]
            jc = judged(c[0], c[1])
            more_, deeper = jc.mean(0) - jb.mean(0)
            if deeper > SURE and more_ > -.02 or more_ > .04 and deeper > -.1:
                b, jb, first = c, jc, ["first look: the camera looks down about %.0f degrees, the animal is turned by %.0f to %.0f degrees" % (c[0], c[1].min(), c[1].max())]
    gain = jb.mean(0) - ja.mean(0)
    if gain[1] > SURE and gain[0] > -.04:
        # The depth tells the side, not how far: of an animal seen from the side a few degrees change all of it. So no further than needed.
        turn = (b[1] - a[1] + 180) % 360 - 180
        if np.abs(turn).max() < 75:
            enough, best = .8 * jb[:, 1].mean(), None
            for part in (.2, .4, .6, .8, 1.):
                tilt, yaw = a[0] + part * (b[0] - a[0]), a[1] + part * turn
                j = judged(tilt, yaw).mean(0)
                value = j[0] + DEEP * min(j[1], enough)
                if best is None or value > best[0] + 1e-4:
                    best = value, tilt, yaw, j
            b = (best[1], best[2]) + b[2:]
            jb = np.tile(best[3], (T, 1))
        log("The depth of the picture shows the animal turned another way than its outline alone does (it goes with %.2f of it, %.2f before)" % (jb[:, 1].mean(), ja[:, 1].mean()))
        said, a = first, b
    for m in said:
        log(m)
    solve.last = dict(outline=ja.mean(0), depth=jb.mean(0))
    return a


def _solve(points, faces, masks, extra=None, known=None, deep=None, log=print):
    """points (T, n, 3): the animal in ActionMesh's space. extra (T,): how far the camera has tilted down since the first
    frame, degrees. known: degrees the camera looks down on the first frame, when it is known. deep: for every
    frame its outline and the network's depth on the small square.
    Returns tilt on the first frame, yaw (T,) in degrees, and what share of the outlines agrees before and after."""
    T = len(points)
    extra = np.zeros(T) if extra is None else extra
    want = [_small(m) for m in masks]
    some = np.unique(np.linspace(0, T - 1, min(T, 26)).astype(int))
    if deep is not None:
        def seen(t, tilt, yaw):
            x = points[t] @ view(tilt + extra[t], yaw).T
            got, near = _drawn(x[:, :2], faces, x[:, 2])
            return _same(want[t], got) + DEEP * _agree(want[t], deep[t][1], got, near)
    else:
        seen = lambda t, tilt, yaw: _same(want[t], _drawn((points[t] @ view(tilt + extra[t], yaw).T)[:, :2], faces))
    start = 5. if known is None else known
    before = np.mean([seen(t, start, 0) for t in some])
    tilts = np.arange(-10, 66, 5.) if known is None else [known]
    table = np.array([[np.mean([seen(t, a, b) for t in some]) for b in (-30, -15, 0, 15, 30)] for a in tilts])
    # the usual view is the likelier one when both fit as well
    fair = table - .0006 * np.abs(np.asarray(tilts) - start)[:, None] - .0012 * np.abs(np.array([-30, -15, 0, 15, 30]))
    a, b = np.unravel_index(fair.argmax(), fair.shape)
    if table[a, b] < table[a, 2] + .06:  # ActionMesh knows the heading better than an outline that hardly tells
        a, b = fair[:, 2].argmax(), 2
    tilt, turn = float(tilts[a]), float((-30, -15, 0, 15, 30)[b])
    if known is None:
        near = np.arange(tilt - 4, tilt + 4.1, 2)
        tilt = float(near[np.argmax([np.mean([seen(t, x, turn) for t in some]) for x in near])])
    # frame by frame: a path of headings that fits the outlines and turns calmly
    yaws = np.arange(-90, 91, 10.)
    fit = np.array([[seen(t, tilt, y) for y in yaws] for t in range(T)])
    step = np.abs(yaws[:, None] - yaws[None])
    cost, way = -fit[0] + .0012 * np.abs(yaws - turn), []
    for t in range(1, T):
        c = cost[:, None] + .006 * step
        way.append(c.argmin(0))
        cost = c.min(0) - fit[t] + .0012 * np.abs(yaws - turn)
    k = [int(cost.argmin())]
    for w in way[::-1]:
        k.append(int(w[k[-1]]))
    k = np.array(k[::-1])
    path, base = yaws[k], int(np.abs(yaws - turn).argmin())
    gain = fit[np.arange(T), k] - fit[:, base]
    # only where it is worth it: a stretch of frames on which the outline clearly sees the animal turned another way
    t = 0
    while t < T:
        e = t
        while e + 1 < T and (path[e + 1] != turn) == (path[t] != turn):
            e += 1
        # Five frames in a row that say it clearly are enough for all of the stretch: an animal that turns right round drifts away from
        # ActionMesh little by little, and on the way there it hardly shows (a tiger, 45 degrees over four seconds).
        if path[t] != turn and (e - t < 5 or np.convolve(gain[t:e + 1], np.ones(5) / 5, "valid").max() < .10):
            path[t:e + 1] = turn
        t = e + 1
    n = np.arange(-9, 10)
    g = np.exp(-.5 * (n / 3.) ** 2)
    yaw = np.convolve(np.pad(path, 9, mode="edge"), g / g.sum(), "valid")
    if np.ptp(yaw) > 0:
        off = np.nonzero(np.abs(yaw - turn) > 5)[0]
        log("ActionMesh has the heading wrong on %d frames, between %d and %d, by up to %.0f degrees: put right by the outline" % (len(off), off[0], off[-1], np.abs(yaw - turn).max()))
    after = np.mean([seen(t, tilt, yaw[t]) for t in range(T)])
    log("first look: the camera looks down about %.0f degrees, the animal is turned by %.0f to %.0f degrees; outlines agree %.2f (%.2f before)" % (tilt, yaw.min(), yaw.max(), after, before))
    return tilt, yaw, before, after


def place(points, faces, masks, f):
    """Where to put the animal in front of the camera: (T, 3), camera axes (x right, y up, z to the viewer), so that its
    trunk is where the trunk of the outline is, and as large. points (T, n, 3): in those axes already, anywhere."""
    H, W = masks.shape[1:]
    T, at = len(points), np.zeros((len(points), 3))
    want = [_trunk(m) for m in masks]
    mid = points.mean(1)
    span = np.ptp(points, axis=1).max(1)
    for t in range(T):
        x = points[t] - mid[t]
        at[t] = 0, 0, -3 * span[t]
        for _ in range(6):
            y = x + at[t]
            z = np.maximum(-y[:, 2], .3 * span[t])
            uv = np.stack([y[:, 0] / z * f + W / 2, -y[:, 1] / z * f + H / 2], 1)
            lo, hi = uv.min(0), uv.max(0)
            k = min(1., 260 / (hi - lo).max())
            im = np.zeros((int(k * (hi - lo)[1]) + 5, int(k * (hi - lo)[0]) + 5), np.uint8)
            for q in np.round(((uv - lo) * k + 2) * 16).astype(np.int32)[faces]:
                cv2.fillConvexPoly(im, q, 1, cv2.LINE_8, 4)
            c, s = _trunk(cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
            c, s = (c - 2) / k + lo, s / k
            at[t, 2] *= (s / want[t][1]) ** .8
            at[t, :2] += (want[t][0] - c) * [1, -1] * -at[t, 2] / f
    n = np.arange(-12, 13)
    g = np.exp(-.5 * (n / 4.) ** 2)
    calm = np.exp(np.convolve(np.pad(np.log(-at[:, 2]), 12, mode="edge"), g / g.sum(), "valid"))
    at[:, :2] *= (calm / -at[:, 2])[:, None]
    at[:, 2] = -calm
    return at - mid
