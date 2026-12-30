"""Would it stay on its feet? The centre of gravity, from the volume of every part of the body, against the ground between
the paws that stand."""
import numpy as np


def masses(V, F, I, W, pos, J, names=None):
    """Mass and middle of what each joint carries, from the volume inside the skin. names: of a furred animal, whose tail is mostly air."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    o = V.mean(0)
    vol = np.einsum("fa,fa->f", a - o, np.cross(b - o, c - o)) / 6
    # a slice of skin to its own bone: signed volumes gathered by the joint that carries the face
    own = I[np.arange(len(V)), W.argmax(1)][F]
    own = np.where(own[:, 1] == own[:, 2], own[:, 1], own[:, 0])
    m, x = np.zeros(J), np.zeros((J, 3))
    for j in range(J):
        k = own == j
        if k.sum() < 4:
            continue
        r = pos[j]
        v = np.einsum("fa,fa->f", a[k] - r, np.cross(b[k] - r, c[k] - r)) / 6
        t = v.sum()
        if t > 0:
            m[j], x[j] = t, (v[:, None] * (a[k] + b[k] + c[k] + r) / 4).sum(0) / t
    if names:
        m = m * np.array([.25 if n.startswith("tail") else 1. for n in names])
    return m / m.sum(), x


def centre(R, P, pos, m, x):
    return np.einsum("j,tja->ta", m, np.einsum("tjab,jb->tja", R, x - pos) + P)


def outside(p, feet):
    """How far a point of the ground lies outside of the polygon of the feet (n, 2); below 0: inside."""
    from scipy.spatial import ConvexHull
    if len(feet) > 2:
        h = ConvexHull(feet)
        d = (h.equations[:, :2] @ p + h.equations[:, 2]).max()
        if d <= 0:
            return d
        feet = feet[h.vertices]
    best = np.inf
    for i in range(len(feet)):
        a, b = feet[i], feet[(i + 1) % len(feet)]
        s = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        best = min(best, np.linalg.norm(p - a - s * (b - a)))
    return best


def check(R, P, pos, V, F, I, W, contacts, tips, log=print, names=None):
    """contacts: first frame, last frame, joint. tips: joint -> its toe. Returns the centre and, per frame, how far out it is."""
    m, x = masses(V, F, I, W, pos, len(pos), names)
    c = centre(R, P, pos, m, x)
    out = np.full(len(R), np.nan)
    for t in range(len(R)):
        on = sorted({j for a, b, j in contacts if a <= t <= b})
        if len(on) >= 3 or len(on) == 2 and len(tips) == 2:
            q = np.concatenate([[P[t, j], P[t, tips.get(j, j)]] for j in on])[:, [0, 2]]
            out[t] = outside(c[t, [0, 2]], q)
    ok = ~np.isnan(out)
    if ok.any():
        h = np.ptp(V[:, 1])
        log("balance: on %d frames with %s feet down, the centre of gravity is over them on %d; at worst %.1f%% of the height outside"
            % (ok.sum(), "both" if len(tips) == 2 else "three or more", (out[ok] <= 0).sum(), 100 * max(np.nanmax(out), 0) / h))
    return c, out
