"""A model whose tail is longer than the animal's: seen from the front, a tail gives its length away to nobody, and the
model's maker guesses. The footage tells, on the frames where the tail lies across the picture."""
import os

import cv2
import numpy as np

import tails


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def chain(rig):
    names = list(rig.names)
    out = [names.index("tail_01")] if "tail_01" in names else []
    while out:
        k = [j for j, p in enumerate(rig.parent) if p == out[-1]]
        if not k:
            break
        out.append(k[0])
    return out


def shorter(x, W, joints, R, P, s):
    """Points x (n, 3) of one pose with the tail s times as long. W (n, J), R (J, 3, 3), P (J, 3). Works for its joints too."""
    if not len(joints):
        return x
    p = P[joints]
    a = np.vstack([p[1:] - p[:-1], p[-1:] - p[-2:-1]])
    new = np.vstack([p[:1], p[:1] + np.cumsum(s * a[:-1], 0)])
    a = _unit(a)
    out = x * (1 - W[:, joints].sum(1, keepdims=True))
    for k, j in enumerate(joints):
        d = x - p[k]
        out += W[:, [j]] * (new[k] + d - (1 - s) * (d @ a[k])[:, None] * a[k])
    return out


def _reach(mask):
    """How far its farthest end is from the middle of the trunk, through the outline, in pixels."""
    d = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    way, _ = tails._geodesic(np.where(mask > 0, 1., 300.), np.unravel_index(d.argmax(), d.shape))
    way = np.where(mask > 0, way, 0)
    way[way > 4 * sum(mask.shape)] = 0
    at = np.unravel_index(way.argmax(), way.shape)
    return way.max(), np.array(at[::-1], float), float(d.max())


def measure(poses, faces, masks, f, log=print):
    """poses: function (frame, s) -> (n, 3) points in the camera's axes, in place, with the tail s times as long.
    Returns how long the tail of the animal is, in tails of the model, or 1 when the picture does not tell."""
    H, W = masks.shape[1:]
    T, found = len(masks), []

    def draw(x, k):
        z = np.maximum(-x[:, 2], 1e-3)
        uv = np.stack([x[:, 0] / z * f + W / 2, -x[:, 1] / z * f + H / 2], 1)
        im = np.zeros((int(H * k * 2), int(W * k * 2)), np.uint8)
        for q in np.round((uv * k + [W * k / 2, H * k / 2]) * 16).astype(np.int32)[faces]:
            cv2.fillConvexPoly(im, q, 1, cv2.LINE_8, 4)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, stat, _ = cv2.connectedComponentsWithStats(im)
        return (lab == 1 + stat[1:, 4].argmax()).astype(np.uint8) if n > 1 else im
    tries = np.arange(.4, 1.31, .15)
    for t in np.unique(np.linspace(0, T - 1, min(T, 30)).astype(int)):
        m = masks[t].astype(np.uint8)
        ys, xs = np.nonzero(m)
        if xs.min() < 3 or ys.min() < 3 or xs.max() > W - 4 or ys.max() > H - 4:
            continue
        k = min(.5, 170 / max(np.ptp(xs), np.ptp(ys)))
        small = np.zeros((int(H * k * 2), int(W * k * 2)), np.uint8)
        q = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        q = (cv2.resize(m.astype(np.float32), (q.shape[1], q.shape[0]), interpolation=cv2.INTER_AREA) > .4).astype(np.uint8)
        small[int(H * k / 2):int(H * k / 2) + q.shape[0], int(W * k / 2):int(W * k / 2) + q.shape[1]] = q
        n, lab, stat, _ = cv2.connectedComponentsWithStats(small)
        small = (lab == 1 + stat[1:, 4].argmax()).astype(np.uint8)
        want, tip, thick = _reach(small)
        got = [_reach(draw(poses(t, s), k)) for s in tries]
        bare = _reach(draw(poses(t, .02), k))[0]
        long = np.array([g[0] for g in got])
        root = got[0][1]
        # the far end must be the tail for both, in the same direction, and most of what makes the outline long
        if long[-1] < 1.6 * bare or want < 1.06 * bare or np.any(np.diff(long) < .03 * bare):
            continue
        a, b = tip - small.shape[1::-1] / np.array(2.), root - small.shape[1::-1] / np.array(2.)
        c = np.argwhere(small).mean(0)[::-1]
        a, b = _unit(tip - c), _unit(got[int(np.abs(long - want).argmin())][1] - c)
        if a @ b < .7:
            continue
        found.append((float(np.interp(want, long, tries)), min(want / bare - 1, .5), t))
    if len(found) < 3 or sum(x[1] for x in found) < .8:
        return 1.
    s, w, at = np.array(found).T
    k = s.argsort()
    c = np.cumsum(w[k]) / w.sum()
    one = float(np.interp(.5, c, s[k]))
    log("tail: on %d frames that show it, the animal's is %.2f times as long as the model's (half of them between %.2f and %.2f)" % (len(s), one, np.interp(.25, c, s[k]), np.interp(.75, c, s[k])))
    return one


def rebuild(project, rig, info, s):
    """The animation again with the tail s times as long, as a file of its own. Returns its path."""
    from izanagi.solver.__main__ import _load
    from izanagi.solver.glb import load_animated_glb
    anim, _, _, seam, _, _, _ = _load(info["source"], info.get("clip"), 0, info.get("backwards", False), 0)
    raw = load_animated_glb(info["source"], info.get("clip"), 0)
    T = raw.num_frames
    scale, offset = info["scale"], np.array(info["offset"])
    W, joints = rig.weights[seam], chain(rig)
    there, back = lambda x: (x + offset) * scale, lambda x: x / scale - offset
    eye = np.repeat(np.eye(3)[None], len(rig.pos), 0)
    rest = back(shorter(there(raw.rest.astype(float)), W, joints, eye, np.asarray(rig.pos, float), s))
    out = np.zeros((T, len(raw.rest), 3), np.float32)
    for t, x in enumerate(raw.frames(range(T)) if T < 200 else (raw.frames([t])[0] for t in range(T))):
        k = T - 1 - t if info.get("backwards", False) else t
        out[t] = back(shorter(there(x.astype(float)), W, joints, rig.R[k], rig.P[k], s))
    path = os.path.join(project, "proportions.npz")
    more = dict(uv=raw.uv) if raw.uv is not None else {}
    if raw.image:
        more.update(image=np.frombuffer(raw.image[1], np.uint8), kind=np.array(raw.image[0]))
    np.savez(path, rest=rest.astype(np.float32), faces=raw.faces, fps=raw.fps, frames=out, **more)
    return path
