"""What a depth network says about an animal: which leg is in front of the other, and whether a tail comes towards the camera
or goes away from it. An outline says neither.

The network's depth has no unit and is off by more than a fitted rig usually is (measured on four animals: 4 to 30 % of the
body, against 1 to 6 %). Followed blindly it makes good rigs worse. But it knows what is in front: it is right on 92 to 100 %
of the frames in which two legs, or head and hips, are clearly apart. So it is a referee: it says nothing while the rig agrees
with it, and pushes only where the rig has the wrong one in front, clearly and for several frames."""
import os
import cv2
import numpy as np


def read(frames, count, folder, log=print):
    """(T, h, w), near is large; kept next to the cut-out. None when the network is not there."""
    kept = os.path.join(folder, "depth.npy")
    if os.path.isfile(kept):
        got = np.load(kept, mmap_mode="r")
        if len(got) >= count:
            return got[:count]
    import depth
    got = depth.disparity([frames % (i + 1) for i in range(count)], log)
    try:
        np.save(kept, got.astype(np.float16))
    except OSError:
        pass
    return got


def load(frames, masks, folder, log=print):
    """What the network says about this clip, or None: a rig is made without it too."""
    import models
    if not (models.path("depth") or models.path("depth", os.path.expanduser("~")) or os.path.isfile(os.path.join(folder, "depth.npy"))):
        log("Depth Anything V2 is not here (Get IZANAGI ready downloads it): the outline alone says which way the animal faces")
        return None
    try:
        return Relief(read(frames, len(masks), folder, log), masks)
    except Exception as error:
        log("no depth for this clip (%s): the outline alone says which way the animal faces" % str(error).split("\n")[0][:120])
        return None


class Relief:
    def __init__(self, disparity, masks):
        self.d, self.T = disparity, min(len(disparity), len(masks))
        self.h, self.w = disparity.shape[1:]
        self.H, self.W = masks.shape[1:]
        near = np.ones((5, 5), np.uint8)
        self.inside = np.stack([cv2.resize(cv2.erode((np.asarray(m) > 0).astype(np.uint8), near), (self.w, self.h), interpolation=cv2.INTER_NEAREST) for m in masks[:self.T]]) > 0

    def at(self, t, uv):
        """The network's value at places of the picture, and whether they lie on the animal."""
        x = np.round((uv[:, 0] + .5) * self.w / self.W - .5).astype(int)
        y = np.round((uv[:, 1] + .5) * self.h / self.H - .5).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        x, y = x.clip(0, self.w - 1), y.clip(0, self.h - 1)
        return np.asarray(self.d[t], np.float32)[y, x], ok & self.inside[t][y, x]


def seen(uv, z, size):
    """Which points nothing else of the animal hides. z: distance from the camera."""
    c = max(3., .012 * np.hypot(*np.ptp(uv, axis=0)))
    g = np.floor((uv - uv.min(0)) / c).astype(int) + 1
    near = np.full(tuple(g.max(0) + 2), 1e9, np.float32)
    np.minimum.at(near, (g[:, 0], g[:, 1]), z)
    near = cv2.erode(near, np.ones((3, 3), np.uint8))
    return z <= near[g[:, 0], g[:, 1]] + .035 * size


CLEAR = .05  # parts of the body: less than that apart, the network does not count


def values(relief, uv, z, size, groups):
    """(T, groups) the network's value in the middle of every group of points, (T, groups) z0 / z of the same, and z0: (T,).
    uv, z: (T, n, 2) and (T, n). groups: rows of points."""
    T = min(relief.T, len(uv))
    net, now, z0 = np.full((len(uv), len(groups)), np.nan), np.full((len(uv), len(groups)), np.nan), np.median(z, 1)
    for t in range(T):
        v, ok = relief.at(t, uv[t])
        ok &= seen(uv[t], z[t], size)
        for i, g in enumerate(groups):
            a = g[ok[g]]
            if len(a) >= 12:
                net[t, i], now[t, i] = np.median(v[a]), z0[t] / np.median(z[t][a])
    return net, now, z0


def scale(net, now, base, others, far=1.):
    """What one unit of z0 / z is for the network, on this clip, and how well the two go together. base: the group everything is
    measured from (the hips). far: z0 in parts of the body."""
    x = np.concatenate([now[:, i] - now[:, base] for i in others])
    y = np.concatenate([(net[:, i] - net[:, base]) / net[:, base] for i in others])
    ok = np.isfinite(x) & np.isfinite(y) & (np.abs(x) * np.tile(np.broadcast_to(far, len(net)), len(others)) > CLEAR)
    if ok.sum() < 20:
        return None, 0.
    return float(np.median(y[ok] / x[ok])), float(np.mean(np.sign(x[ok]) == np.sign(y[ok])))


def verdict(net, z0, size, base, k, a, b, least=CLEAR):
    """(T,) how much further away group a is than group b, in parts of the body: 0 where the network is not sure or does not
    keep to it for a few frames."""
    m = -(net[:, a] - net[:, b]) / net[:, base] / k * z0 / size
    out = np.zeros(len(m))
    for t in range(len(m)):
        w = m[max(0, t - 3): t + 4]
        w = w[np.isfinite(w)]
        if np.isfinite(m[t]) and len(w) >= 4 and np.mean(np.sign(w) == np.sign(np.median(w))) > .8 and abs(np.median(w)) > least:
            out[t] = np.median(w)
    return out
