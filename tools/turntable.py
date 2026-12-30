"""A 360 video of the animal gives its shape and its colours, the shot gives its motion.

    python turntable.py start  360.mp4 FOLDER            cuts the animal out, picks the picture that shows it best and writes
                                                          FOLDER/for_actionmesh_360.mp4: give that to ActionMesh V2 (--picture N picks another one)
    python turntable.py body   FOLDER animated.glb       cleans the mesh of ActionMesh, keeps the locks of its fur, finds where the camera was on
                                                          every frame of the 360 video, and writes FOLDER/NAME.body.npz with its joints
    then                      footage.py rig SHOT SHOT/animated.glb --body FOLDER/NAME.body.npz
    and texture.py paints it from the 360 video, sharp and from all sides."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, diags

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
say = lambda m: print(m, flush=True)


# ---------------------------------------------------------------- the shape

def clean(V, F, points=118000, lock=.014, log=say):
    """The mesh without the hard flakes and thin blades that stand for fur, all in one skin; the locks themselves stay, up to `lock` of its length."""
    from solid import Field
    size = np.ptp(V, axis=0).max()
    g = ndimage.gaussian_filter
    h = size / 300
    f = Field(V.min(0) - 12 * h, V.max(0) + 12 * h, h)
    S = f.mesh(V, F).astype(np.float32)
    away = lambda s: ((ndimage.distance_transform_edt(~s) - ndimage.distance_transform_edt(s)) * h).astype(np.float32)
    body = g(np.maximum(S, away(away(S < -3 * h) < 3 * h)), 3.)  # the body under the fur: what is thinner than six steps is gone
    # a leg or an ear that is that thin is no lock of fur: what is large outside of the body stays
    far, n = ndimage.label((S < 0) & (body > .012 * size))
    much = ndimage.sum(np.ones_like(far), far, range(1, n + 1)) if n else np.zeros(0)
    part = np.isin(far, 1 + np.flatnonzero(much > .0012 * (S < 0).sum()))
    part = np.clip(g(ndimage.binary_dilation(part, iterations=5).astype(np.float32), 2.) * 1.6, 0, 1)
    H = size / 400
    fine = Field(V.min(0) - 12 * H, V.max(0) + 12 * H, H)
    X = fine.mesh(V, F).astype(np.float32)
    grid = [np.clip((a - b[0]) / h, 0, len(b) - 1) for a, b in zip(fine.axes, f.axes)]
    at = np.meshgrid(*grid, indexing="ij")
    under, part = (ndimage.map_coordinates(q, at, order=1, mode="nearest").astype(np.float32) for q in (g(body, 1.), part))
    del at
    top = under - lock * size - .1 * size * part  # a soft lid over the body, none over a leg
    fur = g(X, 1.25)
    T = .5 * (fur + top + np.sqrt((fur - top) ** 2 + (.003 * size) ** 2)) - .0004 * size
    lab, n = ndimage.label(T < 0)
    if n > 1:
        T[(lab > 0) & (lab != 1 + np.argmax(ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))))] = H
    step = size / 290
    for _ in range(3):
        last = Field(V.min(0) - 5 * step, V.max(0) + 5 * step, step)
        P = np.stack(np.meshgrid(*last.axes, indexing="ij"), -1)
        Y, G = last.skin(fine.at(T, P).astype(np.float32))
        if .85 < len(Y) / points < 1.15:
            break
        step *= np.sqrt(len(Y) / points)
    E = np.r_[G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]
    A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(Y),) * 2).tocsr()
    A = ((A + A.T) > 0).astype(float)
    A = diags(1 / np.asarray(A.sum(1)).ravel()) @ A
    for _ in range(2):
        Y = Y + .5 * (A @ Y - Y)
        Y = Y - .53 * (A @ Y - Y)
    a, b, c = (Y[G[:, k]] for k in range(3))
    if (np.cross(a, b) * c).sum() < 0:
        G = G[:, ::-1]
    log("cleaned: %d points, all one skin" % len(Y))
    return Y.astype(np.float32), G.astype(np.int32)


# ---------------------------------------------------------------- the camera around it

def turn(az, el, ro):
    a, e, r = np.radians([az, el, ro])
    Y = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    X = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    Z = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Z @ X @ Y


class Around:
    """The silhouette of a mesh from a camera that looks at it: p = around, above, tilted, how large in the picture, where."""

    def __init__(self, V, F, masks, focal=3.3, wide=256):
        T, H, W = masks.shape
        self.W, self.H, self.w, self.h = W, H, wide, int(round(wide * H / W))
        self.mid = (V.min(0) + V.max(0)) / 2
        self.size = np.ptp(V, axis=0).max()
        self.f = focal * W
        a, b, c = (V[F[:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        r = np.random.default_rng(0)
        t = r.choice(len(F), 45000, p=area / area.sum())
        u, v = r.random((2, len(t), 1))
        s = np.sqrt(u)
        self.X = ((1 - s) * a[t] + s * (1 - v) * b[t] + s * v * c[t] - self.mid) / self.size
        self.M = np.array([cv2.resize(m.astype(np.uint8) * 255, (self.w, self.h), interpolation=cv2.INTER_AREA) > 127 for m in masks])

    def see(self, p, X=None):
        """Pixels of the whole picture, and how far away: in sizes of the animal."""
        q = (self.X if X is None else X) @ turn(*p[:3]).T
        d = self.f / (p[3] * self.W)
        z = d - q[:, 2]
        return np.stack([self.W * (.5 + p[4]) + self.f * q[:, 0] / z, self.H * .5 + self.W * p[5] - self.f * q[:, 1] / z], 1), z

    def shape(self, p):
        x = np.floor(self.see(p)[0] * self.w / self.W).astype(int)
        ok = ((x >= 0) & (x < [self.w, self.h])).all(1)
        im = np.zeros(self.w * self.h, np.uint8)
        im[x[ok, 1] * self.w + x[ok, 0]] = 1
        return cv2.morphologyEx(im.reshape(self.h, self.w), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

    def off(self, p, t):
        s, m = self.shape(p), self.M[t]
        return 1 - (s & m).sum() / max(1, (s | m).sum())

    def frame(self, az, el, t):
        """Large and placed so that it fills the same box as the animal."""
        ys, xs = np.nonzero(self.M[t])
        box = lambda x, y: (np.percentile(x, [1, 99]), np.percentile(y, [1, 99]))
        (x0, x1), (y0, y1) = box(xs * self.W / self.w, ys * self.W / self.w)
        p = np.array([az, el, 0, .4, 0, 0], float)
        for _ in range(2):
            u = self.see(p)[0]
            (a0, a1), (b0, b1) = box(u[:, 0], u[:, 1])
            p[3] *= np.sqrt((x1 - x0) * (y1 - y0) / max((a1 - a0) * (b1 - b0), 1.))
            u = self.see(p)[0]
            (a0, a1), (b0, b1) = box(u[:, 0], u[:, 1])
            p[4] += ((x0 + x1) - (a0 + a1)) / 2 / self.W
            p[5] += ((y0 + y1) - (b0 + b1)) / 2 / self.W
        return p

    def closer(self, p, t, most=170):
        step = np.array([5, 3, 1.5, .012, .006, .006])
        r = minimize(self.off, p, args=(t,), method="Nelder-Mead", options=dict(initial_simplex=np.r_[p[None], p + np.diag(step)], maxfev=most, xatol=1e-3, fatol=1e-5))
        return r.x, r.fun


def cameras(V, F, masks, log=say):
    """The camera of every frame of a video that goes around the animal: (Around, (T, 6), how far off)."""
    T = len(masks)
    a = Around(V, F, masks)
    some = np.unique(np.linspace(0, T - 1, min(T, 33)).round().astype(int))
    turns = np.arange(0, 360, 10)
    cost = np.zeros((len(some), len(turns)))
    for i, t in enumerate(some):
        for k, az in enumerate(turns):
            cost[i, k] = min(a.off(a.frame(az, el, t), t) for el in (0, 8))
        if i % 8 == 0:
            log("looking around it %d/%d" % (i + 1, len(some)))
    # The camera goes one way around, and never jumps: a side looks like the other side in the mirror, the way it came tells which.
    best, n = None, len(turns)
    for way in (1, -1):
        total, back = cost[0].copy(), np.zeros((len(some), n), int)
        for i in range(1, len(some)):
            step = np.stack([np.roll(total, way * s) + .004 * abs(s - 1) for s in range(-1, 6)])  # -10 to 50 degrees on
            k = step.argmin(0)
            back[i], total = k - 1, step[k, np.arange(n)] + cost[i]
        if best is None or total.min() < best[0]:
            path = [int(total.argmin())]
            for i in range(len(some) - 1, 0, -1):
                path.append((path[-1] - way * back[i, path[-1]]) % n)
            best = total.min(), way, np.degrees(np.unwrap(np.radians(turns[path[::-1]])))
    _, way, line = best
    log("the camera goes %.0f degrees around it" % abs(line[-1] - line[0]))
    around = np.interp(np.arange(T), some, line)
    P, off = np.zeros((T, 6)), np.zeros(T)
    for t in range(T):
        tries = [a.closer(a.frame(around[t] + d, 2, t), t, 90) for d in (-7, 7)]
        if t:
            tries.append(a.closer(P[t - 1] + [around[t] - around[t - 1], 0, 0, 0, 0, 0], t, 90))
        P[t], off[t] = a.closer(min(tries, key=lambda r: r[1])[0], t)
        if t % 12 == 0:
            log("camera %d/%d" % (t + 1, T))
    # one frame that slipped is put back between its neighbours
    P[:, 0] = np.degrees(np.unwrap(np.radians(P[:, 0])))
    smooth = np.stack([ndimage.median_filter(P[:, k], 7, mode="nearest") for k in range(6)], 1)
    for t in np.flatnonzero(np.abs(P[:, 0] - smooth[:, 0]) > 6):
        P[t], off[t] = a.closer(smooth[t], t)
    log("the mesh covers the animal of the 360 video by %.0f%%" % (100 * (1 - np.median(off))))
    return a, P, off


def views(a, P):
    """The same as matrices, x right, y down, z ahead: (R, t, f), for points in the space of the mesh."""
    flip = np.diag([1., -1, -1])
    R = np.stack([flip @ turn(*p[:3]) for p in P])
    t = np.stack([-r @ a.mid + a.size * np.array([p[4] * a.W / a.f, p[5] * a.W / a.f, 1.]) * a.f / (p[3] * a.W) for r, p in zip(R, P)])
    return R, t, a.f


# ---------------------------------------------------------------- the picture to start from

def best_picture(frames, masks, log=say):
    """The picture that says most about its shape: the face and all four legs, none in front of another."""
    try:
        import models
        weights = models.path("animal")
    except ImportError:
        weights = None
    score = np.zeros(len(frames))
    legs = np.zeros(len(frames))
    for t, m in enumerate(masks):  # legs that stand apart: how many pieces the lowest part of it has
        ys, xs = np.nonzero(m)
        if len(ys) < 50:
            continue
        low, high = ys.max(), np.ptp(ys)
        rows = m[int(low - .16 * high):int(low - .04 * high)]
        legs[t] = np.mean([(np.diff(np.r_[0, r.astype(int), 0]) == 1).sum() for r in rows]) if len(rows) else 0
    if weights:
        import animalpose
        net, some = animalpose.load(weights), range(0, len(frames), max(1, len(frames) // 48))
        part = animalpose.PARTS.index
        for i, t in enumerate(some):
            ys, xs = np.nonzero(masks[t])
            if len(ys) < 50:
                continue
            q = animalpose.look(net, frames[t], (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1))
            paws = np.array([q[part(n)] for n in ("front_left_paw", "front_right_paw", "back_left_paw", "back_right_paw")])
            gap = min(np.linalg.norm(paws[a, :2] - paws[b, :2]) for a in range(4) for b in range(a)) / np.ptp(ys)
            face = q[[part("nose"), part("left_eye"), part("right_eye")], 2]
            score[t] = 1.2 * np.minimum(face, .8).sum() + np.minimum(paws[:, 2], .8).sum() + 8 * min(gap, .16) + .25 * min(legs[t], 4)
            if i % 12 == 0:
                log("looking for the best picture %d/%d" % (i + 1, len(some)))
    else:
        score = np.minimum(legs, 4)
    return int(np.argmax(score))


def command_start(args):
    import footage
    os.makedirs(os.path.join(args.folder, "frames"), exist_ok=True)
    video = cv2.VideoCapture(args.video)
    count = min(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 10 ** 9 if args.last is None else args.last + 1) - args.first
    step, frames, large, k = max(1, int(np.ceil(count / 120))), [], [], 0
    while True:
        ok, f = video.read()
        if not ok:
            break
        if k % step == 0 and k >= args.first and (args.last is None or k <= args.last):
            large.append(f)
            r = min(1., 1280 / max(f.shape[:2]))
            frames.append(cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else f)
        k += 1
    if len(frames) < 12:
        raise SystemExit("ERROR: This video is too short: it has to go around the animal.")
    say("%d pictures" % len(frames))
    soft = footage.cut_out(frames, args.model)
    masks = footage.tidy(frames, soft > .5) if len(frames) > 24 else soft > .5
    for t, f in enumerate(frames):
        cv2.imwrite(os.path.join(args.folder, "frames", "f_%04d.png" % (t + 1)), f)
    np.save(os.path.join(args.folder, "masks.npy"), np.asarray(masks, bool))
    t = args.picture - 1 if args.picture else best_picture(frames, masks)
    say("ActionMesh starts from picture %d" % (t + 1))
    # One picture that stands still, on flat green: what turns would come out twisted.
    f, a = large[t], cv2.resize(soft[t].astype(np.float32), large[t].shape[1::-1], interpolation=cv2.INTER_CUBIC).clip(0, 1)
    a = np.where(cv2.dilate(cv2.resize(masks[t].astype(np.uint8), f.shape[1::-1]), np.ones((5, 5), np.uint8)) > 0, a, 0).astype(np.float32)
    ys, xs = np.nonzero(a > .5)
    k = 1024 / (1.16 * max(np.ptp(xs), np.ptp(ys)))
    X = np.float32([[k, 0, 512 - k * (xs.min() + xs.max()) / 2], [0, k, 512 - k * (ys.min() + ys.max()) / 2]])
    how = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    i, a = cv2.warpAffine(f, X, (1024, 1024), flags=how), cv2.warpAffine(a, X, (1024, 1024))[..., None]
    i = (i * a + np.array([96., 190, 96]) * (1 - a)).round().astype(np.uint8)
    cv2.imwrite(os.path.join(args.folder, "start.png"), i)
    path = os.path.join(args.folder, "for_actionmesh_360.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), 24, (1024, 1024))
    plain = not out.isOpened()
    if plain:
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (1024, 1024))
    for _ in range(16):
        out.write(i)
    out.release()
    if plain and shutil.which("ffmpeg"):  # so that the web page shows a picture and not a black box
        done = path + ".h264.mp4"
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", done]).returncode == 0:
            os.replace(done, path)
    look = [cv2.resize(np.where(m[..., None], f, (f * .25).astype(np.uint8)), (240, int(240 * f.shape[0] / f.shape[1])), interpolation=cv2.INTER_AREA) for f, m in zip(frames[::max(1, len(frames) // 24)], masks[::max(1, len(frames) // 24)])]
    look += [look[0] * 0] * (-len(look) % 6)
    cv2.imwrite(os.path.join(args.folder, "check_360.jpg"), np.vstack([np.hstack(look[j:j + 6]) for j in range(0, len(look), 6)]))
    say("Give for_actionmesh_360.mp4 to ActionMesh V2.")


def command_body(args):
    import body
    import mesh
    V, F = mesh.whole(*mesh.load(args.glb))
    V, F = clean(V, F, args.points)
    masks = np.load(os.path.join(args.folder, "masks.npy")).astype(bool)
    a, P, off = cameras(V, F, masks)
    R, t, f = views(a, P)
    name = args.name or args.type
    still = os.path.join(args.folder, name + ".npz")
    np.savez(still, rest=V, faces=F, fps=24., frames=V[None])
    say("the joints:")
    new = body.read(still, args.type, motion=False)
    out = os.path.join(args.folder, name + ".body.npz")
    new.save(out)
    if len(new.V) != len(V):
        raise SystemExit("ERROR: the cleaned mesh came apart")
    np.savez(os.path.join(args.folder, "turntable.npz"), R=R, t=t, f=f, off=off, V=new.V.astype(np.float32), F=new.F.astype(np.int32))
    mesh.draw(V.astype(float), F, mesh.sides(V.astype(float)), os.path.join(args.folder, name + ".jpg"))
    say("The body: %s" % out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    c = sub.add_parser("start")
    c.add_argument("video"); c.add_argument("folder")
    c.add_argument("--model", default=os.path.join(os.path.expanduser("~"), "isnet-general-use.onnx"))
    c.add_argument("--first", type=int, default=0); c.add_argument("--last", type=int)
    c.add_argument("--picture", type=int, help="start from this picture, counted from 1")
    c.set_defaults(run=command_start)
    b = sub.add_parser("body")
    b.add_argument("folder"); b.add_argument("glb")
    b.add_argument("--type", default="quadruped"); b.add_argument("--name", default=""); b.add_argument("--points", type=int, default=118000)
    b.set_defaults(run=command_body)
    a = ap.parse_args()
    a.run(a)
