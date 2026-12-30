"""The rig on the picture, as a roto artist wants it: the outline on the outline, the coat on the coat, on every frame.

    python roto.py rig    --project P --folder FOLDER      before Maya: the shape of the body and the motion of the joints
    python roto.py shapes --project P --folder FOLDER      after Maya: what is left between the skin in Maya and the picture, one shape per frame

FOLDER is the one of footage.py (frames, masks.npy, clip.json). `rig` changes the project (the old files stay in P/before_roto) and only when it
covers the animal better. `shapes` reads what izanagi.texture.export wrote and leaves roto_shapes.bin, which izanagi/roto.py puts under the skin.

How: the picture is cut out again at full size, against the empty place behind the animal. The outline pulls joints, shape and, softly, every single
frame. Then the pictures of two frames are laid on each other over the skin: where the pattern of the coat does not meet, the skin has slipped, and the
joints and the shapes take that away. Whatever the joints can do, they do; only the rest becomes a shape."""
import argparse
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import warnings
from multiprocessing import get_context

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
import dlls  # noqa: F401  (before torch)
import torch
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
from doctor import Patient  # noqa: E402
from izanagi.bundle import Reader, Writer  # noqa: E402
from texture import cover, fan  # noqa: E402

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")
warnings.filterwarnings("ignore", message="All-NaN.*")
START = time.time()
say = lambda *a: print("%5.0f" % (time.time() - START), *a, flush=True)
number = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
disk = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, int(round(n))) | 1,) * 2)
blur = lambda i, s: cv2.GaussianBlur(i, (0, 0), s)
W8 = 8  # influences that count


# ------------------------------------------------------------------ the picture, at its full size

class Film:
    """The frames of the video as large as they are (1920 wide at most), and the animal cut out of them."""

    def __init__(self, folder, T):
        self.folder, self.T, self.room = folder, T, os.path.join(folder, "roto")
        os.makedirs(self.room, exist_ok=True)
        small = np.load(os.path.join(folder, "masks.npy"), mmap_mode="r")
        self.small, h, w = small, *small.shape[1:]
        self.files = self.full(w, h) or [os.path.join(folder, "frames", "f_%04d.png" % (t + 1)) for t in range(T)]
        self.h, self.w = cv2.imread(self.files[0]).shape[:2]
        self.u = self.w / 1920.
        self.masks = [self.first(t) for t in range(T)]
        self.plate = None

    def first(self, t):
        m = (np.asarray(self.small[t]) > .5 * max(1, self.small[t].max())).astype(np.uint8) * 255
        return (cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_CUBIC) > 127).astype(np.uint8)

    def full(self, w, h):
        """The original video, when it is larger than the frames that were cut out."""
        try:
            clip = json.load(open(os.path.join(self.folder, "clip.json"), encoding="utf-8"))
        except (OSError, ValueError):
            return None
        out = [os.path.join(self.room, "%04d.jpg" % t) for t in range(self.T)]
        if all(os.path.isfile(p) for p in out):
            return out
        film = cv2.VideoCapture(clip.get("video", ""))
        if not film.isOpened() or film.get(cv2.CAP_PROP_FRAME_WIDTH) < 1.2 * w:
            return None
        for _ in range(int(clip.get("first", 0))):
            film.read()
        for t in range(self.T):
            ok, im = film.read()
            if not ok:
                return None
            if im.shape[1] > 1920:
                im = cv2.resize(im, (1920, int(round(im.shape[0] * 1920. / im.shape[1]))), interpolation=cv2.INTER_AREA)
            if t in (0, self.T // 2):  # the same moment?
                there = cv2.imread(os.path.join(self.folder, "frames", "f_%04d.png" % (t + 1)))
                if there is None or np.abs(cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(float) - cv2.resize(there, (w, h))).mean() > 9:
                    return None
            cv2.imwrite(out[t], im, [cv2.IMWRITE_JPEG_QUALITY, 97])
        return out

    def picture(self, t):
        return cv2.imread(self.files[t])

    def hide(self, t):
        return cv2.dilate(self.masks[t], disk(31 * self.u))

    def empty(self):
        """The place without the animal, from the frames where it stands somewhere else. Only for a camera that stands or turns."""
        s, T, mid = .5, self.T, self.T // 2
        see, bf = cv2.SIFT_create(1500, contrastThreshold=.015), cv2.BFMatcher()

        def spots(t):
            g = cv2.resize(cv2.cvtColor(self.picture(t), cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            return see.detectAndCompute(g, cv2.resize(1 - self.hide(t), g.shape[::-1], interpolation=cv2.INTER_NEAREST) * 255)
        k0, H, off = spots(mid), [], []
        for t in range(T):
            k = spots(t)
            m = [x[0] for x in bf.knnMatch(k0[1], k[1], k=2) if len(x) == 2 and x[0].distance < .7 * x[1].distance] if k0[1] is not None and k[1] is not None and len(k[0]) > 30 else []
            if len(m) < 40:
                return say("No empty background: frame %d has nothing to hold on to. The cut-out stays as it is" % t)
            p, q = np.float64([k0[0][x.queryIdx].pt for x in m]) / s, np.float64([k[0][x.trainIdx].pt for x in m]) / s
            h, good = cv2.findHomography(p, q, cv2.RANSAC, 2.)
            good = good[:, 0] > 0
            if h is None or good.sum() < 30:
                return say("No empty background: the camera travels. The cut-out stays as it is")
            H.append(h)
            off.append(np.median(np.linalg.norm(cv2.perspectiveTransform(p[good][:, None], h)[:, 0] - q[good], axis=1)) + 3 * (good.mean() < .5))
        if np.median(off) > 1.2:
            return say("No empty background: the camera travels (%.1f px off). The cut-out stays as it is" % np.median(off))
        H, some = np.stack(H), range(0, T, max(1, T // 25))
        ref, free = [], []
        for t in some:
            back = np.linalg.inv(H[t])
            ref.append(cv2.warpPerspective(self.picture(t), back, (self.w, self.h)))
            free.append(cv2.warpPerspective(1 - self.hide(t), back, (self.w, self.h), flags=cv2.INTER_NEAREST))
        ref, free, out = np.stack(ref), np.stack(free), np.zeros((self.h, self.w, 3), np.uint8)
        never = free.sum(0) == 0
        for y in range(0, self.h, 60):
            a = ref[:, y:y + 60].astype(np.float32)
            a[free[:, y:y + 60] == 0] = np.nan
            with np.errstate(all="ignore"):
                out[y:y + 60] = np.nan_to_num(np.nanmedian(a, 0))
        self.plate = out, H, never
        cv2.imwrite(os.path.join(self.room, "empty.jpg"), out)
        say("The empty place behind it: from %d frames, %.1f%% of the picture was never free" % (len(ref), 100 * never.mean()))

    def cut(self, model):
        """The animal cut out again: what differs from the empty place, near where the model has it. model: its silhouettes, packed."""
        if self.plate is None:
            return
        place, H, never = self.plate
        flow, u = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM), self.u
        for t in range(self.T):
            im, o, w1, a = self.picture(t), self.first(t), self.masks[t], unpack(model[t], self.h, self.w)
            every = o | w1 | a
            y, x = np.nonzero(every)
            p = int(70 * u)
            box = np.s_[max(y.min() - p, 0):y.max() + p, max(x.min() - p, 0):x.max() + p]
            B = cv2.warpPerspective(place, H[t], (self.w, self.h), borderMode=cv2.BORDER_REPLICATE)[box]
            blind = cv2.warpPerspective(never.astype(np.uint8), H[t], (self.w, self.h), flags=cv2.INTER_NEAREST)[box] > 0
            im, o, w1, a, every = im[box], o[box], w1[box], a[box], every[box]
            far, f = cv2.dilate(every, disk(31 * u)) == 0, flow.calc(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.cvtColor(B, cv2.COLOR_BGR2GRAY), None)
            free = (cv2.dilate(every, disk(21 * u)) == 0).astype(np.float32)  # the ground of an AI video swims a little
            f = np.stack([blur(np.clip(f[..., i], -6, 6) * free, 18.) / np.maximum(blur(free, 18.), 1e-3) for i in (0, 1)], -1)
            yy, xx = np.mgrid[:im.shape[0], :im.shape[1]].astype(np.float32)
            B = cv2.remap(B, xx + f[..., 0], yy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            F, P = blur(im, .9).astype(np.float32), blur(B, .9).astype(np.float32)
            P += np.median((F - P)[far], 0) if far.sum() > 200 else 0
            D = np.min([np.linalg.norm(F - np.roll(P, (dy, dx), (0, 1)), axis=2) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0).astype(np.float32)
            r = np.log((blur(im, 2.) + 6.) / (blur(B, 2.) + 6.))
            dark = r.mean(2)  # a shadow is the same ground, only darker
            shadow = (dark < -.06) & (dark > -.85) & (np.linalg.norm(r - dark[..., None], axis=2) < .075)
            noise = min(np.percentile(D[far], 97), 15) if far.sum() > 200 else 13
            much = np.clip(.38 * blur(cv2.dilate(D, disk(9 * u)), 2.), max(13, noise), 44)
            core = cv2.erode(o & w1, disk(13 * u)) | (cv2.erode(a, disk(11 * u)) & (o | w1)) | (cv2.erode(a, disk(9 * u)) & (D > much).astype(np.uint8))
            m = ((D > much) & ~shadow & (cv2.dilate(a, disk(25 * u)) > 0)).astype(np.uint8)
            m = np.where(blind, w1, m).astype(np.uint8)
            m = cv2.morphologyEx(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(3 * u)) | core, cv2.MORPH_CLOSE, disk(7 * u)), cv2.MORPH_OPEN, disk(5 * u))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            m = np.isin(lab, [j for j in range(1, n) if st[j, 4] > 400 * u * u and core[lab == j].sum() > 40 * u * u]).astype(np.uint8)
            n, lab, st, _ = cv2.connectedComponentsWithStats(1 - m)
            for j in range(1, n):  # a light stripe on light ground is no hole
                if st[j, 4] < 900 * u * u and (o[lab == j].mean() > .5 or st[j, 4] < 60 * u * u):
                    m[lab == j] = 1
            # a leg that fell apart where its colour is the one of the ground
            n0, l0 = cv2.connectedComponents(m)
            n, lab = cv2.connectedComponents(((cv2.erode(a, disk(9 * u)) > 0) & (m == 0)).astype(np.uint8))
            for j in range(1, n):
                z = lab == j
                hit = np.bincount(l0[cv2.dilate(z.astype(np.uint8), disk(11 * u)) > 0], minlength=n0)
                if (hit[1:] > 8).sum() > 1:
                    m[z] = 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(9 * u))
            m &= cv2.dilate(a, disk(9 * u)) | (cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(15 * u)) & cv2.dilate(a, disk(21 * u)))
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(5 * u))
            if .8 < m.sum() / max(1, (o | w1).sum()) < 1.2:
                self.masks[t] = np.zeros((self.h, self.w), np.uint8)
                self.masks[t][box] = (blur(m.astype(np.float32), 1.) > .5).astype(np.uint8)


def unpack(bits, h, w):
    return np.unpackbits(bits)[:h * w].reshape(h, w)


def outline(m, least=30):
    """Points on the edge of a mask, the way out at each, and how sharply it bends there."""
    lines, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    P, N, C = [], [], []
    for c in lines:
        c = c[:, 0].astype(float)
        if len(c) < least:
            continue
        s = np.stack([np.convolve(np.r_[c[-4:, k], c[:, k], c[:4, k]], np.ones(9) / 9, "valid") for k in (0, 1)], 1)
        d = np.roll(s, -2, 0) - np.roll(s, 2, 0)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        n = np.stack([d[:, 1], -d[:, 0]], 1)
        q = np.round(s + n * 3).astype(int)
        if m[q[:, 1].clip(0, m.shape[0] - 1), q[:, 0].clip(0, m.shape[1] - 1)].mean() > .5:
            n = -n
        P.append(s)
        N.append(n)
        C.append(np.clip(1 - (np.roll(n, -9, 0) * np.roll(n, 9, 0)).sum(1), 0, 1))
    return [np.concatenate(x) if x else np.zeros((0,) + s) for x, s in ((P, (2,)), (N, (2,)), (C, ()))]


# ------------------------------------------------------------------ a skin that the picture can pull

def expm(w):
    a = (w * w).sum(-1, keepdim=True).add(1e-12).sqrt()[..., None]
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    o = torch.zeros_like(x)
    k = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)
    return torch.eye(3) + torch.sin(a) / a * k + (1 - torch.cos(a)) / (a * a) * (k @ k)


class Skin:
    """A mesh on every frame, seen by the camera of the shot, with soft handles all over it."""

    def __init__(self, b, film, V, F, W, handles, reach):
        self.b, self.film, self.T, self.F, self.n = b, film, b.T, F, len(V)
        self.V, self.pos, self.view, self.f = number(V), number(b.pos), number(b.view[:b.T]), b.f
        I = np.argsort(-W, 1)[:, :W8]
        w = np.take_along_axis(W, I, 1)
        self.I, self.w = torch.tensor(I), number(w / w.sum(1, keepdims=True))
        self.B, self.nodes, self.near = self.grip(V, F, W, handles, reach)
        q = self.B.tocoo()
        self.Bt = torch.sparse_coo_tensor(np.stack([q.row, q.col]), q.data.astype(np.float32), q.shape).coalesce().to_sparse_csr()
        self.Y = self.L = None

    def grip(self, V, F, W, N, reach):
        """N handles, closer together where the body is thin, and how much each moves every vertex: along the skin, not through the air."""
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        l = np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-6)
        g = coo_matrix((l, (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
        g = g.maximum(g.T)
        size = self.b.size / 263.
        thin = np.clip(np.interp(np.linalg.norm(V - self.b.pos[W.argmax(1)], axis=1) / size, [4, 20], [.45, 1.]), .45, 1.)
        d, at = np.full(len(V), np.inf), [int(V[:, 1].argmax())]
        for i in range(N - 1):
            d = np.minimum(d, np.linalg.norm(V - V[at[-1]], axis=1) / thin)
            at.append(int(d.argmax()))
        rows, cols, vals = [], [], []
        for i, a in enumerate(at):
            r = reach * size * thin[a]
            q = dijkstra(g, indices=a, limit=2.2 * r)
            k = np.flatnonzero(np.isfinite(q))
            rows.append(k)
            cols.append(np.full(len(k), i))
            vals.append(np.maximum(np.exp(-.5 * (q[k] / (.75 * r)) ** 2) - np.exp(-.5 * (2.2 / .75) ** 2), 0))
        B = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(V), N)).tocsr()
        B = (diags(1 / np.maximum(np.asarray(B.sum(1)).ravel(), .05)) @ B).tocsr()
        D = np.linalg.norm(V[at][:, None] - V[at][None], axis=2)
        w = np.where((B.T @ B).toarray() > 0, np.exp(-.5 * (D / (.56 * reach * size)) ** 2), 0)
        np.fill_diagonal(w, 0)
        return B, np.array(at), number(np.eye(N) - w / np.maximum(w.sum(1, keepdims=True), 1e-9))

    def each(self, e):
        T, N = e.shape[:2]
        return torch.sparse.mm(self.Bt, e.permute(1, 0, 2).reshape(N, -1)).reshape(self.n, T, 3).permute(1, 0, 2)

    def posed(self, R, X, V, ts, vs):
        I = self.I[vs]
        return (self.w[vs][..., None] * ((R[ts[:, None], I] @ (V[:, None] - self.pos[I])[..., None])[..., 0] + X[ts[:, None], I])).sum(1)

    def see(self, p, ts):
        q = (torch.cat([p, torch.ones(len(p), 1)], 1)[:, None] @ self.view[ts])[:, 0]
        k = self.film.w / self.b.w
        return torch.stack([self.b.w / 2 - self.f * q[:, 0] / q[:, 2], self.b.h / 2 + self.f * q[:, 1] / q[:, 2]], 1) * k, -q[:, 2]

    def stand(self, R, X, V, given=None):
        """The skin of every frame without shapes, and what a small move in the rest pose becomes there. given: the skin as Maya has it."""
        with torch.no_grad():
            self.L = torch.stack([(self.w[..., None, None] * R[t][self.I]).sum(1) for t in range(self.T)])
            every = torch.arange(self.n)
            self.Y = number(given) if given is not None else torch.stack([self.posed(R, X, V, torch.full((self.n,), t), every) for t in range(self.T)])

    def full(self, e):
        with torch.no_grad():
            return self.Y + (self.L @ self.each(e)[..., None])[..., 0]

    def draw(self, U, Z):
        """Which face is seen at every pixel; -1 for none."""
        h, w = self.film.h, self.film.w
        o, im, P = np.argsort(-Z[self.F].mean(1)), np.zeros((h, w, 3), np.uint8), np.round(U[self.F] * 16).astype(np.int32)
        i = np.arange(1, len(self.F) + 1)
        c = np.stack([i & 255, (i >> 8) & 255, i >> 16], 1).tolist()
        for j in o:
            cv2.fillConvexPoly(im, P[j], c[j], cv2.LINE_8, 4)
        return im[..., 0].astype(int) + 256 * im[..., 1].astype(int) + 65536 * im[..., 2].astype(int) - 1

    def match(self, A, reach, step=3, turn=10.):
        """The outline of the model and the one of the animal, point by point, both ways. Also how well they cover each other."""
        got, cover_, off, seen = [], [], [], []
        for t in range(self.T):
            U, Z = self.see(A[t], torch.full((self.n,), t))
            U, Z = U.numpy().astype(float), Z.numpy()
            im, m = self.draw(U, Z), self.film.masks[t]
            a = (im >= 0).astype(np.uint8)
            seen.append(np.packbits(a))
            cover_.append((a & m).sum() / max(1, (a | m).sum()))
            (P, N, _), (Q, M, C) = outline(a), outline(m)
            if not len(P) or not len(Q):
                continue
            to_model, to_film = cKDTree(np.c_[P, turn * N]), cKDTree(np.c_[Q, turn * M])
            i = np.round(P - N).astype(int)
            face = im[i[:, 1].clip(0, self.film.h - 1), i[:, 0].clip(0, self.film.w - 1)]
            for back in (False, True):
                if back:
                    k = np.arange(0, len(Q), step)
                    d, j = to_model.query(np.c_[Q[k], turn * M[k]])
                    goal, way, bend = Q[k], M[k], C[k]
                else:
                    j = np.arange(0, len(P), step)
                    d, k = to_film.query(np.c_[P[j], turn * N[j]])
                    goal, way, bend = Q[k], M[k], C[k]
                off.append(np.linalg.norm(goal - P[j], axis=1))
                ok = (d < reach * self.film.u) & (face[j] >= 0)
                j, goal, way, bend = j[ok], goal[ok], way[ok], bend[ok]
                f = self.F[face[j]]
                tri, p = U[f], P[j]
                a1, a2, a0 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], p - tri[:, 0]
                det = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
                det = np.where(np.abs(det) < 1e-6, 1e-6, det)
                x, y = (a0[:, 0] * a2[:, 1] - a0[:, 1] * a2[:, 0]) / det, (a1[:, 0] * a0[:, 1] - a1[:, 1] * a0[:, 0]) / det
                c = np.clip(np.stack([1 - x - y, x, y], 1), 0, 1)
                c /= c.sum(1, keepdims=True)
                got.append((np.full(len(f), t), f, c, goal - (p - (tri * c[..., None]).sum(1)), way, bend))
        ts, vs, c, goal, way, bend = (np.concatenate(x) for x in zip(*got))
        flat, inv = np.unique(ts[:, None] * self.n + vs, return_inverse=True)
        self.pairs = [torch.tensor(flat // self.n), torch.tensor(flat % self.n), torch.tensor(inv.reshape(vs.shape)), number(c), number(goal), number(way), number(bend), len(ts) / self.T]
        self.covers, self.seen, off = np.array(cover_), seen, np.concatenate(off)
        self.told = "covers %.1f%%, %.1f%% on the worst frame (%d); edge %.1f px off, 90%% under %.1f" % (100 * self.covers.mean(), 100 * self.covers.min(), self.covers.argmin(), np.median(off), np.percentile(off, 90))
        return self

    def edge(self, p, along):
        """How far the outline is off. p: the points of self.pairs in the picture."""
        _, _, inv, c, goal, way, bend, many = self.pairs
        r = (p[inv] * c[..., None]).sum(1) - goal
        a = (r * way).sum(1)
        s = r - a[:, None] * way
        return soft(a * a + (along + .6 * bend) * (s * s).sum(1), 3. * self.film.u).sum() / many

    # ---- the coat: the picture of one frame laid on another, over the skin
    def slips(self, A, steps, most=700000):
        """Where the pattern of frame t lies on frame s when the skin carries it there, and how far that is from the real one."""
        T, F, film = self.T, self.F, self.film
        A = A.numpy()
        jobs = [(t, t + k) for k in steps for t in range(0, T - k, 1 if k < 3 else 2 if k < 12 else 3)] + [(t + k, t) for k in steps if k >= 12 for t in range(1, T - k, 4)]
        global _WORK
        _WORK = Looks(self, A)
        cores = max(1, min(8, (os.cpu_count() or 2)))
        if os.name == "nt" or cores < 2:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(cores) as pool:
                got = list(pool.map(_WORK.pair, jobs))
        else:
            with get_context("fork").Pool(cores) as pool:
                got = pool.map(_look, jobs, chunksize=4)
        _WORK = None
        got = [(t, s, *g) for (t, s), g in zip(jobs, got) if g is not None]
        if not got:
            return None
        ts, ss = (np.concatenate([np.full(len(g[2]), g[i]) for g in got]) for i in (0, 1))
        vs, f, c = (np.concatenate([g[i] for g in got]) for i in (2, 3, 4))
        d = np.linalg.norm(f, axis=1)
        self.slid = "the coat slips by %.1f px from one frame to the next, %.1f over %d frames" % (np.median(d[np.abs(ss - ts) == min(steps)]), np.median(d[np.abs(ss - ts) == max(steps)]) if (np.abs(ss - ts) == max(steps)).any() else 0, max(steps))
        keep = np.random.default_rng(1).random(len(ts)) < min(1, most / len(ts))
        ts, ss, vs, f, c = (x[keep] for x in (ts, ss, vs, f, c))
        U = np.stack([self.see(number(A[t]), torch.full((self.n,), t))[0].numpy() for t in range(T)])
        V = self.V.numpy()
        near = cKDTree(V).query(V, 13)[1][:, 1:]
        a, b = U[ts[:, None], near[vs]] - U[ts, vs][:, None], U[ss[:, None], near[vs]] - U[ss, vs][:, None]
        Q = np.einsum("nka,nkb->nab", a, a) + .02 * np.eye(2) * (a ** 2).sum((1, 2))[:, None, None]
        M = np.einsum("nka,nkb->nab", b, a) @ np.linalg.inv(Q)  # a small way on frame t, as it looks on frame s
        ok = (np.abs(M).max((1, 2)) < 4) & (np.linalg.det(M) > .08)
        ts, ss, vs, f, c, M = (x[ok] for x in (ts, ss, vs, f, c, M))
        at, inv = np.unique(np.r_[ts * self.n + vs, ss * self.n + vs], return_inverse=True)
        self.coat = [torch.tensor(at // self.n), torch.tensor(at % self.n), number(U[at // self.n, at % self.n]), torch.tensor(inv[:len(ts)]), torch.tensor(inv[len(ts):]), number(M), number(f), number(c)]
        return self

    def slip(self, u):
        _, _, u0, i, j, M, f, c = self.coat
        d = u - u0
        r = d[j] - (M @ d[i][..., None])[..., 0] - f
        s = (r * r).sum(1)
        self.left = s.detach().sqrt().median()
        return (c * soft(s, 2. * self.film.u)).sum() / len(f) * self.T

    def shapes(self, e, its, firm, coat=0., rate=.07):
        """A shape for every frame, smooth over the skin and in time, that takes the rest away."""
        e = e.clone().requires_grad_(True)
        opt = torch.optim.Adam([e], lr=rate)
        t1, v1 = self.pairs[:2]
        y1, l1 = self.Y[t1, v1], self.L[t1, v1]
        if coat:
            t2, v2 = self.coat[:2]
            y2, l2 = self.Y[t2, v2], self.L[t2, v2]
        for i in range(its):
            opt.param_groups[0]["lr"] = rate * (.08 + .46 * (1 + np.cos(np.pi * i / its)))
            D = self.each(e)
            loss = self.edge(self.see(y1 + (l1 @ D[t1, v1][..., None])[..., 0], t1)[0], .05)
            if coat:
                loss = loss + coat * self.slip(self.see(y2 + (l2 @ D[t2, v2][..., None])[..., 0], t2)[0])
            n = torch.einsum("ab,tbc->tac", self.near, e)
            loss = loss + firm * ((n * n).sum() * .35 + (e * e).sum() * .04 + ((e[2:] - 2 * e[1:-1] + e[:-2]) ** 2).sum() * .6 + ((e[1:] - e[:-1]) ** 2).sum() * .1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return e.detach()


def soft(s, h):
    """Squares near zero, straight lines far away: one wrong point does not pull like a hundred right ones."""
    return 2 * h * h * ((1 + s / (h * h)).sqrt() - 1)


def take(g, uv):
    """A grey picture at any number of points."""
    uv = (uv - .5).astype(np.float32)
    n = len(uv)
    q = np.zeros((-(-n // 1024) * 1024, 2), np.float32)
    q[:n] = uv
    return cv2.remap(g, q.reshape(-1, 1024, 2), None, cv2.INTER_LINEAR).reshape(-1)[:n]


def _look(job):
    return _WORK.pair(job)


class Looks:
    """Every frame as the camera sees the skin there: which face at which pixel, and how far away."""

    def __init__(self, skin, A):
        self.F, self.film, self.size, self.C, self.grey = skin.F, skin.film, skin.b.size, [], []
        for t in range(skin.T):
            U, z = (x.numpy() for x in skin.see(number(A[t]), torch.full((skin.n,), t)))
            lo = np.floor(U.min(0) - 8).astype(int).clip(0)
            hi = np.ceil(U.max(0) + 8).astype(int).clip(0, [self.film.w, self.film.h])
            w, h = np.maximum(hi - lo, 8)
            tri, x, y, b = cover(U - lo - .5, self.F, w, h)
            zz, at = 1 / ((b / z[self.F[tri]]).sum(1)), y * w + x
            o = np.lexsort((zz, at))
            k = o[np.unique(at[o], return_index=True)[1]]
            D = np.full(h * w, 1e9, np.float32)
            D[at[k]] = zz[k]
            c = np.c_[A[t], np.ones(len(A[t]))] @ skin.b.view[t]
            n = np.cross(c[self.F[:, 1], :3] - c[self.F[:, 0], :3], c[self.F[:, 2], :3] - c[self.F[:, 0], :3])
            m = c[self.F, :3].mean(1)
            facing = -(n * m).sum(1) / np.maximum(np.linalg.norm(n, axis=1) * np.linalg.norm(m, axis=1), 1e-9)
            self.C.append(dict(U=U, z=z, lo=lo, w=w, h=h, tri=tri[k].astype(np.int32), at=at[k].astype(np.int32), b=b[k].astype(np.float32), D=D.reshape(h, w), facing=facing.astype(np.float32)))
            self.grey.append(cv2.cvtColor(self.film.picture(t), cv2.COLOR_BGR2GRAY))

    @staticmethod
    def even(g, m, s=14.):
        """Without the light: every place measured against its own neighbourhood."""
        w = np.maximum(blur(m, s), 1e-3)
        a = blur(g * m, s) / w
        return (g - a) / (np.sqrt(np.maximum(blur((g - a) ** 2 * m, s) / w, 0)) + 7)

    def pair(self, job):
        t, s = job
        a, b, F, u = self.C[t], self.C[s], self.F, self.film.u
        near, w, h, lo = .0115 * self.size, b["w"], b["h"], b["lo"]
        f = F[b["tri"]]
        p, z = (a["U"][f] * b["b"][..., None]).sum(1), (a["z"][f] * b["b"]).sum(1)
        q = np.floor(p - a["lo"]).astype(int)
        ok = (q > 1).all(1) & (q[:, 0] < a["w"] - 2) & (q[:, 1] < a["h"] - 2)
        there = np.zeros(len(q), np.float32)
        there[ok] = a["D"][q[ok, 1], q[ok, 0]]
        ok &= (z < there + near) & (a["facing"][b["tri"]] > .22) & (b["facing"][b["tri"]] > .22)
        if ok.sum() < 800 * u * u:
            return None
        G = self.grey[s][lo[1]:lo[1] + h, lo[0]:lo[0] + w].astype(np.float32)
        warp, m = np.zeros(h * w, np.float32), np.zeros(h * w, np.float32)
        warp[b["at"][ok]], m[b["at"][ok]] = take(self.grey[t].astype(np.float32), p[ok]), 1
        warp, m = warp.reshape(h, w), cv2.erode(m.reshape(h, w), np.ones((3, 3)))
        A, B = np.where(m > 0, self.even(warp, m), 0).astype(np.float32), np.where(cv2.dilate(m, np.ones((15, 15))) > 0, self.even(G, m), 0).astype(np.float32)
        grey = lambda i: np.clip(i * 42 + 128, 0, 255).astype(np.uint8)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        fl = dis.calc(grey(A), grey(B), None)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        back = cv2.remap(B, xx + fl[..., 0], yy + fl[..., 1], cv2.INTER_LINEAR)
        wrong = blur(np.abs(back - A) * m, 3.) / np.maximum(blur(m, 3.), 1e-3)
        rich = blur((cv2.Sobel(A, 5, 1, 0) ** 2 + cv2.Sobel(A, 5, 0, 1) ** 2) * m, 4.)
        U = b["U"] - lo
        i = np.round(U - .5).astype(int)
        on = (i > 2).all(1) & (i[:, 0] < w - 3) & (i[:, 1] < h - 3)
        i = i.clip(0, [w - 1, h - 1])
        e = wrong[i[:, 1], i[:, 0]]
        v = np.flatnonzero(on & (cv2.erode(m, np.ones((7, 7)))[i[:, 1], i[:, 0]] > 0) & (b["z"] < b["D"][i[:, 1], i[:, 0]] + near) & (e < .75) & (rich[i[:, 1], i[:, 0]] > 1.))
        if len(v) < 30:
            return None
        return v, np.stack([take(fl[..., k], U[v]) for k in (0, 1)], 1), np.clip(1.2 - e[v], 0, 1).astype(np.float32)


# ------------------------------------------------------------------ the joints and the shape

class Pose:
    """Turns of the joints, the way of the body, the shape of the body and the ground, from where the rig is now."""

    def __init__(self, b, skin):
        self.b, self.s, T, n = b, skin, b.T, len(b.names)
        self.par = np.array(b.parent)
        R = np.swapaxes(b.M[:T, :, :3, :3], 2, 3)
        self.R0, self.X0 = R, b.X[:T]
        up = lambda j: R[:, self.par[j]]
        self.turns = number(np.stack([R[:, j] if self.par[j] < 0 else np.einsum("tba,tbc->tac", up(j), R[:, j]) for j in range(n)], 1))
        self.bones = number(np.stack([b.X[:T, j] if self.par[j] < 0 else np.einsum("tba,tb->ta", up(j), b.X[:T, j] - b.X[:T, self.par[j]]) for j in range(n)], 1))
        self.w, self.d, self.c, self.g = torch.zeros(T, n, 3), torch.zeros(T, 3), torch.zeros(len(skin.nodes), 3), torch.zeros(3)
        self.e = torch.zeros(T, len(skin.nodes), 3)
        self.free, self.size = number([self.loose(q) for q in b.names])[None, :, None], b.size / 263.
        self.mid = number(self.X0[:, 0].mean(0))
        self.feet, self.soles, self.stand = [], [], torch.zeros(T, 4)
        V, W = skin.V.numpy(), np.zeros((skin.n, n))
        np.put_along_axis(W, skin.I.numpy(), skin.w.numpy(), 1)
        for line in b.legs.values() if b.kind == "quadruped" else ():
            foot = [line[-1], b.toes[line[-1]]]
            k = np.flatnonzero(W[:, foot].sum(1) > .5)
            if len(k) < 8:
                continue
            for a, z, j in b.contacts:
                if j == foot[0]:
                    self.stand[a:z + 1, len(self.feet)] = 1
            self.feet.append(foot)
            self.soles.append(torch.tensor(k[np.argsort(V[k, 1])][:60]))

    @staticmethod
    def loose(q):
        """How far, in radians, a joint may turn away from what is known already."""
        for words, much in ((("spine", "pelvis", "chest"), .06), (("tail",), .25), (("neck", "head"), .12)):
            if q.startswith(words):
                return .02 if q.endswith("_end") else much
        return .08 if "scapula" in q else .1 if q.endswith("_end") else .25 if "paw" in q or "foot" in q else .2

    def fk(self, w, d):
        E, R, X = expm(w), [], []
        for j, p in enumerate(self.par):
            if p < 0:
                R.append(E[:, j] @ self.turns[:, j])
                X.append(self.bones[:, j] + d)
            else:
                R.append(R[p] @ self.turns[:, j] @ E[:, j])
                X.append(X[p] + (R[p] @ self.bones[:, j, :, None])[..., 0])
        return torch.stack(R, 1), torch.stack(X, 1)

    def body(self, c):
        return self.s.V + torch.sparse.mm(self.s.Bt, c)

    def now(self):
        with torch.no_grad():
            R, X = self.fk(self.w, self.d)
            self.s.stand(R, X, self.body(self.c))
        return self.s.full(self.e)

    def cost(self, w, d, c, g, R, X, V, calm, firm):
        """What keeps it a zebra: joints near where they were, smooth in time, feet that stand still on the ground."""
        z = w / self.free
        out = calm * ((z * z).sum() * .25 + ((w[2:] - 2 * w[1:-1] + w[:-2]) / (self.free * .12)).pow(2).sum() * .05) / len(self.par) * 4
        k = self.size
        out = out + (d[2:] - 2 * d[1:-1] + d[:-2]).pow(2).sum() / k ** 2 + (d / (15. * k)).pow(2).sum() * .5
        n = self.s.near @ c
        out = out + firm * ((n * n).sum() * .5 + (c * c).sum() * .01) / k ** 2 + (g[1:] ** 2).sum() * .02
        T = self.s.T
        for i, sole in enumerate(self.soles):
            t = torch.arange(T).repeat_interleave(len(sole))
            v = sole.repeat(T)
            y = self.s.posed(R, X, V[v], t, v).reshape(T, -1, 3) / k
            high = y[..., 1] - (g[0] + g[1] * (y[..., 0] - self.mid[0] / k) / 100 + g[2] * (y[..., 2] - self.mid[2] / k) / 100)
            low, mean, both = -torch.logsumexp(-high * 3, 1) / 3, y.mean(1), self.stand[1:, i] * self.stand[:-1, i]
            out = out + torch.clamp(-low, min=0).pow(2).sum() * 1.2 + (self.stand[:, i] * low ** 2).sum() * 1.2 + (both * torch.log1p(((mean[1:] - mean[:-1]) ** 2).sum(1) / .6)).sum() * 2
        return out

    def outline(self, its, calm=.3, firm=.2, own=.02, rate=.004):
        """Joints, body and, softly, a shape for every frame, all from the outline."""
        s, P = self.s, [x.clone().requires_grad_(True) for x in (self.w, self.d, self.c, self.g, self.e)]
        w, d, c, g, e = P
        opt = torch.optim.Adam([dict(params=[p], lr=r) for p, r in zip(P, (rate, rate * 60, .06, .05, .05))])
        base = [q["lr"] for q in opt.param_groups]
        ts, vs = s.pairs[:2]
        for i in range(its):
            for q, r in zip(opt.param_groups, base):
                q["lr"] = r * (.1 + .45 * (1 + np.cos(np.pi * i / its)))
            R, X = self.fk(w, d)
            V = self.body(c)
            loss = s.edge(s.see(s.posed(R, X, V[vs] + s.each(e)[ts, vs], ts, vs), ts)[0], .1)
            n = torch.einsum("ab,tbc->tac", s.near, e)
            loss = loss + self.cost(w, d, c, g, R, X, V, calm, firm)
            loss = loss + own * ((n * n).sum() * .35 + (e * e).sum() * .05 + ((e[2:] - 2 * e[1:-1] + e[:-2]) ** 2).sum() * .5 + ((e[1:] - e[:-1]) ** 2).sum() * .15) / self.size ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.w, self.d, self.c, self.g, self.e = (p.detach() for p in P)

    def follow(self, A, its, h, calm=.15, firm=.2, rate=.0055, most=170000):
        """The joints take over what the shapes found: every point of the skin that the camera sees, where it is in the picture."""
        s, film = self.s, self.s.film
        L = Looks(s, A.numpy())
        ts, vs, us, cs = [], [], [], []
        for t, q in enumerate(L.C):
            i = np.round(q["U"] - q["lo"] - .5).astype(int).clip(0, [q["w"] - 1, q["h"] - 1])
            face = np.zeros(s.n)
            np.maximum.at(face, s.F.ravel(), np.repeat(q["facing"], 3))
            on = np.flatnonzero((q["z"] < q["D"][i[:, 1], i[:, 0]] + .0115 * self.b.size) & (face > .05))
            ts.append(np.full(len(on), t))
            vs.append(on)
            us.append(q["U"][on])
            cs.append(np.clip(.35 + face[on], 0, 1))
        ts, vs, us, cs = (np.concatenate(x) for x in (ts, vs, us, cs))
        keep = np.random.default_rng(0).random(len(ts)) < min(1, most / len(ts))
        ts, vs, us, cs = torch.tensor(ts[keep]), torch.tensor(vs[keep]), number(us[keep]), number(cs[keep])
        P = [x.clone().requires_grad_(True) for x in (self.w, self.d, self.c, self.g)]
        w, d, c, g = P
        opt = torch.optim.Adam([dict(params=[p], lr=r) for p, r in zip(P, (rate, rate * 60, .06, .03))])
        base = [q["lr"] for q in opt.param_groups]
        for i in range(its):
            for q, r in zip(opt.param_groups, base):
                q["lr"] = r * (.08 + .46 * (1 + np.cos(np.pi * i / its)))
            R, X = self.fk(w, d)
            V = self.body(c)
            r = ((s.see(s.posed(R, X, V[vs], ts, vs), ts)[0] - us) ** 2).sum(1)
            loss = (cs * soft(r, h * film.u)).sum() / len(ts) * s.T + self.cost(w, d, c, g, R, X, V, calm, firm)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.w, self.d, self.c, self.g = (p.detach() for p in P)
        self.e = torch.zeros_like(self.e)
        return float(r.detach().sqrt().median())


def written(project, P, B, film):
    """The new shape, motion and camera in the project. The ground goes level and to zero, and the camera with it."""
    b, s = P.b, P.s
    R, X = (x.detach().numpy().astype(float) for x in P.fk(P.w, P.d))
    g, mid, k = P.g.numpy().astype(float), P.mid.numpy().astype(float), P.size
    g = np.array([g[0] * k, g[1] / 100, g[2] / 100])
    n = np.array([-g[1], 1, -g[2]])
    n /= np.linalg.norm(n)
    v = np.cross(n, [0, 1., 0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    G, p0, q0 = np.eye(3) + K + K @ K / (1 + n[1]), np.array([mid[0], g[0], mid[2]]), np.array([mid[0], 0, mid[2]])
    R, X = G @ R, (X - p0) @ G.T + q0
    T, J = b.T, len(b.names)
    D = B @ P.c.numpy().astype(float)
    old = Reader(project, "standing")
    a = {q: np.array(old.array(q)) for q in old["arrays"]}
    for q in ("points", "open"):
        if q in a:
            a[q] = a[q].reshape(-1, 3) + D
    was = a["motion"].reshape(-1, J, 4, 4)
    M = np.zeros((T, J, 4, 4))
    M[..., :3, :3] = np.swapaxes(R, 2, 3)
    M[..., 3, :3] = X - np.einsum("tjab,jb->tja", R, b.pos)
    M[..., 3, 3] = 1
    a["motion"], poles = M, a["poles"].reshape(-1, max(1, len(old["limbs"])), 3)[:T]
    for i, l in enumerate(old["limbs"]):  # the knee's own side, and the side it had where the leg is straight
        j, k_, z = l["joints"][:3]
        far = np.linalg.norm(poles[:, i] - b.X[:T, k_], axis=1, keepdims=True)
        u = X[:, z] - X[:, j]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        flat = lambda x: x - (x * u).sum(1, keepdims=True) * u
        bend = flat(X[:, k_] - X[:, j])
        side = flat(np.einsum("tab,tb->ta", R[:, j] @ np.swapaxes(P.R0[:, j], 1, 2), poles[:, i] - b.X[:T, k_]))
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        long = np.linalg.norm(bend, axis=1, keepdims=True)
        bend, sure = bend / np.maximum(long, 1e-9), np.clip((long / P.size - 1) / 4, 0, 1)
        way = np.where((bend * side).sum(1, keepdims=True) > 0, sure * bend + (1 - sure) * side, side)
        poles[:, i] = X[:, k_] + way / np.linalg.norm(way, axis=1, keepdims=True) * far
    a["poles"] = poles

    def put(name, arrays, data, codes):
        out = Writer(project, name)
        for q, x in arrays.items():
            out.add(q, np.asarray(x).ravel(), codes[q]["code"])
        out.data = {q: x for q, x in data.items() if q != "arrays"}
        out.save()
    W = np.zeros((len(b.V), J))
    np.put_along_axis(W, b.I, b.W, 1)
    for j, q in enumerate(old.data["joints"]):
        on = W[:, j] > .3
        q["lowest"] = float(a["points"][on, 1].min()) if on.any() else q["lowest"]
    put("standing", a, old.data, old["arrays"])
    rig = Reader(project, "rig")
    a2 = {q: np.array(rig.array(q)) for q in rig["arrays"]}
    pick = a2["check_vertices"].astype(int)
    a2["check_points"] = np.stack([np.einsum("vj,vb,jbc->vc", W[pick], np.c_[a["points"][pick], np.ones(len(pick))], M[min(t, T - 1)])[:, :3] for t in rig["check_frames"]])
    put("rig", a2, rig.data, rig["arrays"])
    mesh = Reader(project, "mesh")
    a3 = {q: np.array(mesh.array(q)) for q in mesh["arrays"]}
    a3["points"] = a3["points"].reshape(-1, 3) + D
    put("mesh", a3, mesh.data, mesh["arrays"])
    cam = Reader(project, "camera")
    move = np.eye(4)
    move[:3, :3], move[3, :3] = G.T, q0 - p0 @ G.T
    large, info, w, h = film.w / b.w, dict(cam.data), b.w, b.h
    plates = sorted(glob.glob(os.path.join(project, "plate", "*.jpg")))
    if large > 1.01 and len(plates) == T:  # the picture as large as the video is: in Maya, and for the texture
        w, h = film.w, film.h
        info.update(width=w, height=h, focal=info["focal"] * large)
        for t in range(T):
            shutil.copyfile(film.files[t], plates[t])
    put("camera", dict(matrix=np.array(cam.array("matrix")).reshape(-1, 4, 4) @ move), info, cam["arrays"])
    m = dict(np.load(os.path.join(project, "match.npz")))
    turn, still = np.swapaxes(was[:T, :, :3, :3], 2, 3), []
    for j in range(J):  # from the pose the mesh was made in to the standing one
        u, _, v = np.linalg.svd(np.einsum("tba,tbc->ac", turn[:, j], m["R"][:T, j]))
        still.append(u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v)
    m["R"], m["P"] = np.einsum("tjab,jbc->tjac", R, np.stack(still)), X
    m["cam_R"] = m["cam_R"] @ G.T
    m["cam_t"] = m["cam_t"] - np.einsum("tab,b->ta", m["cam_R"], q0 - p0 @ G.T)
    np.savez(os.path.join(project, "match.npz"), **m)
    np.savez_compressed(os.path.join(project, "cut.npz"), bits=np.stack([np.packbits(cv2.resize(x * 255, (w, h), interpolation=cv2.INTER_AREA) > 127) for x in film.masks]))


KEPT = ("standing", "rig", "mesh", "camera", "match", "cut")


def mark(project):
    with open(os.path.join(project, "standing.bin"), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def rig(args):
    torch.manual_seed(0)
    before = os.path.join(args.project, "before_roto")
    note = os.path.join(before, "after.txt")
    if os.path.isfile(note) and open(note).read() == mark(args.project):  # always from the same start; what was repaired since then is a new start
        for f in os.listdir(before):
            if f != "after.txt":
                shutil.copy(os.path.join(before, f), args.project)
    b = Patient(args.project)
    if not b.shot:
        raise SystemExit("This rig is not locked to a video yet: footage.py rig first.")
    film = Film(args.folder, b.T)
    say("%d frames, %d x %d" % (b.T, film.w, film.h))
    W = np.zeros((len(b.V), len(b.names)))
    np.put_along_axis(W, b.I, b.W, 1)
    skin = Skin(b, film, b.V[b.own], b.G, W[b.own], 700, 16.)
    P = Pose(b, skin)
    skin.match(P.now(), 40)
    say("Now: " + skin.told)
    film.empty()
    for reach, its, own in ((40, 60, .05), (30, 60, .03), (22, 50, .03)):
        P.outline(its, own=own)
        skin.match(P.now(), reach)
    say("Outline: " + skin.told)
    for reach, own in ((20, .02), (12, .012)):
        film.cut(skin.seen)
        skin.match(P.now(), reach)
        if own == .02:
            start = np.mean([(lambda a, m: (a & m).sum() / max(1, (a | m).sum()))(unpack(q, film.h, film.w), m) for q, m in zip(silhouettes(skin, b), film.masks)])
        P.outline(60, own=own)
        skin.match(P.now(), reach)
        P.outline(50, own=own * .6)
    skin.match(P.now(), 26)
    say("Outline against the new cut-out: " + skin.told)
    if not args.plain:
        for steps, firm in (((1, 3), .002), ((1, 4, 10, 24), .0015), ((1, 5, 16, 36, 60), .0012)):
            steps = [k for k in steps if k < b.T - 4]
            A = skin.full(P.e)
            if skin.slips(A, steps) is None:
                say("The coat has no pattern to follow: the outline alone counts")
                break
            say("Coat: " + skin.slid)
            for reach in (24, 18):
                skin.match(skin.full(P.e), reach, 2)
                P.e = skin.shapes(P.e, 45, firm, 3.)
        skin.match(skin.full(P.e), 24)
        say("Outline and coat: " + skin.told)
    A = skin.full(P.e)
    P.follow(A, 60, 8.)
    off = P.follow(A, 70, 5.)
    skin.match(P.now(), 24)
    say("The joints alone: " + skin.told + "; the coat %.1f px" % off)
    end = skin.covers.mean()
    if end < start + .005:
        say("WARNING: that is not better than before (%.1f%%). Nothing was changed." % (100 * start))
        sys.exit(3)
    os.makedirs(before, exist_ok=True)
    for f in os.listdir(args.project):
        if f.split(".")[0] in KEPT and f.split(".")[-1] in ("json", "bin", "npz"):
            shutil.copy(os.path.join(args.project, f), before)
    near = cKDTree(b.V[b.own]).query(b.V, 4)
    w = 1 / np.maximum(near[0], 1e-3) ** 2
    w /= w.sum(1, keepdims=True)
    B = coo_matrix((w.ravel(), (np.repeat(np.arange(len(b.V)), 4), near[1].ravel())), shape=(len(b.V), len(b.own))).tocsr() @ skin.B
    written(args.project, P, B, film)
    with open(note, "w") as f:
        f.write(mark(args.project))
    np.savez_compressed(os.path.join(film.room, "cut.npz"), bits=np.stack([np.packbits(m) for m in film.masks]))
    say("ROTO: the rig covers %.1f%% of the animal, %.1f%% before. Build it in Maya now; the shapes come after that" % (100 * end, 100 * start))


def silhouettes(skin, b):
    """The outline that the rig had when it came in."""
    out = []
    for t in range(b.T):
        U, Z = skin.see(number(b.lit[t]), torch.full((skin.n,), t))
        out.append(np.packbits(skin.draw(U.numpy().astype(float), Z.numpy()) >= 0))
    return out


def shapes(args):
    torch.manual_seed(0)
    b = Patient(args.project)
    film, d = Film(args.folder, b.T), Reader(args.project, "texture_mesh")
    if d.data.get("shapes"):
        raise SystemExit("The rig in Maya has its shapes already. Build it again first, then ask for new ones.")
    kept = os.path.join(film.room, "cut.npz")
    if os.path.isfile(kept):
        film.masks = [unpack(q, film.h, film.w) for q in np.load(kept)["bits"]]
    a = lambda k: np.array(d.array(k))
    F, _ = fan(a("counts"), a("ids"), a("uv_ids"))
    rest, given = a("rest").reshape(-1, 3).astype(float), a("points").reshape(b.T, -1, 3).astype(np.float32)
    c = Reader(args.project, "clean")
    k, n = c["influences"], len(rest)
    W = np.zeros((n, len(b.names)))
    np.put_along_axis(W, np.array(c.array("weight_joints")).reshape(n, k).astype(int), np.array(c.array("weights")).reshape(n, k), 1)
    skin = Skin(b, film, rest, F, W, 900, 15.)
    R = number(np.swapaxes(b.M[:b.T, :, :3, :3], 2, 3))
    skin.stand(R, None, None, given)
    e = torch.zeros(b.T, 900, 3)
    skin.match(skin.full(e), 40, 2)
    start = skin.covers.mean()
    say("The rig in Maya: " + skin.told)
    for steps, rounds in (((1, 3, 7), ((30, .006), (24, .004), (18, .003))), ((1, 4, 12, 28), ((20, .003), (16, .0025))), ((1, 6, 16, 40, 68), ((20, .0025), (16, .0018), (12, .0013), (10, .001)))):
        steps = [q for q in steps if q < b.T - 4]
        coat = 3. if not args.plain and skin.slips(skin.full(e), steps) is not None else 0.
        if coat:
            say("Coat: " + skin.slid)
        for reach, firm in rounds:
            skin.match(skin.full(e), reach, 2)
            e = skin.shapes(e, 50, firm, coat)
    A = skin.full(e)
    skin.match(A, 24, 2)
    if skin.covers.mean() < start + .002:
        say("WARNING: the shapes do not help here (%.1f%%, %.1f%% before). None are written" % (100 * skin.covers.mean(), 100 * start))
        sys.exit(3)
    D = skin.each(e).numpy().astype(np.float32)
    D.tofile(os.path.join(args.project, "roto_shapes.bin"))
    far = np.linalg.norm(D, axis=2)
    json.dump(dict(frames=b.T, vertices=n, covers=round(float(skin.covers.mean()), 4), worst=round(float(skin.covers.min()), 4), before=round(float(start), 4), mean_cm=round(float(far.mean()), 2), most_cm=round(float(far.max()), 1)),
              open(os.path.join(args.project, "roto_shapes.json"), "w"))
    say("ROTO: " + skin.told + ". The shapes move the skin by %.1f on average, %.1f at most (the animal is %.0f long)" % (far.mean(), far.max(), b.size))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for name, fn in (("rig", rig), ("shapes", shapes)):
        p = sub.add_parser(name)
        p.set_defaults(run=fn)
        p.add_argument("--project", required=True)
        p.add_argument("--folder", required=True, help="with frames, masks.npy and clip.json")
        p.add_argument("--plain", action="store_true", help="the coat has no pattern: only the outline")
    args = ap.parse_args()
    torch.set_num_threads(max(2, min(8, os.cpu_count() or 2)))
    args.run(args)


if __name__ == "__main__":
    main()
