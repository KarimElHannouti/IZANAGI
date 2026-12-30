"""Everything between the video and Maya.

python footage.py cut VIDEO FOLDER          cut-out, camera, and the clip to give to ActionMesh V2
python footage.py fix FOLDER --drop ...     repairs that cut-out on some frames, in seconds
python footage.py rig FOLDER ANIMATED.GLB   skeleton, weights, motion, locked to the footage
                                            (--height: real height of the animal in cm)

Then in Maya: IZANAGI window, pick animated.glb of the folder, "Build with Advanced Skeleton".
Needs numpy, scipy, opencv-python, onnxruntime and torch (CPU is enough). The cut-out network
(ISNet, 170 MB) is downloaded once."""
import argparse, json, os, shutil, subprocess, sys, urllib.request
import cv2, numpy as np
import pictures  # noqa: F401, E402  (folders with accents)
try:  # it tries one way after the other to write a film, and complains about each
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
disk = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def biggest(m):
    k, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    return (l == 1 + st[1:, 4].argmax()).astype(np.uint8) if k > 1 else m.astype(np.uint8)


class Cutter:
    def __init__(self, model):
        import onnxruntime as ort
        if not os.path.isfile(model):
            print("Downloading the cut-out network...", flush=True)
            urllib.request.urlretrieve(URL, model)
        how = ort.SessionOptions()
        how.add_session_config_entry("session.intra_op.allow_spinning", "0")  # threads that wait must not keep the processor busy
        self.s = ort.InferenceSession(model, how, providers=ort.get_available_providers())
        self.n = self.s.get_inputs()[0].name

    def __call__(self, c):
        h, w = c.shape[:2]
        S = max(h, w)
        q = np.full((S, S, 3), 110, np.uint8)
        y, x = (S - h) // 2, (S - w) // 2
        q[y:y + h, x:x + w] = c
        i = cv2.resize(q[..., ::-1], (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 - .5
        o = self.s.run(None, {self.n: i.transpose(2, 0, 1)[None]})[0][0, 0]
        o = cv2.resize((o - o.min()) / (np.ptp(o) + 1e-9), (S, S))
        return o[y:y + h, x:x + w]


def colours(f, m):
    h = cv2.calcHist([cv2.cvtColor(f, cv2.COLOR_BGR2LAB)], [0, 1, 2], m.astype(np.uint8), [8, 24, 24], [0, 256, 64, 192, 64, 192])
    return cv2.normalize(cv2.GaussianBlur(h.reshape(8, -1), (3, 3), 0), None, 1, 0, cv2.NORM_L1)


def cut_out(frames, model, backwards=False):
    """Soft cut-out of the main subject, from the frame where it is clearest: found once in the whole
    frame, then followed by its place, its colours and its size. The background check settles the rest."""
    cut, last, area, look, out = Cutter(model), None, None, None, [None] * len(frames)
    for i, t in enumerate(range(len(frames))[::-1] if backwards else range(len(frames))):
        f = frames[t]
        h, w = f.shape[:2]
        if last is None:
            last = biggest(cut(f) > .5)
            if last.sum() < 1e-4 * h * w:
                raise SystemExit("Nothing stands out in the %s frame used: choose another range." % ("last" if backwards else "first"))
            area, look = last.sum(), colours(f, last)
        ys, xs = np.where(last)
        near = cv2.dilate(last, disk(int(.10 * w) | 1))
        best = None
        for room in (.25, 1., .08):
            p = int(room * w)
            a, b, c, d = max(xs.min() - p, 0), min(xs.max() + p, w), max(ys.min() - p, 0), min(ys.max() + p, h)
            A = np.zeros((h, w), np.float32)
            A[c:d, a:b] = cut(f[c:d, a:b])
            k, l, st, _ = cv2.connectedComponentsWithStats((A > .5).astype(np.uint8))
            for j in range(1, k):
                m = l == j
                if st[j, 4] < .1 * area or not (near[m] > 0).any():
                    continue
                away = abs(np.log(st[j, 4] / area)) + 2 * cv2.compareHist(look, colours(f, m), cv2.HISTCMP_BHATTACHARYYA) + 1 - (near[m] > 0).mean()
                if best is None or away < best[0]:
                    best = away, A, m.astype(np.uint8)
            if best is not None and best[0] < .9:
                break
        if best is None:  # stay where it was, softly
            print("frame %d: the subject is hard to see" % t, flush=True)
            out[t] = near.astype(np.float32) * .45
            continue
        A, last = best[1].copy(), best[2]
        A[cv2.dilate(last, disk(7)) == 0] = 0
        out[t] = A
        area = .5 * area + .5 * last.sum()
        if i % 24 == 0:
            print("cut-out %d/%d" % (i + 1, len(frames)), flush=True)
    return np.array(out)


def windows(given, T, first=0):
    """["12:x0,y0,x1,y1", ...] to one box for every frame. Between two of them it glides, before and after them it stays."""
    at = {}
    for g in given:
        t, box = g.split(":")
        x0, y0, x1, y1 = (float(v) for v in box.split(","))
        at[int(t) - first] = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
    ks = sorted(at)
    return np.stack([np.interp(np.arange(T), ks, [at[k][c] for k in ks]) for c in range(4)], 1)


def cut_box(frames, model, boxes):
    """Soft cut-out of what fills these boxes: for a picture with somebody else in it, who stands out more."""
    cut, out, last = Cutter(model), [], None
    for t, (f, (x0, y0, x1, y1)) in enumerate(zip(frames, boxes)):
        h, w = f.shape[:2]
        px, py = .07 * (x1 - x0) + 4, .07 * (y1 - y0) + 4
        a, b, c, d = int(max(x0 - px, 0)), int(min(x1 + px, w)), int(max(y0 - py, 0)), int(min(y1 + py, h))
        if b - a < 12 or d - c < 12:
            raise SystemExit("--box: the box of frame %d is empty, or outside of the picture (%d x %d)" % (t, w, h))
        A = np.zeros((h, w), np.float32)
        A[c:d, a:b] = cut(f[c:d, a:b])
        k, l, st, mid = cv2.connectedComponentsWithStats((A > .5).astype(np.uint8))
        if k > 1:  # the largest, the one in the middle of the box, the one that goes on from the frame before
            centre = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            points = [st[j, 4] * np.exp(-2 * np.linalg.norm((mid[j] - centre) / [x1 - x0, y1 - y0])) * (1 if last is None else .3 + (last[l == j] > 0).mean()) for j in range(1, k)]
            m = (l == 1 + int(np.argmax(points))).astype(np.uint8)
            A[cv2.dilate(m, disk(7)) == 0] = 0
            last = cv2.dilate(m, disk(int(.05 * w) | 1))
        else:
            print("frame %d: nothing stands out in the box" % t, flush=True)
            A[:] = 0
        out.append(A)
        if t % 24 == 0:
            print("cut-out %d/%d" % (t + 1, len(frames)), flush=True)
    return np.array(out)


def own_colours(frames, soft):
    """A thin part can end too early in the cut-out: a tail, a snake. Where the subject's own colours, which nothing
    around it has, run on without a gap, the cut-out runs on with them."""
    T, u = len(frames), frames[0].shape[1] / 1280.
    lab = [cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1), cv2.COLOR_BGR2LAB) for f in frames]
    M = [(s > .5).astype(np.uint8) for s in soft]
    size, span = [16, 48, 48], [0, 256, 64, 192, 64, 192]
    hist = lambda t, m: cv2.calcHist([lab[t]], [0, 1, 2], m.astype(np.uint8), size, span)
    fg = sum(hist(t, cv2.erode(M[t], disk(3))) for t in range(0, T, 2))
    bg = sum(hist(t, 1 - cv2.dilate(M[t], disk(int(7 * u) | 1))) for t in range(0, T, 2))
    soften = lambda h: cv2.GaussianBlur((h / max(h.sum(), 1)).reshape(16, -1).astype(np.float32), (3, 3), 0).reshape(size)
    odds = np.log((soften(fg) + 2e-6) / (soften(bg) + 2e-6))
    paint = lambda t: odds[tuple(((lab[t][..., 0] // 16).astype(int), ((lab[t][..., 1].astype(int) - 64) * 48 // 128).clip(0, 47), ((lab[t][..., 2].astype(int) - 64) * 48 // 128).clip(0, 47)))].astype(np.float32)
    around = []
    for t in range(0, T, 4):  # a shadow or a door of the same colour next to it: then colours say nothing
        ring = (cv2.dilate(M[t], disk(int(41 * u) | 1)) > 0) & (cv2.dilate(M[t], disk(int(9 * u) | 1)) == 0)
        around.append((paint(t)[ring] > 1.6).mean() if ring.any() else 1.)
    if np.median(around) > .03:
        return soft
    out, count = [], 0
    for t in range(T):
        like = cv2.morphologyEx((cv2.GaussianBlur(paint(t), (0, 0), 1) > 1.6).astype(np.uint8), cv2.MORPH_OPEN, disk(3))
        near = cv2.dilate(M[t], disk(5))
        q, l, st, _ = cv2.connectedComponentsWithStats(((like > 0) | (near > 0)).astype(np.uint8))
        mine = np.unique(l[M[t] > 0])
        joined = np.isin(l, mine[mine > 0])
        area = max(M[t].sum(), 1)
        stray = ((like > 0) & ~joined).sum() / area
        new = cv2.morphologyEx((joined & (near == 0) & (like > 0)).astype(np.uint8), cv2.MORPH_OPEN, disk(3))
        q, l, st, _ = cv2.connectedComponentsWithStats(new)
        s, add = soft[t].copy(), 0
        for j in range(1, q):
            if st[j, 4] > max(60 * u * u, .004 * area):
                z = (cv2.dilate((l == j).astype(np.uint8), disk(5)) > 0) & ((like > 0) | (near > 0))
                s[z] = np.maximum(s[z], .55)  # the background check still takes shadows away
                add += st[j, 4]
        if stray > .3 or add > 1.2 * area:
            s, add = soft[t], 0
        out.append(s)
        count += add > 0
    if count:
        print("The cut-out follows the subject's own colours further on %d frames" % count, flush=True)
    return np.array(out)


class Background:
    """The place without the subject, rebuilt from the frames where it stands somewhere else."""

    def __init__(self, frames, soft):
        self.f, self.T = frames, len(frames)
        self.w = frames[0].shape[1]
        self.hide = [cv2.dilate((a > .4).astype(np.uint8), disk(int(self.w * .045) | 1)) for a in soft]
        s = cv2.SIFT_create(2500, contrastThreshold=.02)
        self.k = [s.detectAndCompute(cv2.cvtColor(f, 6), (1 - d) * 255) for f, d in zip(frames, self.hide)]
        self.bf, self.done = cv2.BFMatcher(), {}

    def link(self, a, b):
        """Matches and homography from frame a to frame b, or None."""
        if (a, b) not in self.done:
            r = None
            if self.k[a][1] is not None and self.k[b][1] is not None and len(self.k[a][0]) > 25 and len(self.k[b][0]) > 25:
                m = [x[0] for x in self.bf.knnMatch(self.k[a][1], self.k[b][1], k=2) if len(x) == 2 and x[0].distance < .7 * x[1].distance]
                if len(m) >= 25:
                    p = np.float64([self.k[a][0][x.queryIdx].pt for x in m])
                    q = np.float64([self.k[b][0][x.trainIdx].pt for x in m])
                    H, i = cv2.findHomography(p, q, cv2.RANSAC, 3.)
                    if H is not None and i.sum() >= 20:
                        i = i[:, 0] > 0
                        e = np.linalg.norm(cv2.perspectiveTransform(p[i][:, None], H)[:, 0] - q[i], axis=1)
                        r = H, p[i], q[i], float(np.median(e)), float(i.mean())
            self.done[a, b] = r
        return self.done[a, b]

    def around(self, t, box, views=6):
        """What is behind the subject in frame t, inside a box; NaN where it was never seen."""
        a, b, c, d = box
        S, st, seen = np.array([[1., 0, -a], [0, 1, -c], [0, 0, 1]]), [], 0
        step = max(3, self.T // 18)
        for r in sorted(range(t % step, self.T, step), key=lambda r: abs(r - t)):
            l = None if r == t else self.link(r, t)
            if l is None or l[3] > 2.5:
                continue
            w = cv2.warpPerspective(self.f[r], S @ l[0], (b - a, d - c)).astype(np.float32)
            v = cv2.warpPerspective(1 - self.hide[r], S @ l[0], (b - a, d - c), flags=cv2.INTER_NEAREST)
            w[v == 0] = np.nan
            st.append(w)
            seen = seen + v
            if seen.min() >= views:
                break
        if len(st) < 3:
            return None
        st = np.stack(st)
        st[np.cumsum(~np.isnan(st[..., 0]), 0) > views] = np.nan
        st = np.sort(st, 0)  # what was not seen goes last
        n = (~np.isnan(st[..., 0])).sum(0)
        pick = lambda i: np.take_along_axis(st, np.maximum(i, 0)[None, ..., None], 0)[0]
        return (pick((n - 1) // 2) + pick(n // 2)) / 2


def refine(frames, soft):
    """The cut-out corrected by the empty background: things behind the subject go, blurred limbs come back."""
    bg = Background(frames, soft)
    some = range(3, len(frames), max(1, len(frames) // 12))
    more = [m.sum() / max((soft[t] > .5).sum(), 1) for t, m in zip(some, _refine(bg, frames, soft, some, True))]
    grow = np.mean(np.array(more) > 1.02) < .3  # a wet floor or a hard shadow would be added all the time
    if not grow:
        print("The floor mirrors the subject: nothing is added to the cut-out", flush=True)
    return np.array(list(_refine(bg, frames, soft, range(len(frames)), grow))), bg


def differs(bg, t, box, more=False):
    """How far a box of frame t is from the empty background, or None where that was never seen."""
    a, b, c, d = box
    plate = bg.around(t, box)
    if plate is None:
        return None
    g = cv2.GaussianBlur(bg.f[t][c:d, a:b], (0, 0), 1.2).astype(np.float32)
    seen, P = ~np.isnan(plate[..., 0]), cv2.GaussianBlur(np.nan_to_num(plate).astype(np.float32), (0, 0), 1.2)
    clear = seen & (bg.hide[t][c:d, a:b] == 0)
    if clear.sum() > 200:
        P += np.median(g[clear] - P[clear], 0)
    D = np.min([np.linalg.norm(g - np.roll(P, (y, x), (0, 1)), axis=2) for y in (-1, 0, 1) for x in (-1, 0, 1)], 0)
    D[~seen] = 0
    if not more:
        return D
    # a shadow is the same background, only darker
    k = (g * P).sum(2) / np.maximum((P * P).sum(2), 1)
    dark = (k < 1) & (np.linalg.norm(g - k[..., None] * P, axis=2) < 9)
    e = cv2.cvtColor(P.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    busy = cv2.GaussianBlur(np.hypot(cv2.Sobel(e, 5, 1, 0), cv2.Sobel(e, 5, 0, 1)) / 8, (0, 0), 3)
    return D - busy, dark


def doubts(M, bg):
    """What differs from the empty background and hangs on to the body, but is not in the cut-out: hands and
    feet smeared by speed, also reflections. The outline is not to be trusted next to it."""
    out, h, w = np.zeros_like(M), *M[0].shape
    u = max(h, w) / 1280
    K = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(int(r * u), 1) + 1,) * 2)
    for t in range(len(M)):
        y, x = np.where(M[t])
        if not len(y):
            continue
        p = int(.25 * max(np.ptp(x), np.ptp(y)))
        box = max(x.min() - p, 0), min(x.max() + p, w), max(y.min() - p, 0), min(y.max() + p, h)
        got = differs(bg, t, box, True)
        if got is None:
            continue
        (D, dark), a, c = got, box[0], box[2]
        m = M[t][c:box[3], a:box[1]].astype(np.uint8)
        extra = ((D > 7) & ~dark & (cv2.dilate(m, K(2)) == 0)).astype(np.uint8)
        extra = cv2.morphologyEx(cv2.morphologyEx(extra, cv2.MORPH_OPEN, K(2)), cv2.MORPH_CLOSE, K(3))
        q, l, st, mid = cv2.connectedComponentsWithStats(extra)
        touch = np.unique(l[(cv2.dilate(m, K(7)) > 0) & (l > 0)])
        full = m.sum()
        for j in touch:  # a hand or a foot is one full shape; what a wet floor mirrors is large or ragged, or below the feet
            if 90 * u * u < st[j, 4] < .05 * full and mid[j, 1] < y.max() - c - .01 * max(np.ptp(x), np.ptp(y)):
                b = (l == j).astype(np.uint8)
                hull = cv2.contourArea(cv2.convexHull(np.vstack(cv2.findContours(b, 0, 2)[0])))
                if st[j, 4] > .72 * hull:
                    out[t, c:box[3], a:box[1]] |= b > 0
    return out


def through_time(frames, M, bg, reach=9):
    """A part that is in the cut-out before and after, but not on a few frames in between, comes back there: it is
    carried by the motion of the picture from both sides, and kept where both agree."""
    T, u = len(M), frames[0].shape[1] / 1280.
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    h, w = gray[0].shape
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1).astype(np.float32)

    def side(step):
        """For every frame, how many frames ago (at most `reach`) each point was in the cut-out."""
        order = range(T) if step > 0 else range(T - 1, -1, -1)
        old, out = None, [None] * T
        for t in order:
            now = np.where(M[t], 0, 99).astype(np.float32)
            if old is not None:
                s = t - step
                f = flow.calc(gray[t], gray[s], None)  # where every point of this frame was on the one before
                at = grid + f
                came = cv2.remap(old, at[..., 0], at[..., 1], cv2.INTER_NEAREST, borderValue=99) + 1
                same = np.abs(cv2.GaussianBlur(gray[t], (0, 0), 1.5).astype(np.float32) - cv2.remap(cv2.GaussianBlur(gray[s], (0, 0), 1.5), at[..., 0], at[..., 1], cv2.INTER_LINEAR).astype(np.float32)) < 22
                now = np.minimum(now, np.where(same & (came <= reach), came, 99))
            out[t] = old = now
        return out
    before, after = side(1), side(-1)
    out, count = M.copy(), 0
    for t in range(T):
        if not M[t].any():
            continue
        b, a = (before[t] <= reach).astype(np.uint8), (after[t] <= reach).astype(np.uint8)
        k = disk(max(3, int(9 * u) | 1))
        add = ((b & cv2.dilate(a, k)) | (a & cv2.dilate(b, k))) & ~M[t]
        add = cv2.morphologyEx(add, cv2.MORPH_OPEN, disk(max(3, int(7 * u) | 1)))
        q, l, st, _ = cv2.connectedComponentsWithStats(add)
        new = np.zeros((h, w), np.uint8)
        big = [j for j in range(1, q) if st[j, 4] > max(120 * u * u, .003 * M[t].sum())]
        if not big:
            continue
        y, x = np.where(np.isin(l, big))
        p = int(40 * u)
        box = max(x.min() - p, 0), min(x.max() + p, w), max(y.min() - p, 0), min(y.max() + p, h)
        D = differs(bg, t, box)
        if D is None:
            continue
        for j in big:  # floor and wall dragged along by the subject are not a part of it
            if (D[(l == j)[box[2]:box[3], box[0]:box[1]]] > 15).mean() > .35:
                new[l == j] = 1
        if not new.any():
            continue
        whole = cv2.morphologyEx(M[t].astype(np.uint8) | new, cv2.MORPH_CLOSE, disk(max(3, int(13 * u) | 1)))
        m = M[t] | (whole > 0) & (cv2.dilate(new, disk(max(3, int(9 * u) | 1))) > 0)  # joined on, nothing else filled
        m = biggest(m).astype(bool)
        if m.sum() > M[t].sum() * 1.004:
            out[t], count = m | M[t], count + 1
    if count:
        print("Parts missing for a few frames came back on %d frames" % count, flush=True)
    return out


def _refine(bg, frames, soft, which, grow):
    h, w = frames[0].shape[:2]
    u = w / 1280.
    odd = lambda k: max(3, int(round(k * u)) | 1)
    for t in which:
        f, A = frames[t], soft[t]
        ys, xs = np.where(A > .3)
        p = int(70 * u)
        box = max(xs.min() - p, 0), min(xs.max() + p, w), max(ys.min() - p, 0), min(ys.max() + p, h)
        a, b, c, d = box
        plate, g, s = bg.around(t, box), f[c:d, a:b], A[c:d, a:b]
        m = first = (s > .5).astype(np.uint8)
        if plate is not None:
            seen = ~np.isnan(plate[..., 0])
            P = np.nan_to_num(plate).astype(np.float32)
            clear = seen & (cv2.dilate((s > .3).astype(np.uint8), disk(odd(35))) == 0)
            shift = np.float32([np.median(g[..., k][clear].astype(float) - P[..., k][clear]) if clear.sum() > 200 else 0 for k in range(3)])
            F, P = cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32), cv2.GaussianBlur(P, (0, 0), 1.2) + shift
            D = np.full(s.shape, 1e9, np.float32)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    D = np.minimum(D, np.linalg.norm(F - np.roll(P, (dy, dx), (0, 1)), axis=2))
            # Leaves and edges never match exactly: where the picture has the background's own pattern, a
            # difference counts for less. A coat that only has its colours does not have its pattern.
            x, y = (cv2.GaussianBlur(cv2.cvtColor(np.clip(i, 0, 255).astype(np.uint8), 6), (0, 0), 1.2).astype(np.float32) for i in (g, P))
            soften = lambda i: cv2.GaussianBlur(i, (0, 0), 6 * max(u, .5))
            mx, my = soften(x), soften(y)
            sx, sy = np.sqrt(np.maximum(soften(x * x) - mx * mx, 0)), np.sqrt(np.maximum(soften(y * y) - my * my, 0))
            alike = (soften(x * y) - mx * my) / np.maximum(sx * sy, 4.)
            pattern = sy > 3.
            alike[~seen] = 0
            D *= 1 - .7 * np.clip((alike - .4) / .3, 0, 1) * pattern
            D[~seen] = 15
            middle, noise = np.percentile(D[clear], (50, 90)) if clear.sum() > 200 else (99., 99.)
            noise = min(noise, 8.)
        if plate is not None and middle < 7:  # else the background is too blurred to judge by
            r = (F + 4) / (P + 4)
            k = r.mean(2)
            shadow = (k < 1) & (k > .45) & (np.abs(r - k[..., None]).max(2) < .07)
            # network and difference together, settled by the colours
            close = cv2.dilate((s > .3).astype(np.uint8), disk(odd(11))) > 0
            new = cv2.morphologyEx(((D > max(16, 3 * noise)) & ~shadow & close).astype(np.uint8), cv2.MORPH_OPEN, disk(3)) * grow
            same = cv2.morphologyEx((cv2.medianBlur(np.clip(D * 2, 0, 255).astype(np.uint8), 5) < 2 * max(7, 1.5 * noise)).astype(np.uint8), cv2.MORPH_OPEN, disk(odd(9)))
            q, l, st, _ = cv2.connectedComponentsWithStats(same)
            gone = np.zeros(s.shape, bool)
            for j in range(1, q):  # a piece of the background inside the cut-out
                z = l == j
                inside = z & (s > .5)
                if inside.sum() > 220 * u * u and np.median(D[inside]) < max(4.5, 1.2 * noise) and (np.median(D[inside]) < 3 or not np.median(pattern[inside]) or np.median(alike[inside]) > .4) and (inside & (cv2.erode(m, disk(odd(5))) == 0)).any():
                    gone |= cv2.dilate(z.astype(np.uint8), disk(odd(7))) > 0
            core = cv2.erode(cv2.morphologyEx(((s > .5) & ~gone).astype(np.uint8), cv2.MORPH_OPEN, disk(odd(25))), disk(odd(9)))
            G = np.full(s.shape, cv2.GC_BGD, np.uint8)
            zone = cv2.dilate(((s > .3) | (new > 0)).astype(np.uint8), disk(odd(9))) > 0
            G[zone] = cv2.GC_PR_BGD
            G[(s > .5) | (new > 0)] = cv2.GC_PR_FGD
            G[(D < 4) & (core == 0) & (s < .9)] = cv2.GC_BGD
            G[shadow & (s < .6) & (D > 4)] = cv2.GC_BGD
            G[((s > .9) & (D > 22) & ~shadow) | (core > 0) | ((s > .92) & (D > 7) & (alike < .35))] = cv2.GC_FGD
            G[gone] = cv2.GC_BGD
            if (G == cv2.GC_FGD).sum() > 50:
                cv2.grabCut(g, G, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
                m = ((G == 1) | (G == 3)).astype(np.uint8)
            pale = cv2.morphologyEx(((D < 6) & (m > 0) & (cv2.cvtColor(np.clip(P, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)[..., 0] > 135)).astype(np.uint8), cv2.MORPH_OPEN, disk(3))
            m[pale > 0] = 0
            m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(odd(5))), cv2.MORPH_CLOSE, disk(odd(5)))
            # A shoe or a head cut off where something in between has the background's colour comes back with it.
            q, l, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
            if q > 2:
                main = 1 + int(st[1:, 4].argmax())
                body = (l == main).astype(np.uint8)
                for j in np.argsort(-st[1:, 4]) + 1:
                    z = l == j
                    if j == main or st[j, 4] < .003 * st[main, 4] or np.median(D[z]) < max(11, 1.5 * noise):
                        continue
                    far = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)[z].min()
                    if far < 45 * u:
                        both = cv2.morphologyEx(cv2.copyMakeBorder(body | z, 60, 60, 60, 60, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, disk(int(1.3 * far) + 3 | 1))[60:-60, 60:-60]
                        body |= (z | ((both > 0) & (first > 0))).astype(np.uint8)
                m = body
            m = biggest(m)
            # a tail or a leg that motion blur cut off: clearly not background, and close
            x = cv2.morphologyEx(cv2.morphologyEx(((D > max(12, 2.5 * noise)) & ~shadow & (cv2.dilate(m, disk(5)) == 0)).astype(np.uint8), cv2.MORPH_CLOSE, disk(odd(9))), cv2.MORPH_OPEN, disk(odd(5)))
            q, l, st, _ = cv2.connectedComponentsWithStats(x)
            for j in range(1, q if grow else 1):
                z = l == j
                if st[j, 4] < 110 * u * u or np.median(D[z]) < max(20, 4 * noise) or s[z].mean() < .04:
                    continue
                dist, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                e = np.where(z, dist, 1e9)
                at = np.unravel_index(e.argmin(), e.shape)
                if e[at] > 40 * u:
                    continue
                to = np.argwhere((m > 0) & (lab == lab[at]))[0]
                wide = int(np.clip(2 * cv2.distanceTransform(z.astype(np.uint8), cv2.DIST_L2, 5).max(), 4, 18 * u))
                m[z] = 1
                cv2.line(m, (int(at[1]), int(at[0])), (int(to[1]), int(to[0])), 1, wide)
            q, l, st, _ = cv2.connectedComponentsWithStats(1 - m)
            for j in range(1, q):
                if st[j, 4] < 40 * u * u or np.median(D[l == j]) > max(9, 2 * noise):
                    m[l == j] = 1
            if not grow:
                m &= cv2.dilate(first, disk(3))
            lost = (first > 0) & (m == 0)
            if m.sum() > 1.6 * first.sum() or lost.sum() > .3 * first.sum() and np.median(D[lost]) > 11:
                m = first  # it may take away what is plainly background, not overrule the network
        m = (cv2.GaussianBlur(biggest(m).astype(np.float32), (0, 0), 1.3) > .5)
        M = np.zeros((h, w), bool)
        M[c:d, a:b] = m
        if len(which) == len(frames) and t % 24 == 0:
            print("background check %d/%d" % (t + 1, len(frames)), flush=True)
        yield M


def usual(M, reach=5):
    """For every frame, the share of its neighbours that also have the subject there, once laid over it."""
    T, (h, w) = len(M), M[0].shape
    small = [cv2.resize(m.astype(np.float32), (w // 4, h // 4), interpolation=cv2.INTER_AREA) for m in M]
    pad = [cv2.copyMakeBorder(s, 24, 24, 24, 24, cv2.BORDER_CONSTANT) for s in small]
    for t in range(T):
        votes, n = np.zeros((h // 4, w // 4), np.float32), 0
        long = max(np.ptp(np.where(small[t] > .5)[0]), np.ptp(np.where(small[t] > .5)[1]))
        for k in range(max(0, t - reach), min(T, t + reach + 1)):
            if k != t:
                at = cv2.minMaxLoc(cv2.matchTemplate(pad[t], small[k], cv2.TM_CCORR))[3]
                moved = cv2.warpAffine(small[k], np.float32([[1, 0, at[0] - 24], [0, 1, at[1] - 24]]), (w // 4, h // 4)) > .5
                votes += cv2.dilate(moved.astype(np.uint8), disk(int(2 * (.015 + .01 * abs(k - t)) * long) | 1))
                n += 1
        yield cv2.resize(votes / max(n, 1), (w, h))


def tidy(frames, M):
    """A pot or a plant behind that clings to the outline for a few frames goes: the outline is suddenly
    larger there, and the extra part has other colours than the subject or is new. Pinholes are filled."""
    from scipy.ndimage import gaussian_filter
    lab = [cv2.cvtColor(cv2.GaussianBlur(f, (0, 0), 1), cv2.COLOR_BGR2LAB) for f in frames]
    count = lambda t, m: cv2.calcHist([lab[t]], [0, 1, 2], m.astype(np.uint8), [16, 64, 64], [0, 256, 0, 256, 0, 256])
    inside = [count(t, m) / m.sum() for t, m in enumerate(M)]
    often = np.median(inside, 0) + 1e-3 * np.mean(inside, 0)  # colours it has in most frames
    out = sum(count(t, ~cv2.dilate(M[t].astype(np.uint8), disk(9)).astype(bool)) for t in range(0, len(M), 5))
    fg, bg = gaussian_filter(often, (.6, 1, 1)), gaussian_filter(out / out.sum(), (.6, 1, 1))
    odds = np.log((bg + 1e-7) / (fg + 1e-7))
    done, area = [], np.array([m.sum() for m in M], float)
    for t, (m, votes) in enumerate(zip(M, usual(M))):
        around = np.r_[area[max(0, t - 8):t], area[t + 1:t + 9]]
        grown = area[t] > 1.05 * np.percentile(around, 65)
        i = lab[t].astype(int)
        r = cv2.GaussianBlur(odds[i[..., 0] // 16, i[..., 1] // 4, i[..., 2] // 4].astype(np.float32), (0, 0), 3)
        new = m
        if grown:
            odd = cv2.morphologyEx(((r > -.3) & m).astype(np.uint8), cv2.MORPH_OPEN, disk(5)) > 0
            q, l, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(((m & (votes < .6)) | odd).astype(np.uint8), cv2.MORPH_OPEN, disk(3)))
            for j in range(1, q):
                z = l == j
                if st[j, 4] > .015 * m.sum() and (votes[z] < .6).mean() > .4 and r[z].mean() > -1.2:
                    new = new & ~(cv2.dilate(z.astype(np.uint8), disk(5)) > 0)
            new = biggest(cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, disk(5))) > 0
            if new.sum() < .5 * m.sum():
                new = m
        new = new.copy()
        q, l, st, _ = cv2.connectedComponentsWithStats((~new).astype(np.uint8))
        for j in range(1, q):
            if st[j, 4] < .004 * new.sum():
                new[l == j] = True
        done.append(new)
    return np.array(done)


def camera(bg, shape):
    """Focal length and rotations of a camera that turns in place. Returns None if it travels."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    H_, W_ = shape
    T, ob = bg.T, []
    for a in range(T):
        for s in (1, 4, 12, 30, 60, 100):
            if a + s < T:
                l = bg.link(a, a + s)
                if l and l[4] > .35:
                    j = np.linspace(0, len(l[1]) - 1, min(40, len(l[1]))).astype(int)
                    ob += [(a, a + s, *l[1][k], *l[2][k]) for k in j]
    O = np.array(ob)
    if len(O) < 10 * T or any(bg.link(t, t + 1) is None for t in range(T - 1)):
        return None
    A, B = O[:, 0].astype(int), O[:, 1].astype(int)
    if np.median(np.linalg.norm(O[:, 2:4] - O[:, 4:], axis=1)) < .15:  # locked off
        print("camera: locked off")
        return dict(f=1.05 * W_, R=np.repeat(np.eye(3)[None], T, 0), t=np.zeros((T, 3)), off=0.)

    def rot(r):
        th = np.linalg.norm(r, axis=1)[:, None, None] + 1e-12
        k = r[:, :, None] / th
        z = 0 * k[:, 0, 0]
        S = np.stack([np.stack([z, -k[:, 2, 0], k[:, 1, 0]], 1), np.stack([k[:, 2, 0], z, -k[:, 0, 0]], 1), np.stack([-k[:, 1, 0], k[:, 0, 0], z], 1)], 1)
        return np.eye(3) + np.sin(th) * S + (1 - np.cos(th)) * (S @ S)

    def off(x):
        f, R = np.exp(x[0]), rot(x[1:].reshape(-1, 3))
        u = np.c_[(O[:, 2] - W_ / 2) / f, (O[:, 3] - H_ / 2) / f, np.ones(len(O))]
        v = np.einsum("nab,nb->na", R[B], np.einsum("nab,na->nb", R[A], u))
        return np.c_[v[:, 0] / v[:, 2] * f + W_ / 2 - O[:, 4], v[:, 1] / v[:, 2] * f + H_ / 2 - O[:, 5]]

    def res(x):
        r = x[1:].reshape(-1, 3)
        return np.r_[off(x).ravel(), ((r[2:] - 2 * r[1:-1] + r[:-2]) * 300).ravel(), r[0] * 1e3, (x[0] - np.log(1.05 * W_)) * 2]
    best = None
    for f0 in (.7 * W_, 1.4 * W_):
        K, R = np.array([[f0, 0, W_ / 2], [0, f0, H_ / 2], [0, 0, 1.]]), [np.eye(3)]
        for t in range(1, T):
            U, _, V = np.linalg.svd(np.linalg.inv(K) @ bg.link(t - 1, t)[0] @ K)
            r = U @ V
            R.append(r * np.sign(np.linalg.det(r)) @ R[-1])
        x0 = np.r_[np.log(f0), np.concatenate([cv2.Rodrigues(r)[0][:, 0] for r in R])]
        n, k = 2 * len(O), np.arange(len(O))
        S = lil_matrix((n + 3 * (T - 2) + 4, len(x0)), dtype=int)
        S[:n, 0] = 1; S[-1, 0] = 1
        for c in range(3):
            for e in (0, 1):
                S[2 * k + e, 1 + 3 * A + c] = 1; S[2 * k + e, 1 + 3 * B + c] = 1
            for d in range(3):
                S[n + 3 * np.arange(T - 2) + c, 1 + 3 * (np.arange(T - 2) + d) + c] = 1
            S[-4 + c, 1 + c] = 1
        z = least_squares(res, x0, jac_sparsity=S, loss="soft_l1", max_nfev=50, x_scale="jac")
        best = z if best is None or z.cost < best.cost else best
    e = np.median(np.linalg.norm(off(best.x), axis=1))
    print("camera: focal %.0f px, matches %.2f px off" % (np.exp(best.x[0]), e))
    if e > 1.5 * W_ / 1280:
        return None
    return dict(f=np.exp(best.x[0]), R=rot(best.x[1:].reshape(-1, 3)), t=np.zeros((T, 3)), off=float(e))


def still(small, M):
    """A plain studio backdrop has nothing to follow, but its light falls off towards the edges: where that stays in place
    on every frame, the camera does too. The shift and zoom that would explain each frame, from the slopes of the light."""
    q = 8
    I = np.stack([cv2.GaussianBlur(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 3) for f in small])
    h, w = I.shape[1:]
    k = np.ones((3, 3), np.uint8)
    out = np.stack([cv2.dilate(cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST), k, iterations=max(3, w // 20)) == 0 for m in M])
    if out.mean() < .3:
        return None
    seen = np.where(out, I, np.nan)
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        base = np.nanmedian(seen, 0)
    known = np.isfinite(base)
    base = np.where(known, base, 0)
    gy, gx = np.gradient(base)
    inner = cv2.erode(known.astype(np.uint8), k, iterations=2) > 0
    inner[:2], inner[-2:], inner[:, :2], inner[:, -2:] = False, False, False, False
    y, x = np.mgrid[:h, :w].astype(np.float32)
    x, y, moved, worst = (x - w / 2) / w, (y - h / 2) / w, [], []
    for f, o in zip(I, out):
        on = o & inner
        A = np.stack([gx[on], gy[on], (gx * x + gy * y)[on] * w, np.ones(on.sum())], 1)
        d = (f - base)[on]
        for _ in range(3):  # shadows and reflections lose their say
            r = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
            keep = np.abs(r) < 2.5 * np.median(np.abs(r)) + .3
            A, d = A[keep], d[keep]
        if len(d) < .1 * h * w:
            return None
        N = A.T @ A / len(d)
        if np.linalg.eigvalsh(N[:2, :2])[0] < 2e-4:  # no slope at all in one direction: no telling
            return None
        z = np.linalg.solve(N, A.T @ d / len(d))
        moved.append([np.hypot(z[0], z[1]) / w, abs(z[2]) / 2])
        worst.append(np.abs(d - A @ z).mean())
    moved = np.percentile(moved, 90, 0)
    print("camera: plain background, moves %.2f%% of the picture, %.2f%% closer or farther" % (100 * moved[0], 100 * moved[1]))
    if moved[0] > .006 or moved[1] > .006 or np.median(worst) > 2:
        return None
    H_, W_ = small[0].shape[:2]
    print("camera: locked off")
    return dict(f=1.05 * W_, R=np.repeat(np.eye(3)[None], len(small), 0), t=np.zeros((len(small), 3)), off=0.)


def write_clip(args, small, full, M, fps):
    # The clip for ActionMesh: the subject alone, centred, as large when far away as when near.
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    B = np.array([[*np.where(m.any(0))[0][[0, -1]], *np.where(m.any(1))[0][[0, -1]]] for m in M], float)
    at = gaussian_filter1d(np.stack([B[:, :2].mean(1), B[:, 2:].mean(1)], 1), 4, axis=0, mode="nearest")
    half = np.abs(np.stack([B[:, 0] - at[:, 0], B[:, 1] - at[:, 0], B[:, 2] - at[:, 1], B[:, 3] - at[:, 1]])).max(0)
    S = 2.16 * np.exp(gaussian_filter1d(maximum_filter1d(np.log(half), 25, mode="nearest"), 6, mode="nearest"))
    path, look = os.path.join(args.folder, "for_actionmesh.mp4"), []
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, (768, 768))
    plain = not out.isOpened()
    if plain:  # this one works too, but browsers do not show it
        out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (768, 768))
    q = full[0].shape[1] / small[0].shape[1]
    order = list(range(len(M)))[::-1 if args.backwards else 1]
    for t in order:
        f, m = full[t], M[t]
        a = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (f.shape[1], f.shape[0]), interpolation=cv2.INTER_CUBIC), (0, 0), q).clip(0, 1)
        k = 768 / (S[t] * q)
        X = np.float32([[k, 0, 384 - at[t, 0] * q * k], [0, k, 384 - at[t, 1] * q * k]])
        i, a = cv2.warpAffine(f, X, (768, 768), flags=cv2.INTER_AREA), cv2.warpAffine(a, X, (768, 768))[..., None]
        i = (i * a + 235 * (1 - a)).astype(np.uint8)
        out.write(i)
        if t == order[0]:
            cv2.imwrite(os.path.join(args.folder, "first_frame.png"), i)
        s = cv2.resize(i, (192, 192), interpolation=cv2.INTER_AREA)
        cv2.putText(s, str(t), (4, 18), 0, .55, (0, 0, 255), 1)
        look.append(s)
    out.release()
    if plain and shutil.which("ffmpeg"):  # so that the web page shows a picture and not a black box
        done = path + ".h264.mp4"
        if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", done]).returncode == 0:
            os.replace(done, path)
    json.dump(dict(video=os.path.abspath(args.video), first=args.first, frames=len(M), backwards=args.backwards), open(os.path.join(args.folder, "clip.json"), "w"))
    # the same on the video, large, with the line around it: here one sees whether a paw is missing or a stone belongs to it
    for old in [f for f in os.listdir(args.folder) if f.startswith("check_large_")]:
        os.remove(os.path.join(args.folder, old))
    tiles = []
    for t in range(len(M)):
        x0, x1, y0, y1 = B[t]
        s = max((x1 - x0) / 480, (y1 - y0) / 330) * 1.2
        A = np.float32([[1 / s, 0, 240 - (x0 + x1) / 2 / s], [0, 1 / s, 165 - (y0 + y1) / 2 / s]])
        i = cv2.warpAffine(small[t], A, (480, 330), flags=cv2.INTER_AREA if s > 1 else cv2.INTER_CUBIC)
        rim = cv2.findContours(cv2.warpAffine(M[t].astype(np.uint8), A, (480, 330)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(i, rim, -1, (60, 255, 60), 1, cv2.LINE_AA)
        cv2.putText(i, str(t), (8, 26), 0, .8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(i, str(t), (8, 26), 0, .8, (80, 220, 255), 2, cv2.LINE_AA)
        tiles.append(i)
    for k in range(0, len(tiles), 12):
        part = tiles[k:k + 12] + [np.full_like(tiles[0], 30)] * (12 - len(tiles[k:k + 12]))
        cv2.imwrite(os.path.join(args.folder, "check_large_%02d.jpg" % (k // 12)), np.vstack([np.hstack(part[q:q + 4]) for q in range(0, 12, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    while len(look) % 12:
        look.append(np.full_like(look[0], 235))
    cv2.imwrite(os.path.join(args.folder, "check_every_frame.jpg"), np.vstack([np.hstack(look[k:k + 12]) for k in range(0, len(look), 12)]))


def command_cut(args):
    os.makedirs(os.path.join(args.folder, "frames"), exist_ok=True)
    c, full, small, k = cv2.VideoCapture(args.video), [], [], -1
    fps = c.get(cv2.CAP_PROP_FPS) or 24
    while True:
        ok, f = c.read()
        k += 1
        if not ok or (args.last is not None and k > args.last):
            break
        if k < args.first:
            continue
        r = min(1., 1280 / max(f.shape[:2]))
        full.append(f)
        small.append(cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else f)
        cv2.imwrite(os.path.join(args.folder, "frames", "f_%04d.png" % len(small)), small[-1])
    print("%d frames at %.3g fps. The cut-out takes 3 to 6 seconds a frame on a computer without a graphics card: about %d to %d minutes. The background, the shadows and the camera take about half as long again." % (len(small), fps, max(1, round(len(small) * 3 / 60)), max(2, round(len(small) * 6 / 60))), flush=True)
    boxes = windows(args.box, len(small), args.first) if args.box else None
    # The network takes most of the time. If something stops the rest, for instance too little memory, the same command goes on from here.
    kept, same = os.path.join(args.folder, "cut_so_far.npz"), json.dumps([os.path.abspath(args.video), os.path.getsize(args.video), args.first, args.last, args.model, args.backwards, args.box, len(small)])
    soft = None
    if os.path.isfile(kept):
        with np.load(kept) as z:
            if str(z["same"]) == same:
                print("The network has looked at these frames already: going on from there", flush=True)
                soft = z["soft"].astype(np.float32) / 255
    if soft is None:
        soft = cut_out(small, args.model, args.backwards) if boxes is None else cut_box(small, args.model, boxes)
        np.savez_compressed(kept, soft=np.stack([np.round(s * 255).clip(0, 255).astype(np.uint8) for s in soft]), same=same)
    soft = own_colours(small, soft)
    M, bg = refine(small, soft)
    if args.plain:  # the outline of the network, untouched
        M = np.array([biggest(s > .5) if (s > .5).any() else m for s, m in zip(soft, M)]).astype(np.asarray(M).dtype)
    if boxes is not None:  # what lies outside of its box is somebody else
        inside = np.zeros_like(M, dtype=bool)
        for t, (x0, y0, x1, y1) in enumerate(boxes):
            p = .06 * max(x1 - x0, y1 - y0)
            inside[t, int(max(y0 - p, 0)):int(y1 + p) + 1, int(max(x0 - p, 0)):int(x1 + p) + 1] = True
        M = np.array([biggest(m > 0) if ((m > 0) & i).any() else m for m, i in ((np.asarray(m) * i, i) for m, i in zip(M, inside))]).astype(M.dtype)
    M = M if args.plain else through_time(small, tidy(small, M), bg)
    if boxes is not None:
        M = np.array([biggest((np.asarray(m) > 0) & i) if ((np.asarray(m) > 0) & i).any() else m for m, i in zip(M, inside)]).astype(M.dtype)
    np.save(os.path.join(args.folder, "masks.npy"), M)
    np.savez_compressed(os.path.join(args.folder, "doubts.npz"), doubts(M, bg))
    cam = camera(bg, small[0].shape[:2]) or still(small, M)
    if cam is None or cam["off"] > .5 * small[0].shape[1] / 1280:  # it travels, or a little: then it tells where the ground is
        import travel
        print("Solving the camera's path over the ground (a few minutes)", flush=True)
        over = travel.solve(bg, small[0].shape[:2], log=lambda m: print(m, flush=True))
        if over is not None:
            up = np.asarray(over["R"])[:, :, 1]  # as the camera sees it: nobody holds a camera far from upright
            over["doubt"] = max(over["doubt"], float(np.degrees(np.median(np.abs(np.arctan2(up[:, 0], -up[:, 1]))))) - 4)
        if cam is None and over is not None and over["doubt"] > 6:
            # A slope, rocks, a long lens that goes along with the animal: the way of the camera is good, but which way is up is a guess, and a
            # rig on a tilted ground leans and lifts its feet. The animal knows better: the ground is what it stands on.
            print("The background does not tell where the ground is (unsure by %.0f degrees). It is taken from under the feet of the animal instead." % over["doubt"], flush=True)
            over.pop("level")
            cam = over
        elif cam is None or over is not None and over["off"] < .8 * cam["off"] and over["bumps"] < .06 and over["doubt"] < 6:
            cam = over
    if cam is None:
        print("The background has too little detail for that: track the camera in your matchmove software and save cam.npz (f, R, t).")
    else:
        np.savez(os.path.join(args.folder, "cam.npz"), **cam)
        if "level" not in cam:
            print("The camera is taken to %s. How far it looks down is found with the mesh, from the feet. Does the floor look tilted in the end? Then look at the horizon and say it yourself: rig --pitch 5 (0 is level, 90 straight down)." % (
                "travel" if np.ptp(np.asarray(cam["t"]), 0).max() > 1e-6 else "stand on its place and turn" if np.ptp(np.asarray(cam["R"]), 0).max() > 1e-6 else "stand on its place"))
    write_clip(args, small, full, M, fps)
    os.remove(kept)
    ask_actionmesh(M)


def ask_actionmesh(M):
    most = 46 + 15 * max(0, -(-(len(M) - 46) // 15))  # its slider goes in steps of 15, and starts at 46
    print("LOOK at check_large_00.jpg and the following, and at check_every_frame.jpg: is that your animal, all of it, and nobody else? The cut-out takes what stands out most. Is it somebody else? Cut again with --box. Is it only a scrap of ground on some frames? footage.py fix FOLDER --again 58-64:left,top,right,bottom repairs that in seconds.\nThen give for_actionmesh.mp4 to ActionMesh V2.\nOn its website: \"Video \u2192 4D\", and \"Max frames\" at %d. Got a clean 3D model posed like first_frame.png? Then \"Video + 3D\" is even better." % most)


def spans(given):
    """--drop 58-64:510,420,600,520 : frames, and a box on them, in pixels of the pictures in FOLDER/frames."""
    out = []
    for g in given or []:
        try:
            which, box = g.split(":")
            a, _, b = which.partition("-")
            ends = [[float(v) for v in q.split(",")] for q in box.split(">")]  # one box, or the first and the last: it glides from the one to the other
            assert len(ends) in (1, 2) and all(len(q) == 4 and q[2] > q[0] and q[3] > q[1] for q in ends)
            out.append((int(a), int(b or a), ends))
        except (ValueError, AssertionError):
            raise SystemExit("I cannot read %r. Like this: 58-64:510,420,600,520 (frames, then left,top,right,bottom), or 58-64:510,420,600,520>560,410,650,510 for a box that moves." % g)
    return out


def judged_again(f, m, box):
    """Inside the box, what belongs to the animal is decided anew, from the colours of the animal and of the ground on this
    very frame. Outside of it nothing changes."""
    h, w = m.shape
    x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)
    room = int(1.2 * max(x1 - x0, y1 - y0)) + 30
    X0, Y0, X1, Y1 = max(x0 - room, 0), max(y0 - room, 0), min(x1 + room, w), min(y1 + room, h)
    g = np.where(m[Y0:Y1, X0:X1], cv2.GC_FGD, cv2.GC_BGD).astype(np.uint8)
    part = g[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    part[:] = np.where(part == cv2.GC_FGD, cv2.GC_PR_FGD, cv2.GC_PR_BGD)
    if not (g == cv2.GC_FGD).any() or not (g == cv2.GC_BGD).any():
        raise SystemExit("The box holds the whole animal, or nothing around it is ground. Take it close around the scrap.")
    cv2.grabCut(f[Y0:Y1, X0:X1].copy(), g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    out = m.copy()
    out[y0:y1, x0:x1] = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD))[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return out


def command_fix(args):
    """A cut-out that is wrong on some frames, or a clip that has to run the other way: in seconds, without a new cut."""
    clip, path = json.load(open(os.path.join(args.folder, "clip.json"))), os.path.join(args.folder, "masks.npy")
    M = np.load(path) > 0
    first = os.path.join(args.folder, "masks_first.npz")
    if args.undo:
        if not os.path.isfile(first):
            raise SystemExit("Nothing to undo: this cut-out was never changed.")
        z = np.load(first)
        M = np.unpackbits(z["bits"], axis=None)[:int(np.prod(z["shape"]))].reshape(z["shape"]).astype(bool)
    elif not os.path.isfile(first):
        np.savez_compressed(first, bits=np.packbits(M), shape=np.array(M.shape))
    picture = lambda t: cv2.imread(os.path.join(args.folder, "frames", "f_%04d.png" % (t + 1)))
    k, changed, added = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), {}, {}
    for how, given in (("again", spans(args.again)), ("drop", spans(args.drop)), ("add", spans(args.add))):
        for a, b, ends in given:
            if not 0 <= a <= b < len(M):
                raise SystemExit("There are frames 0 to %d, not %d-%d." % (len(M) - 1, a, b))
            for t in range(a, b + 1):
                old, m = M[t].copy(), M[t].copy()
                box = [int(round(v)) for v in np.array(ends[0]) + (np.array(ends[-1]) - ends[0]) * ((t - a) / max(b - a, 1))]
                if how == "again":
                    m = judged_again(picture(t), m, box)
                else:
                    m[max(box[1], 0):box[3], max(box[0], 0):box[2]] = how == "add"
                    if how == "add":  # a second box may touch only the first one: what hangs on to nothing goes at the end
                        M[t], added[t] = m, added.get(t, old)
                        continue
                m = biggest(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k)) > 0
                if m.sum() < .5 * old.sum():
                    print("frame %d: that would take half of the animal away, left as it was" % t)
                    continue
                M[t] = m
                changed[t] = changed.get(t, 0) + int((m ^ old).sum())
    for t, old in added.items():
        m = biggest(cv2.morphologyEx(M[t].astype(np.uint8), cv2.MORPH_OPEN, k)) > 0
        if (M[t] & ~m).sum() > 30:
            print("frame %d: a box does not touch the animal, nothing is added there" % t)
        M[t] = m
        changed[t] = changed.get(t, 0) + int((m ^ old).sum())
    np.save(path, M)
    video, full = cv2.VideoCapture(clip["video"]), []
    for i in range(clip["first"] + clip["frames"]):
        ok, f = video.read()
        if not ok:
            break
        if i >= clip["first"]:
            full.append(f)
    if len(full) != len(M):
        raise SystemExit("The video is not where it was: %s" % clip["video"])
    r = min(1., 1280 / max(full[0].shape[:2]))
    small = [cv2.resize(f, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else f for f in full]
    args.video, args.first = clip["video"], clip["first"]
    was, args.backwards = clip["backwards"], True if args.backwards else False if args.forwards else clip["backwards"]
    write_clip(args, small, full, M, video.get(cv2.CAP_PROP_FPS) or 24)
    if changed:
        print("Changed: " + ", ".join("frame %d (%d px)" % c for c in sorted(changed.items())))
    print("The clip runs %s." % ("from the last frame to the first" if args.backwards else "from the first frame to the last"))
    if os.path.isfile(os.path.join(args.folder, "animated.glb")):
        print("There is a mesh already, animated.glb. %s" % ("It was made with the clip the other way round: ActionMesh has to run again." if was != args.backwards else "It stays as it is; the lock to the footage uses the new outline."))
    print("LOOK at check_large_%02d.jpg: is it right now? --undo brings the first cut-out back." % (min(changed) // 12 if changed else 0))
    ask_actionmesh(M)


def command_rig(args):
    glb = os.path.join(args.folder, "repaired.npz" if args.glb.lower().endswith(".npz") else "animated.glb")
    if os.path.abspath(args.glb) != os.path.abspath(glb):
        shutil.copyfile(args.glb, glb)
    project = os.path.join(args.folder, "izanagi_" + os.path.splitext(os.path.basename(glb))[0])  # where the Maya window looks for it
    here = os.path.join(HERE, "..", "scripts")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.abspath(here)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))  # numpy and scipy may live in a folder of their own
    run = lambda *a: subprocess.run([sys.executable, *a], check=True, env=env)
    clip = os.path.join(args.folder, "clip.json")
    back = ["--backwards"] if os.path.isfile(clip) and json.load(open(clip))["backwards"] else []
    run("-m", "izanagi.solver", "detect", "--glb", glb, "--project", project, "--type", args.type, "--height", str(args.height), *back)
    try:
        import bones
        told, bad = bones.joints(project)
        print("LOOK at %s now, while this goes on: the joints in the mesh, from four sides. A knee beside the knee, a shoulder in front of the chest? Stop this, put it right in skeleton.json, then \"solver bind\" and match_footage.py: "
              "\"Other ways to repair\" in AGENTS.md" % told.replace("\\", "/"), flush=True)
        for n, far in bad:
            print("WARNING: %s lies outside of the skin, by %.1f%% of the animal. It is in the wrong place" % (n, far), flush=True)
    except Exception as error:  # a picture is no reason to stop
        print("(no picture of the joints: %s)" % error, flush=True)
    run("-m", "izanagi.solver", "bind", "--project", project)
    if os.path.isfile(os.path.join(args.folder, "cam.npz")):
        run(os.path.join(HERE, "match_footage.py"), "--project", project, "--camera", os.path.join(args.folder, "cam.npz"),
            "--masks", os.path.join(args.folder, "masks.npy"), "--frames", os.path.join(args.folder, "frames", "f_%04d.png"),
            *(["--pitch", str(args.pitch)] if args.pitch is not None else []), *(["--without", args.without] if args.without else []))
        if args.body:
            other = os.path.join(args.folder, "izanagi_new_body")
            run(os.path.join(HERE, "body.py"), "--onto", project, "--clean", args.body, "--out", other)
            project, glb = other, os.path.join(args.folder, "new_body.npz")
        run("-m", "izanagi.solver", "match", "--project", project)
    print("Ready for Maya: pick %s in the IZANAGI window and build with Advanced Skeleton." % glb)


def command_look(args):
    """The whole video on one picture, for somebody who has to decide what to do with it."""
    video = cv2.VideoCapture(args.video)
    fps, frames = video.get(cv2.CAP_PROP_FPS) or 25., []
    while True:
        ok, f = video.read()
        if not ok:
            break
        if not frames:
            h, w = f.shape[:2]
        k = min(1., 480. / max(f.shape[:2]))
        small = cv2.resize(f, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        frames.append((cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1], cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()))
    if not frames:
        raise SystemExit("This video cannot be read: %s" % args.video)
    T, sharp = len(frames), np.array([s for _, s in frames])
    some = np.unique(np.linspace(0, T - 1, min(T, args.pictures)).round().astype(int))
    tiles = []
    for t in some:
        f = cv2.imdecode(frames[t][0], 1)
        cv2.putText(f, str(t), (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(f, str(t), (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1., (90, 220, 255), 2, cv2.LINE_AA)
        tiles.append(f)
    wide = 4 if w >= h else 6
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % wide)
    out = args.out or os.path.splitext(os.path.abspath(args.video))[0] + "_look.jpg"
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + wide]) for i in range(0, len(tiles), wide)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("%s: %d x %d, %d frames, %.3g a second, %.1f seconds" % (os.path.basename(args.video), w, h, T, fps, T / fps))
    blurred = [int(t) for t in np.nonzero(sharp < .45 * np.median(sharp))[0]]
    print("Frames much softer than the others: %s" % (", ".join(map(str, blurred[:60])) if blurred else "none"))
    if min(w, h) < 480:
        print("The picture is small: details like a face will be missing.")
    print("LOOK at %s. The numbers on it are frames, counted from 0, as --first and --last take them." % out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    v = sub.add_parser("look")
    v.add_argument("video"); v.add_argument("--pictures", type=int, default=24); v.add_argument("--out")
    v.set_defaults(run=command_look)
    c = sub.add_parser("cut")
    c.add_argument("video"); c.add_argument("folder")
    c.add_argument("--model", default=os.path.join(os.path.expanduser("~"), "isnet-general-use.onnx"))
    c.add_argument("--first", type=int, default=0, help="first frame to use, counted from 0")
    c.add_argument("--last", type=int, help="last frame to use")
    c.add_argument("--box", action="append", default=[], help="FRAME:left,top,right,bottom, in pixels of the pictures in FOLDER/frames (the first cut writes them): the animal is in here. For a picture with somebody else in it, whom the cut-out would take. "
                   "Give it for the first and the last frame, and where the way of the animal changes; tight around the animal")
    c.add_argument("--plain", action="store_true", help="the outline as the network draws it, without the check against the background. For a short shot, where the background behind the animal is hardly ever seen and scraps of it stick to the outline")
    c.add_argument("--backwards", action="store_true", help="start ActionMesh from the last frame, when the animal is clearest there")
    c.set_defaults(run=command_cut)
    x = sub.add_parser("fix")
    x.add_argument("folder")
    x.add_argument("--again", action="append", default=[], metavar="FRAMES:BOX", help="58-64:510,420,600,520 : on these frames, look again in this box: what has the colours of the ground there goes, what has those of the animal comes. For ground between the legs")
    x.add_argument("--drop", action="append", default=[], metavar="FRAMES:BOX", help="all in this box is NOT the animal: a leaf, a stone, a shadow next to it")
    x.add_argument("--add", action="append", default=[], metavar="FRAMES:BOX", help="all in this box IS the animal: a paw tip that is missing")
    x.add_argument("--undo", action="store_true", help="back to the cut-out as it was first")
    x.add_argument("--backwards", action="store_true", help="let the clip for ActionMesh start from the last frame"); x.add_argument("--forwards", action="store_true", help="and this from the first")
    x.set_defaults(run=command_fix)
    r = sub.add_parser("rig")
    r.add_argument("folder"); r.add_argument("glb")
    r.add_argument("--height", type=float, default=40.); r.add_argument("--type", default="quadruped")
    r.add_argument("--pitch", type=float, help="how many degrees the camera looks down on the first frame, when you know it better: 0 is level, 90 straight down")
    r.add_argument("--without", default="", help="track,depth,animal: go on although this network is not installed, with a weaker result")
    r.add_argument("--body", help="a clean animal of the same kind (tools/body.py --shelf, or a GLB): it takes the place of the mesh once that is locked to the footage")
    r.set_defaults(run=command_rig)
    args = ap.parse_args()
    args.run(args)
