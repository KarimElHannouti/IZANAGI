"""Finds a part of the animal again by its looks, on frames where the outline does not tell where it is."""
import cv2, numpy as np


def find_part(images, masks, uv, seen, part, clear, across, half=4, say=print, what="the head"):
    """Where a part (the head) is on the frames that are not clear.

    images: T pictures; masks: T cut-outs; uv (T, V, 2): the model in the picture; seen (T, V): vertices in view;
    part (V): vertices of the part; clear (T): frames where the model fits; across (T): size of the animal in pixels.
    Pictures of the part are taken on the clear frames around, and searched turned and scaled inside the cut-out.
    Returns {frame: (vertices, their places)} and how far each place is from a perfect match."""
    T, find = len(images), {}
    small = lambda a, i=cv2.INTER_AREA: cv2.resize(a, None, fx=1 / half, fy=1 / half, interpolation=i)
    P = [None] * T

    def picture(t):
        if P[t] is None:
            c = cv2.GaussianBlur(small(images[t]), (0, 0), 1.2).astype(np.float32)
            P[t] = np.dstack([c, 160. * small(masks[t].astype(np.uint8) * 255).astype(np.float32) / 255])
        return P[t]
    edge = np.nonzero(np.diff(clear.astype(int)))[0]
    runs = [(a + 1, b) for a, b in zip(edge, edge[1:]) if not clear[a + 1]] if clear[0] else []
    if clear[0] and len(edge) % 2:
        runs.append((edge[-1] + 1, T - 1))
    for first, last in runs:
        near = [g for g in (first - 1, last + 1, last + 6) if 0 <= g < T and clear[g]]
        looks = []
        for g in near:
            v = np.nonzero(part & seen[g])[0]
            if len(v) < 30:
                continue
            q, body = uv[g][v] / half, uv[g] / half
            c, s = (q.min(0) + q.max(0)) / 2, int(np.ptp(q, 0).max() * .85) + 6
            hull = lambda pts, r: cv2.dilate(_dots(pts - c + s, 2 * s + 1), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
            on = cv2.morphologyEx(hull(q, 3), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            rest = cv2.morphologyEx(hull(body, 3), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            ring = (cv2.dilate(on, np.ones((7, 7), np.uint8)) > 0) & (cv2.dilate(rest, np.ones((3, 3), np.uint8)) == 0)
            patch = cv2.warpAffine(picture(g), np.array([[1., 0, s - c[0]], [0, 1, s - c[1]]]), (2 * s + 1, 2 * s + 1))
            patch[..., 3] = np.where(on > 0, 160, 0)
            looks.append((g, v, c, s, patch, on.astype(np.float32), ring.astype(np.float32)))
        if not looks:
            continue
        spots = []
        for t in range(first, last + 1):
            y, x = np.where(masks[t])
            I, best = picture(t), []
            for g, v, c, s, patch, on, ring in looks:
                for size in (.9, 1.1, 1.3):
                    k = size * across[t] / across[g] if abs(t - g) < 4 else size
                    n = int(s * k)
                    for turn in range(-60, 61, 12):
                        A = cv2.getRotationMatrix2D((s, s), turn, k)
                        A[:, 2] += n - s
                        side = (2 * n + 1, 2 * n + 1)
                        a, o, w = cv2.warpAffine(patch, A, side), cv2.warpAffine(on, A, side), cv2.warpAffine(ring, A, side)
                        W = np.dstack([o, o, o, 1.5 * np.maximum(o, w)])
                        x0, x1 = int(max(x.min() / half - n, 0)), int(min(x.max() / half + n, I.shape[1]))
                        y0, y1 = int(max(y.min() / half - n, 0)), int(min(y.max() / half + n, I.shape[0]))
                        J = np.zeros((y1 - y0 + 2 * n, x1 - x0 + 2 * n, 4), np.float32)  # around the cut-out: the real picture, or nothing
                        ya, xa, yb, xb = max(y0 - n, 0), max(x0 - n, 0), min(y1 + n, I.shape[0]), min(x1 + n, I.shape[1])
                        J[ya - y0 + n:yb - y0 + n, xa - x0 + n:xb - x0 + n] = I[ya:yb, xa:xb]
                        if min(J.shape[:2]) <= 2 * n + 1:
                            continue
                        d, w2 = cv2.matchTemplate(J, a, cv2.TM_SQDIFF, mask=W), W ** 2
                        if x0 - n < 0 or y0 - n < 0 or x1 + n > I.shape[1] or y1 + n > I.shape[0]:
                            # what lies outside the picture does not count, as long as half of the part shows
                            here = np.zeros(J.shape[:2], np.float32)
                            here[ya - y0 + n:yb - y0 + n, xa - x0 + n:xb - x0 + n] = 1
                            miss = cv2.matchTemplate(1 - here, (w2 * a ** 2).sum(2), cv2.TM_CCORR)
                            full = cv2.matchTemplate(here, w2.sum(2), cv2.TM_CCORR)
                            d = np.where(full > .55 * w2.sum(), (d - miss) / np.maximum(full, 1e-3), 1e9)
                        else:
                            d = d / max(w2.sum(), 1)
                        d = np.where(np.isfinite(d), np.maximum(d, 0), 1e9)
                        for _ in range(3):
                            i = np.unravel_index(d.argmin(), d.shape)
                            best.append((float(np.sqrt(d[i])), x0 + i[1], y0 + i[0], turn, k, g, A, c, s, v, n))
                            cv2.circle(d, (int(i[1]), int(i[0])), max(n // 2, 3), 1e9, -1)
            best.sort(key=lambda b: b[0])
            spots.append(best[:60])
        # the part moves smoothly from frame to frame, from where it was before to where it is after
        cost, back = [], []
        size = lambda t: across[t] / half
        ends = [(uv[g][part & seen[g]] / half).mean(0) if 0 <= g < T else None for g in (first - 1, last + 1)]
        at = [np.array([[b[1], b[2]] for b in s]) for s in spots]
        tilt = [np.array([b[3] for b in s]) for s in spots]
        c0 = np.array([b[0] for b in spots[0]]) + (0 if ends[0] is None else 120 * (np.linalg.norm(at[0] - ends[0], axis=1) / size(first)))
        cost.append(c0)
        for i in range(1, len(spots)):
            step = np.linalg.norm(at[i][:, None] - at[i - 1][None], axis=2) / size(first + i)
            j = cost[-1][None] + 120 * step + .12 * np.abs(tilt[i][:, None] - tilt[i - 1][None])
            back.append(j.argmin(1))
            cost.append(j.min(1) + np.array([b[0] for b in spots[i]]))
        if ends[1] is not None:
            cost[-1] = cost[-1] + 120 * np.linalg.norm(at[-1] - ends[1], axis=1) / size(last)
        i = int(cost[-1].argmin())
        for t in range(last, first - 1, -1):
            e, px, py, turn, k, g, A, c, s, v, n = spots[t - first][i]
            q = (uv[g][v] / half - c + s) @ A[:, :2].T + A[:, 2] - n + [px, py]
            find[t] = (v, q * half, e)
            if t > first:
                i = back[t - first - 1][i]
        say("%s was found again by its looks on frames %d to %d: %.0f of 255 off on average" % (what, first, last, np.mean([find[t][2] for t in range(first, last + 1)])))
    return find


def _dots(q, n):
    k = np.zeros((n, n), np.uint8)
    q = np.round(q).astype(int)
    q = q[(q >= 0).all(1) & (q < n).all(1)]
    k[q[:, 1], q[:, 0]] = 1
    return k


def follow_part(images, masks, uv, seen, part, clear, across, least=4, say=print, what="the tail"):
    """A part with fine detail (the tip of a tail), followed point by point from the clear frames on both sides as
    far as it goes. Returns {frame: (the vertices around the points that are left, their places)}."""
    T, H, W = len(images), *masks[0].shape
    C = cv2.createCLAHE(3, (8, 8))
    G = [C.apply(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in images]
    find, reach = {}, []
    edge = np.nonzero(np.diff(clear.astype(int)))[0]
    for g, way in [(e, 1) for e in edge if clear[e]] + [(e + 1, -1) for e in edge if clear[e + 1]]:
        v = np.nonzero(part & seen[g])[0]
        if len(v) < 10:
            continue
        near = cv2.dilate(_dots2(uv[g][v], H, W), np.ones((9, 9), np.uint8)) & cv2.dilate(masks[g].astype(np.uint8), np.ones((3, 3), np.uint8))
        q = cv2.goodFeaturesToTrack(G[g], 300, .003, 3, mask=near)
        if q is None or len(q) < least:
            continue
        first, q, ok, t, last = q[:, 0].copy(), q[:, 0], np.ones(len(q), bool), g, g
        while 0 <= t + way < T and not clear[t + way]:
            n, a, _ = cv2.calcOpticalFlowPyrLK(G[t], G[t + way], q[:, None].astype(np.float32), None, winSize=(45, 45), maxLevel=5)
            k, b, _ = cv2.calcOpticalFlowPyrLK(G[t + way], G[t], n, None, winSize=(45, 45), maxLevel=5)
            ok &= (a[:, 0] & b[:, 0]).astype(bool) & (np.linalg.norm(k[:, 0] - q, axis=1) < 2)
            q, t = n[:, 0], t + way
            i = np.clip(np.round(q).astype(int), 0, [W - 1, H - 1])
            ok &= cv2.dilate(masks[t].astype(np.uint8), np.ones((5, 5), np.uint8))[i[:, 1], i[:, 0]] > 0
            if ok.sum() < least:
                break
            A, good = cv2.estimateAffinePartial2D(first[ok], q[ok], method=cv2.RANSAC, ransacReprojThreshold=.012 * across[g])
            if A is None or good.sum() < least or not .6 < np.hypot(A[0, 0], A[1, 0]) < 1.6:
                continue  # perhaps clearer on the next one
            kept = first[ok][good[:, 0] > 0]
            around = v[(np.linalg.norm(uv[g][v][:, None] - kept[None], axis=2).min(1) < .025 * across[g])]
            if len(around) and (t not in find or abs(t - g) < find[t][2]):
                find[t], last = (around, uv[g][around] @ A[:, :2].T + A[:, 2], abs(t - g)), t
        reach.append("%d to %d" % (g, last))
    if find:
        say("%s was followed point by point: %d frames, from frame %s" % (what, len(find), ", ".join(reach)))
    return {t: (v, q, 0.) for t, (v, q, _) in find.items()}


def _dots2(q, h, w):
    k = np.zeros((h, w), np.uint8)
    q = np.round(q).astype(int)
    q = q[(q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)]
    k[q[:, 1], q[:, 0]] = 1
    return k
