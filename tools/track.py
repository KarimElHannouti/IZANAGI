"""Follows a pin through the video: python track.py --project P --pins pins.json [--name pin1] [--far 40]

A pin is set by hand on one frame or on a few. From each of them the spot is followed in the picture, forwards and
backwards, together with the skin around it. Between two frames set by hand both ways have to agree. With TAPNext++
(tools/models.py) it goes on through blur and finds a spot again that was hidden; without it, it stops there."""
import argparse, json, os
import cv2, numpy as np
import pictures  # noqa: F401, E402  (folders with accents)


class Video:
    def __init__(self, project):
        info = json.load(open(os.path.join(project, "camera.json"), encoding="utf-8"))
        self.W, self.H, self.project, self.kept = info["width"], info["height"], project, {}
        bits = np.load(os.path.join(project, "cut.npz"))["bits"]
        self.cut, self.T = (lambda t: np.unpackbits(bits[t])[:self.W * self.H].reshape(self.H, self.W)), len(bits)
        m = np.array([self.cut(t).sum() for t in np.linspace(0, self.T - 1, 9).astype(int)])
        self.scale = float(np.sqrt(np.median(m)))  # how large the animal is in the picture

    def __call__(self, t):
        if t not in self.kept:
            im = cv2.imread(os.path.join(self.project, "plate", "plate.%04d.jpg" % (t + 1)), 0)
            if im is None:
                raise OSError("no footage in %s" % self.project)
            if im.shape != (self.H, self.W):
                im = cv2.resize(im, (self.W, self.H), interpolation=cv2.INTER_AREA)
            im = cv2.createCLAHE(3., (8, 8)).apply(im)
            self.kept[t] = im, cv2.dilate(self.cut(t), np.ones((5, 5), np.uint8))
            for k in [k for k in self.kept if abs(k - t) > 30]:
                del self.kept[k]
        return self.kept[t]


LK = dict(winSize=(19, 19), maxLevel=4, criteria=(3, 40, .01))


def patch(im, p, a, r):
    """The picture around p, turned and scaled back to how it looked where the pin was set."""
    M = np.float32([[a[0], -a[1], p[0] - (a[0] * r - a[1] * r)], [a[1], a[0], p[1] - (a[1] * r + a[0] * r)]])
    return cv2.warpAffine(im, M, (2 * r + 1, 2 * r + 1), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(np.float32)


def alike(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


def follow(video, start, p, way, last):
    """From frame `start` one way: {frame: (x, y, how sure)}."""
    p, out, r = np.array(p, float), {}, int(np.clip(.055 * video.scale, 9, 40))
    turn, im = np.array([1., 0.]), video(start)
    model = [patch(im[0], p, turn, r)] * 2  # as it was, and as it was a moment ago
    t = start
    while t != last:
        near = np.zeros_like(im[1])
        cv2.circle(near, tuple(int(v) for v in np.round(p)), int(1.7 * r), 1, -1)
        q = cv2.goodFeaturesToTrack(im[0], 60, .004, 3, mask=near * im[1])
        grid = p + np.stack(np.meshgrid(*[np.linspace(-r, r, 5)] * 2), -1).reshape(-1, 2)
        q = np.float32(np.concatenate([grid] + ([q[:, 0]] if q is not None else [])))
        inside = im[1][np.clip(q[:, 1].astype(int), 0, video.H - 1), np.clip(q[:, 0].astype(int), 0, video.W - 1)] > 0
        q = q[inside]
        if len(q) < 6:
            break
        now = video(t + way)
        n, ok, _ = cv2.calcOpticalFlowPyrLK(im[0], now[0], q[:, None], None, **LK)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(now[0], im[0], n, None, **LK)
        good = (ok[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back[:, 0] - q, axis=1) < 1.2)
        if good.sum() < 6:
            break
        near_ = np.linalg.norm(q[good] - p, axis=1)
        M, use = cv2.estimateAffinePartial2D(q[good], n[good, 0], method=cv2.RANSAC, ransacReprojThreshold=max(1.2, .008 * video.scale))
        if M is None or use.sum() < max(5, .4 * good.sum()):
            break
        u = use[:, 0] > 0
        w = 1 / (near_[u] + .4 * r)  # the skin right next to the pin counts most
        move = ((n[good, 0] - q[good])[u] * w[:, None]).sum(0) / w.sum()
        p = .5 * (M[:, :2] @ p + M[:, 2]) + .5 * (p + move)
        a = M[0, 0] + 1j * M[1, 0]
        a = (turn[0] + 1j * turn[1]) * a
        turn, t, im = np.array([a.real, a.imag]), t + way, now
        x, y = int(round(p[0])), int(round(p[1]))
        if not (0 <= x < video.W and 0 <= y < video.H) or not im[1][y, x]:
            break
        see = patch(im[0], p, turn, r)
        sure = max(alike(see, model[0]), .92 * alike(see, model[1]))
        if sure < .42 or not .4 < abs(a) < 2.5:
            break
        out[t] = (float(p[0]), float(p[1]), sure * float(np.exp(-abs(t - start) / 45.)))
        if abs(t - start) % 6 == 0:
            model[1] = see
    return out


def spans(video, goals, far=40):
    """[(frame set by hand, how far to follow it back, how far ahead)]"""
    ks = sorted(goals)
    return [(k, max(0, k - far) if i == 0 else ks[i - 1], min(video.T - 1, k + far) if i == len(ks) - 1 else ks[i + 1]) for i, k in enumerate(ks)]


def track(video, goals, far=40, found=None):
    """found: {frame set by hand: (what was followed backwards, forwards)}, from tap.py; without it the pictures are compared here."""
    ks = sorted(goals)
    found = found or {k: (follow(video, k, goals[k], -1, a), follow(video, k, goals[k], 1, b)) for k, a, b in spans(video, goals, far)}
    out = {t: v for t, v in found[ks[0]][0].items()}
    out.update(found[ks[-1]][1])
    for a, b in zip(ks, ks[1:]):
        f, g = found[a][1], found[b][0]
        # where both ways end up on the other mark, they can be trusted; else only close to their own
        wide = .035 * video.scale
        miss = [np.linalg.norm(np.array(f[b][:2]) - goals[b]) if b in f else 1e9, np.linalg.norm(np.array(g[a][:2]) - goals[a]) if a in g else 1e9]
        for t in range(a + 1, b):
            s, parts = (t - a) / (b - a), []
            for way, line, off, u in ((0, f, miss[0], s), (1, g, miss[1], 1 - s)):
                if t not in line:
                    continue
                x, y, sure = line[t]
                if off < 2.5 * wide:  # the drift is known: share it out along the way
                    end = np.array(goals[b if way == 0 else a]) - line[b if way == 0 else a][:2]
                    x, y = np.array([x, y]) + end * u
                elif u > .34:
                    continue
                parts.append((np.array([x, y]), (1 - u) * sure))
            if len(parts) == 2 and np.linalg.norm(parts[0][0] - parts[1][0]) > 1.5 * wide:
                parts = [max(parts, key=lambda q: q[1])] if min(s, 1 - s) < .34 else []
            if parts:
                w = sum(q[1] for q in parts)
                p = sum(q[0] * q[1] for q in parts) / w
                out[t] = (float(p[0]), float(p[1]), w)
    return {t: v for t, v in out.items() if t not in goals}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--pins", required=True)
    ap.add_argument("--name", help="one pin; all of them otherwise")
    ap.add_argument("--simple", action="store_true", help="without the network, also when it is there")
    ap.add_argument("--slow", action="store_true", help="the network on the processor when there is no graphics card for it: about ten minutes")
    ap.add_argument("--far", type=int, default=40, help="how many frames beyond the first and last one set by hand")
    args = ap.parse_args()
    pins, video = json.load(open(args.pins, encoding="utf-8")), Video(args.project)
    todo = [(p, {int(k): v for k, v in p["goals"].items() if 0 <= int(k) < video.T}) for p in pins["pins"] if args.name in (None, p["name"]) and p.get("goals")]
    import models
    weights, seen = None if args.simple else models.path("track"), {}
    if weights:  # through blur, and back again when the spot was hidden
        import tap
        try:
            eye = tap.Eye(weights, video, lambda t: cv2.resize(cv2.imread(os.path.join(args.project, "plate", "plate.%04d.jpg" % (t + 1))), (video.W, video.H), interpolation=cv2.INTER_AREA), args.slow)
        except RuntimeError as error:
            print("The simple follower, %s" % error, flush=True)
            weights = None
    if weights:
        jobs = [(n, k, way, (k, goals[k], way, last)) for n, (_, goals) in enumerate(todo) for k, a, b in spans(video, goals, 90 if eye.quick else 25) for way, last in ((-1, a), (1, b))]
        for (n, k, way, _), line in zip(jobs, eye.follow([j[3] for j in jobs], lambda s: print(s, flush=True))):
            seen.setdefault(n, {}).setdefault(k, {})[way] = line
    for n, (p, goals) in enumerate(todo):
        if goals:
            got = track(video, goals, args.far, {k: (v.get(-1, {}), v.get(1, {})) for k, v in seen[n].items()} if n in seen else None)
            p["tracked"] = {str(t): [round(v[0], 2), round(v[1], 2)] for t, v in sorted(got.items())}
            span = sorted(list(got) + list(goals))
            print("%s: set by hand on %d frames, followed on %d more (frame %d to %d)" % (p["name"], len(goals), len(got), span[0], span[-1]), flush=True)
    json.dump(pins, open(args.pins, "w", encoding="utf-8"), indent=1)
