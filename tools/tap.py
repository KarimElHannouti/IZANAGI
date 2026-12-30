"""Follows many points at once with TAPNext++ (see tapnext.py), looking closer in a second round."""
import cv2
import numpy as np


class Slow:
    """The network on the processor, with torch: about a second for every frame."""
    def __init__(self, weights):
        import dlls, torch, tapnext
        torch.set_num_threads(max(2, torch.get_num_threads() or 4))
        self.torch, self.where = torch, "cuda" if torch.cuda.is_available() else "cpu"
        self.net = tapnext.load(weights, self.where)

    def step(self, picture, points, state=None):
        t = self.torch
        with t.no_grad():
            at, sure, seen, state = self.net(t.from_numpy(picture)[None].to(self.where), t.from_numpy(np.float32(points))[None].to(self.where), state)
        return at[0].cpu().numpy(), sure[0].cpu().numpy(), seen[0].cpu().numpy(), state


def _path(x, stiff):
    """A calm path through (T, k)."""
    D = np.diff(np.eye(len(x)), 2, axis=0)
    return np.linalg.solve(np.eye(len(x)) + stiff * D.T @ D, x)


class Eye:
    def __init__(self, weights, video, picture, slow=False):
        """video: tools/track.py's Video. picture(t): the frame in colour, BGR, at the size of the footage. slow: the processor will do too."""
        self.video, self.picture, self.quick = video, picture, True
        try:
            import tapfast
            self.net = tapfast.Net(weights)
            self.net.step(np.zeros((3, 256, 256), np.float32), np.zeros((1, 3), np.float32))
        except Exception as error:
            if not slow:
                raise RuntimeError("no graphics card for it (%s)" % str(error).strip().split("\n")[0][:120])
            self.net, self.quick = Slow(weights), False
        box = []
        for t in range(video.T):
            ys, xs = np.nonzero(video.cut(t))
            box.append([(xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2, max(np.ptp(xs), np.ptp(ys)) * 1.12] if len(xs) else [np.nan] * 3)
        box = np.array(box, float)
        for k in range(3):  # a frame without the animal
            ok = np.isfinite(box[:, k])
            box[:, k] = np.interp(np.arange(len(box)), np.where(ok)[0], box[ok, k])
        self.whole = np.c_[_path(box[:, :2], 60.), _path(box[:, 2:], 200.)]  # the window on the animal moves like a calm camera

    def _crop(self, t, window):
        x, y, side = window
        s = 256 / side
        im = cv2.warpAffine(self.picture(t), np.float32([[s, 0, (side / 2 - x) * s], [0, s, (side / 2 - y) * s]]), (256, 256),
                            flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return im[..., ::-1].transpose(2, 0, 1).astype(np.float32) / 127.5 - 1

    def _run(self, frames, windows, asked):
        """frames: in the order to look at them. windows: {frame: (x, y, side)}. asked: [(frame, x, y)], up to 16.
        Returns for each point {frame: (x, y, sure, seen)}."""
        order = {t: k for k, t in enumerate(frames)}
        ask, state, out = np.zeros((len(asked), 3), np.float32), None, [{} for _ in asked]
        for k, (t, x, y) in enumerate(asked):
            cx, cy, side = windows[t]
            ask[k] = order[t], (y - cy + side / 2) * 256 / side + .5, (x - cx + side / 2) * 256 / side + .5
        for i, t in enumerate(frames):
            now = ask.copy()
            now[:, 0] -= i
            at, sure, seen, state = self.net.step(self._crop(t, windows[t]), now, state)
            cx, cy, side = windows[t]
            for k in range(len(asked)):
                if ask[k, 0] <= i:
                    out[k][t] = ((at[k, 1] - .5) * side / 256 + cx - side / 2, (at[k, 0] - .5) * side / 256 + cy - side / 2, float(sure[k]), float(seen[k]))
            self.looked += 1
            if self.looked % 10 == 0:
                self.log("following %d/%d" % (self.looked, max(self.todo, self.looked)))
        return out

    def follow(self, jobs, log=print):
        """jobs: [(start, (x, y), way, last)]. Returns for each {frame: (x, y, how sure)}, only where the point is seen."""
        done, self.looked, self.todo, self.log = [None] * len(jobs), 0, 0, log
        groups = []
        for way in (1, -1):
            mine = [k for k, j in enumerate(jobs) if j[2] == way and j[0] != j[3]]
            for i in range(0, len(mine), 16):
                some = mine[i:i + 16]
                a, b = min(jobs[k][0] * way for k in some) * way, max(jobs[k][3] * way for k in some) * way
                groups.append((way, some, list(range(a, b + way, way))))
                self.todo += len(groups[-1][2]) + sum(abs(jobs[k][3] - jobs[k][0]) + 1 for k in some)
        for way, mine, frames in groups:
            far = self._run(frames, self.whole, [(jobs[k][0], *jobs[k][1]) for k in mine])
            for k, line in zip(mine, far):
                start, p, _, last = jobs[k]
                ts = [t for t in frames if (t - start) * way >= 0 and (last - t) * way >= 0]
                # Closer: a window that travels with the point, on the path of the first round.
                x = np.array([line[t][:2] for t in ts])
                sure = np.array([line[t][2] * line[t][3] for t in ts])
                x = np.stack([np.interp(range(len(ts)), np.where(sure > .3)[0], x[sure > .3, i]) if (sure > .3).any() else x[:, i] for i in (0, 1)], 1)
                x[0] = p
                calm = _path(x, 12.) if len(ts) > 2 else x
                side = np.full(len(ts), float(np.clip(.34 * np.median(self.whole[ts, 2]), 60, 400)))
                near = self._run(ts, dict(zip(ts, np.c_[calm, side])), [(start, *p)])[0]
                out = {}
                for t in ts[1:]:
                    f, n = line[t], near[t]
                    apart = np.hypot(f[0] - n[0], f[1] - n[1]) / side[0]
                    good = n[2] * n[3]
                    if n[3] > .5 and good > .35 and apart < .22:
                        out[t] = (n[0], n[1], good * float(np.exp(-abs(t - start) / 120.)))
                    elif f[3] > .5 and f[2] * f[3] > .5 and apart < .22:
                        out[t] = (f[0], f[1], .6 * f[2] * f[3] * float(np.exp(-abs(t - start) / 120.)))
                done[k] = out
        return [d or {} for d in done]
