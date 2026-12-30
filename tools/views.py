"""The body from the front, from the side and from above: python views.py --project P

The camera of a shot sees one side only, and a rig can sit well on the picture while a leg swings out to the side. Here every
frame is looked at from three sides that no camera saw: do the legs stay under the body, does it lie over, does a foot go
into the ground, and is the centre of gravity over the feet that carry it. Writes three_views.jpg; check.py lists what it finds.
In a run or a leap the centre of gravity belongs ahead of the feet: it counts only where the animal stands on three feet or more."""
import argparse
import os
import sys

import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from izanagi.bundle import Reader

UP = np.array([0., 1, 0])
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Body:
    def __init__(self, project):
        st, mesh = Reader(project, "standing"), Reader(project, "mesh")
        r = st if "weight_joints" in st["arrays"] else Reader(project, "rig")
        self.names, n, self.size, self.kind = [j["name"] for j in st["joints"]], len(st["joints"]), st["size"], st["type"]
        self.parent, self.pos = [j["parent"] for j in st["joints"]], np.array([j["position"] for j in st["joints"]], float)
        self.V = np.array(st.array("points")).reshape(-1, 3)
        self.F = np.array(mesh.array("faces")).reshape(-1, 3)
        self.I, self.W = np.array(r.array("weight_joints")).reshape(len(self.V), -1).astype(int), np.array(r.array("weights")).reshape(len(self.V), -1)
        self.M = np.array(st.array("motion")).reshape(-1, n, 4, 4)
        self.T = len(self.M)
        self.X = np.einsum("jb,tjbc->tjc", np.c_[self.pos, np.ones(n)], self.M)[..., :3]
        at = {q: i for i, q in enumerate(self.names)}
        legs = [["hip", "knee", "hock", "paw"], ["front_shoulder", "front_elbow", "front_wrist", "front_paw"]]
        self.legs = {s + c[0]: [at[s + q] for q in c] for c in legs for s in ("L_", "R_") if all(s + q in at for q in c)}
        self.toes = {l[-1]: at.get(self.names[l[-1]] + "_end", l[-1]) for l in self.legs.values()}
        pairs = [(at["L_" + q], at["R_" + q]) for q in ("hip", "front_shoulder") if "L_" + q in at and "R_" + q in at]
        side = lambda x: unit(sum(unit((x[..., a, :] - x[..., b, :]) * [1, 0, 1]) for a, b in pairs)) if pairs else np.broadcast_to([1., 0, 0], x.shape[:-2] + (3,))
        self.side, self.still = side(self.X), side(self.pos)
        path = os.path.join(project, "match.npz")
        con = np.load(path) if os.path.isfile(path) else {}
        self.contacts = [tuple(int(v) for v in c) for c in con["contacts"]] if "contacts" in con else []
        import balance
        self.mass, self.heart = balance.masses(self.V, self.F, self.I, self.W, self.pos, n, self.names if self.kind == "quadruped" else None)
        self.centre = np.einsum("j,tjc->tc", self.mass, np.einsum("jb,tjbc->tjc", np.c_[self.heart, np.ones(n)], self.M)[..., :3])

    def skin(self, t):
        hp, out = np.c_[self.V, np.ones(len(self.V))], np.zeros((len(self.V), 3))
        for k in range(self.I.shape[1]):
            out += self.W[:, k:k + 1] * np.einsum("vb,vbc->vc", hp, self.M[t][self.I[:, k]])[:, :3]
        return out


def find(b):
    """What is wrong from the front and from above, as check.py writes it."""
    from check import runs
    out = []

    def add(flags, amount, what, part, tip, least=2):
        for a0, a1 in runs(flags):
            if a1 - a0 + 1 >= least:
                k = a0 + int(amount[a0:a1 + 1].argmax())
                out.append(dict([("from", a0), ("to", a1), ("frame", k), ("what", what % round(float(amount[k])) if "%" in what else what), ("part", part), ("tip", tip), ("score", 1. + (float(amount[k]) - 26) / 14 if "degrees" in what else 1.2)]))
    if b.kind == "quadruped":
        for name, line in b.legs.items():
            lean = lambda x, s, i, j: np.degrees(np.arcsin(np.clip((unit(x[..., line[j], :] - x[..., line[i], :]) * s).sum(-1), -1, 1)))
            if max(abs(lean(b.pos, b.still, i, i + 1)) for i in range(3)) > 32:  # a lizard's legs do go out to the side
                continue
            whole = np.abs(lean(b.X, b.side, 0, 3) - lean(b.pos, b.still, 0, 3))
            bent = np.max([np.abs(lean(b.X, b.side, i, i + 1) - lean(b.X, b.side, 0, 3)) for i in range(3)], 0)
            worst = np.maximum(whole, bent - 6)
            add(worst > 27, worst, "bends %d degrees to the side", b.names[line[3]], "Look at it from the front. A camera from the side does not see this: pin the paw and the knee, or build again.", 3)
    ground = np.array([b.X[:, [j, e], 1].min(1) for j, e in b.toes.items()]) if b.toes else np.zeros((0, b.T))
    for (j, _), y in zip(b.toes.items(), ground):
        deep = -y / b.size
        add(deep > .03, deep * 100, "goes into the ground", b.names[j], "Put a pin on it where it lands, and press 'This foot stands here'.")
    import balance
    off = np.zeros(b.T)
    for t in range(b.T):
        on = sorted({j for a, c, j in b.contacts if a <= t <= c and j in b.toes})
        if len(on) >= 3:
            off[t] = balance.outside(b.centre[t, [0, 2]], np.concatenate([b.X[t, [j, b.toes[j]]] for j in on])[:, [0, 2]]) / b.size
    add(off > .05, off * 100, "stands out of balance", "chest", "It would fall over. Drag the chest and the hips back over the feet.", 4)
    return out


def sheet(b, frames, path):
    """Front, side and top of these frames, with the bones of the legs, the centre of gravity and the feet that stand."""
    import drawing
    w, h, rows = 250, 210, [[], [], []]
    scale, grey = .82 * w / max(np.ptp(b.V, axis=0).max(), 1e-6), np.full((len(b.V), 3), 205.)
    for t in frames:
        X = b.skin(t)
        N, mid = drawing.normals(X, b.F), np.r_[X.min(0), X.max(0)].reshape(2, 3).mean(0)
        ahead = np.cross(b.side[t], UP)
        for r, way in enumerate((ahead + .06 * UP, b.side[t] + .04 * UP, UP + 1e-3 * ahead)):
            way = unit(way)
            right = unit(np.cross(UP, way)) if r < 2 else unit(-b.side[t])
            A = np.stack([right, np.cross(way, right), way])
            see = lambda p: (lambda q: np.stack([w + q[..., 0] * 2 * scale, h - q[..., 1] * 2 * scale], -1))((p - mid) @ A.T)
            im = drawing.draw(np.full((h * 2, w * 2, 3), 36, np.uint8), see(X), -((X - mid) @ A.T)[:, 2], X, b.F, grey, way, np.array([-.45, .6, .65]) @ A, 1., N)
            for name, line in b.legs.items():
                p = np.round(see(b.X[t, line + [b.toes[line[-1]]]]) * 8).astype(np.int32)
                cv2.polylines(im, [p.reshape(-1, 1, 2)], False, (255, 170, 40) if name[0] == "L" else (90, 90, 255), 4, cv2.LINE_AA, 3)
            on = sorted({j for a, e, j in b.contacts if a <= t <= e and j in b.toes})
            if r == 2 and len(on) > 2:
                foot = np.concatenate([b.X[t, [j, b.toes[j]]] for j in on])
                cv2.polylines(im, [cv2.convexHull(np.round(see(foot) * 8).astype(np.int32).reshape(-1, 1, 2))], True, (120, 230, 120), 3, cv2.LINE_AA, 3)
            g = np.round(see(b.centre[t])).astype(int)
            cv2.circle(im, tuple(g.tolist()), 9, (60, 60, 240), -1, cv2.LINE_AA)
            cv2.circle(im, tuple(g.tolist()), 9, (255, 255, 255), 2, cv2.LINE_AA)
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            if r == 0:
                cv2.putText(im, str(t + 1), (8, 20), 0, .55, (0, 220, 255), 1, cv2.LINE_AA)
            rows[r].append(im)
    im = np.vstack([np.hstack(r) for r in rows])
    for r, word in enumerate(("front", "side", "top")):
        cv2.putText(im, word, (8, (r + 1) * h - 10), 0, .5, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.imwrite(path, im, [cv2.IMWRITE_JPEG_QUALITY, 92])


def look(project):
    """(what check.py should know, the picture)."""
    b = Body(project)
    if not b.legs:
        return []
    found = find(b)
    frames = {int(p["frame"]) for p in sorted(found, key=lambda p: -p["score"])[:3]}
    for t in np.linspace(0, b.T - 1, 7).round().astype(int):
        if len(frames) < 7:
            frames.add(int(t))
    sheet(b, sorted(frames), os.path.join(project, "three_views.jpg"))
    return found


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    a = ap.parse_args()
    for p in look(a.project):
        print("frames %d-%d  %s %s" % (p["from"], p["to"], p["part"], p["what"]))
    print("From three sides: %s" % os.path.join(a.project, "three_views.jpg"))
