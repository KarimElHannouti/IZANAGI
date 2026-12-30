"""A second picture for what is small on the first: face, shoes and hands of a person, head and chest of an animal.

    python closeups.py sheet --project P              writes close_sheet.png and close_prompt.txt
    python closeups.py paint --project P --picture close_answer.png      paints the answer over texture_ai.png"""
import argparse, os, sys
import cv2, numpy as np
import pictures  # noqa: F401, E402  (folders with accents)
from scipy.spatial import cKDTree
from ai_texture import Mesh, View, W, H, cover, sample, register, background, Reader


class Close(Mesh):
    """Cells that show one part of the body each, cut off cleanly."""

    def __init__(self, project):
        super().__init__(project)
        J = {j["name"]: np.array(j["position"]) for j in Reader(project, "standing")["joints"]}
        self.kind = "animal" if any(n.startswith("tail") for n in J) else "person"
        self.person(J) if self.kind == "person" else self.animal(J)

    def person(self, J):
        x, y, z = self.rest.T
        tall = np.ptp(y)
        neck = J.get("neck_01", J["head"])
        hand = np.mean([abs(J[s + "_wrist"][0]) for s in "LR"])
        foot = np.mean([J[s + "_ankle"][1] for s in "LR"])
        head = (y - (neck[1] - .034 * tall)) / tall
        head = np.where(np.abs(x) < .085 * tall, head, -1)
        shoe = (foot + .035 * tall - y) / tall
        self.part = dict(head=head, L_shoe=np.where(x > 0, shoe, -1), R_shoe=np.where(x < 0, shoe, -1), L_hand=(x - hand + .03 * tall) / tall, R_hand=(-x - hand + .03 * tall) / tall)
        if J["L_ankle"][0] < 0:
            self.part = {k if k == "head" else ("R" if k[0] == "L" else "L") + k[1:]: v for k, v in self.part.items()}
        w, h = W // 4, H // 3
        side = 90 if J["L_ankle"][0] > 0 else -90
        rows = [[("face, front", "head", 0, 2), ("face, left side", "head", 90, 0), ("face, right side", "head", -90, 0), ("head, back", "head", 180, 6)],
                [("left shoe, outside", "L_shoe", side, 6), ("left shoe, inside", "L_shoe", -side, 6), ("right shoe, outside", "R_shoe", -side, 6), ("right shoe, inside", "R_shoe", side, 6)],
                [("left shoe, from above", "L_shoe", 0, 58), ("right shoe, from above", "R_shoe", 0, 58), ("left hand, back of the hand", "L_hand", 0, 88), ("right hand, back of the hand", "R_hand", 0, 88)]]
        self.views = []
        for i, row in enumerate(rows):
            for j, (name, part, a, e) in enumerate(row):
                v = View(name, a, e, (j * w, i * h, w, h), 1., (0., 1.))
                v.part = part
                self.views.append(v)

    def animal(self, J):
        """Head and chest from the front: what the sheet of a long animal shows only small."""
        neck = sorted(n for n in J if n.startswith("neck"))
        ahead = J["head"] - J["pelvis"]
        ahead[1] = 0
        ahead /= np.linalg.norm(ahead)
        s, up = self.rest @ ahead, self.rest[:, 1]
        size = np.ptp(s)
        tail = sorted(n for n in J if n.startswith("tail"))
        mid = J[neck[len(neck) // 2]]
        head = np.minimum(s - mid @ ahead + .25 * (up - mid[1]), up - (J["chest"][1] - .02 * size)) / size
        self.part = dict(head=head, body=(s - J[tail[1]] @ ahead) / size)
        w, h = W // 3, H // 2
        self.views = []
        for i, row in enumerate(((("head and neck, from the front", "head", 0, 4), ("head and neck, three quarters from its left", "head", 42, 6), ("head and neck, three quarters from its right", "head", -42, 6)),
                                 (("body, from the front", "body", 0, 2), ("body, three quarters from its left", "body", 40, 4), ("body, three quarters from its right", "body", -40, 4)))):
            for j, (name, part, a, e) in enumerate(row):
                v = View(name, a, e, (j * w, i * h, w, h), 1., (0., 1.))
                v.part = part
                self.views.append(v)

    def faces(self, k):
        return np.flatnonzero((self.part[self.views[k].part][self.F] > -.004).all(1))

    def draw(self, k, tex, ground, ss=2):
        self.along = np.clip(self.part[self.views[k].part] * 4, -1, .9)
        return super().draw(k, tex, ground, ss)


PROMPT = """Image 1 is a sheet of 12 close-ups of one and the same person, in 3 rows of 4: the head from the front, from its left, from its right and from the back; the left shoe from outside and from inside, the right shoe from outside and from inside; the left shoe and the right shoe from above, the left hand and the right hand from above. It is a low resolution texture on a 3D model. Image 2 is the real person.
Turn image 1 into sharp, photorealistic pictures: the real face, skin and hair of image 2, clean natural eyes, ears where they are; the shoes of image 2 with their laces, seams and soles, the hem of the trousers above them; hands with real skin, knuckles and separate fingers drawn on the closed shape, the cuff of the sleeve beside them.%s
This picture will be projected back onto the 3D model, so nothing may move: keep the grid, and in every close-up exactly the same outline, size and position.
Flat, even light from everywhere, no cast shadows, no highlights. Keep the plain background of image 1 exactly as it is. No text, no lines, no borders."""


ANIMAL = """Image 1 is a sheet of 6 close-ups of one and the same animal, in 2 rows of 3: its head and neck from the front, three quarters from its left, three quarters from its right; its body from the front, three quarters from its left, three quarters from its right. It is a low resolution texture on a 3D model. Image 2 is the real animal, seen from the front.
Turn image 1 into sharp, photorealistic pictures of the animal of image 2: the same skin, colours and markings, the face as in image 2 with eyes, nostrils and closed mouth where they are on that head. All views show one and the same animal.
This picture will be projected back onto the 3D model, so nothing may move: keep the grid, and in every close-up exactly the same outline, pose, size and position.
Flat, even light from everywhere, no cast shadows, no highlights. Keep the plain background of image 1 exactly as it is. No text, no lines, no borders."""


def sheet(args):
    m, tex = Close(args.project), cv2.imread(os.path.join(args.project, "texture_ai.png"))
    ground = background(tex, m)
    out = np.full((H, W, 3), ground, np.uint8)
    for k, v in enumerate(m.views):
        x, y, w, h = v.cell
        out[y:y + h, x:x + w] = m.draw(k, tex, ground)[0]
    cv2.imwrite(os.path.join(args.project, "close_sheet.png"), out)
    open(os.path.join(args.project, "close_prompt.txt"), "w").write(PROMPT % (" " + args.looks if args.looks else "") if m.kind == "person" else ANIMAL)


def paint(args):
    m = Close(args.project)
    path = os.path.join(args.project, "texture_ai.png")
    keep = os.path.join(args.project, "texture_ai_wide.png")
    if not os.path.isfile(keep):
        cv2.imwrite(keep, cv2.imread(path))
    tex = cv2.imread(keep)
    S = tex.shape[0]
    ground = background(tex, m)
    ans = cv2.resize(cv2.imread(args.picture), (W, H), interpolation=cv2.INTER_CUBIC)
    P = np.stack([m.uv[:, 0] * S, (1 - m.uv[:, 1]) * S], 1) - .5
    tri, x, y, b = cover(P, m.G, S, S, grow=.7)
    _, k_ = np.unique(y * S + x, return_index=True)
    tri, x, y, b = tri[k_], x[k_], y[k_], b[k_]
    some = np.zeros(len(tri), bool)
    for p in m.part.values():
        some |= (p[m.F[tri]] > -.01).any(1)
    tri, x, y, b = tri[some], x[some], y[some], b[some]
    corner = m.F[tri]
    old = tex[y, x].astype(np.float32)
    total, weight = np.zeros((len(tri), 3), np.float32), np.zeros(len(tri), np.float32)
    for k, v in enumerate(m.views):
        cx, cy, w, h = v.cell
        their = ans[cy:cy + h, cx:cx + w]
        ours, mask = m.draw(k, tex, ground, ss=1)
        got = register(ours, mask, their, ground, pale="shoe" in v.name)
        if got is None or got[2] < .8:
            print("%s: left out (%.0f%% the same)" % (v.name, 100 * (got[2] if got else 0)))
            continue
        their, mk, a, c = got
        if "hand" in v.name:  # what shows between the fingers is shade, not the background
            gap = np.abs(their.astype(np.float32) - np.median(their[:12].reshape(-1, 3), 0)).max(2) < 26
            gap = cv2.GaussianBlur(cv2.dilate((gap & (mask > 127)).astype(np.float32), np.ones((7, 7))), (0, 0), 1.6)[..., None]
            skin = np.median(their[(mask > 127) & (their[..., 2] > their[..., 0] * 1.25)], 0)
            their = (their * (1 - gap) + skin * (.42, .46, .56) * gap).astype(np.uint8)
        print("%s: outline %.1f%% the same, %.1f%% after pulling" % (v.name, 100 * a, 100 * c))
        p, N = m.view(k)
        mine = m.faces(k)
        t2, x2, y2, b2 = cover(p[:, :2] - .5, m.F[mine], w, h)
        t2 = mine[t2]
        z = np.full(w * h, np.inf)
        np.minimum.at(z, y2 * w + x2, (b2 * p[:, 2][m.F[t2]]).sum(1))
        q = (p[corner] * b[..., None]).sum(1)
        i = np.round(q[:, :2] - .5).astype(int).clip(0, [w - 1, h - 1])
        near = q[:, 2] < z[i[:, 1] * w + i[:, 0]] + 14
        inside = cv2.distanceTransform(((mk > 0) & (mask > 127)).astype(np.uint8), cv2.DIST_L2, 5)[i[:, 1], i[:, 0]]
        face = (N[corner][..., 2] * b).sum(1)
        reg = (m.part[v.part][corner] * b).sum(1)
        g = near * np.clip((face - .12) / .88, 0, 1) ** 3 * np.clip((inside - 3) / 10, 0, 1) * np.clip(reg / .012, 0, 1)
        # their background never belongs on the skin
        plain = np.abs(cv2.GaussianBlur(their, (0, 0), 1.5).astype(np.float32) - np.median(their[:12].reshape(-1, 3), 0)).max(2) < 40
        if v.part != "L_shoe" and v.part != "R_shoe":
            plain = cv2.dilate(plain.astype(np.uint8), np.ones((7, 7))) > 0
            g = g * ~plain[i[:, 1], i[:, 0]]
        if v.name == "face, front":  # a face is one drawing
            wide = np.abs(q[:, 0] - w / 2) / (.5 * np.ptp(p[m.part["head"] > .06][:, 0]))
            g = g * (.02 + 8 * np.clip((.74 - wide) / .16, 0, 1))
        shape = .86 + .14 * face.clip(0, 1)
        total += sample(their.astype(np.float32), q[:, :2] - .5, cv2.INTER_CUBIC) / shape[:, None] * g[:, None]
        weight += g.astype(np.float32)
    own = np.max([p[corner] @ np.ones(3) / 3 for p in m.part.values()], 0)
    edge = np.clip(own / .010, 0, 1)
    seen = np.clip(weight / .03, 0, 1)
    new = total / np.maximum(weight, 1e-6)[:, None]
    if m.kind == "animal":  # the wide picture has all of it: the close-ups go over it softly, in its colours
        ok = seen > .9
        tone = np.median(old[ok], 0) / np.maximum(np.median(new[ok], 0), 1)
        new = new * tone ** .6
        edge = np.clip(own / .03, 0, 1) * np.clip(weight / .16, 0, 1)
    else:
        # What no close-up shows - heels, palms - continues what lies next to it, at the same height first.
        at3 = (m.rest[corner] * b[..., None]).sum(1) / np.ptp(m.rest[:, 1]) * (1, 2.5, 1)
        good, lack = np.flatnonzero(seen > .95), np.flatnonzero(seen < .999)
        good = good[::3]
        d, i = cKDTree(at3[good]).query(at3[lack], k=24, workers=-1)
        g = 1 / (d + 2e-4) ** 1.5
        fill = (new[good[i]] * g[..., None]).sum(1) / g.sum(1)[:, None]
        new[lack] = new[lack] * seen[lack, None] + fill * (1 - seen[lack, None])
    share = edge[:, None]
    # what no close-up shows takes the new colours next to it
    out = tex.copy()
    img, sh = np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32)
    img[y, x], sh[y, x] = new * share, share[:, 0]
    out[y, x] = (old * (1 - share) + new * share).clip(0, 255).round()
    has = np.zeros((S, S), np.uint8)
    has[y, x] = 1
    ring = cv2.dilate(has, np.ones((9, 9))) - has
    near = cv2.dilate(np.where(has[..., None], out, 0).astype(np.uint8), np.ones((9, 9)))
    all_ = np.zeros((S, S), np.uint8)
    T, X, Y, B = cover(P, m.G, S, S, grow=.7)
    all_[Y, X] = 1
    out = np.where(((ring > 0) & (all_ == 0))[..., None], near, out)
    cv2.imwrite(path, out)
    print("painted over %.1f%% of the skin" % (100 * (share[:, 0] > .5).sum() / all_.sum()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(required=True)
    a = s.add_parser("sheet"); a.add_argument("--project", required=True); a.add_argument("--looks", default="", help="what the picture model should know, such as: off-white canvas sneakers with a thin red line"); a.set_defaults(run=sheet)
    a = s.add_parser("paint"); a.add_argument("--project", required=True); a.add_argument("--picture", required=True); a.set_defaults(run=paint)
    args = ap.parse_args()
    args.run(args)
